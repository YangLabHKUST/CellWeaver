"""Fitted states, posterior summaries, predictions and portable results.

This module uses fitted model and geometry states to compute predictions and
restore saved results without starting a training run.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path

import numpy as np
import torch

from .preprocessing import CellWeaverData, _pi_prior_metadata
from .model import (VariationalState, _protein_chunk_rows, log_likelihood,
                    protein_log_prob_from_sample, protein_log_likelihood, reconstruct_mu,
                    validate_protein_input)
from ._spatial import AnnotationWeights, GaussianSpatialWeights, _weights
from .utils import (as_numpy, _python_values, _rng_scope,
                    _execution_options, uncertainty_score)


# Fitted state and saved result containers


@dataclass
class FitState:
    """A fit owns all q parameters, EB priors and its optional Adam state."""

    model: torch.nn.Module
    loss_history: list[float] = field(default_factory=list)
    optimizer_state: dict | None = None
    steps: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.metadata.setdefault("data", deepcopy(self.model.input_metadata))
        if self.model.protein_likelihood == "gaussian" and hasattr(self.model, "hierarchy_metadata"):
            self.metadata.setdefault("gaussian_hierarchy", self.model.hierarchy_metadata())
        elif hasattr(self.model, "hierarchy_metadata"):
            self.metadata.setdefault("unified_halfnormal_hierarchy", self.model.hierarchy_metadata())
        initialization = getattr(self.model, "initialization_record", None)
        if initialization is not None:
            self.metadata.setdefault("protein_initialization", initialization["diagnostics"])
        observation_mode = self.metadata.setdefault("observation_mode", self.model.observation_mode)
        if observation_mode != self.model.observation_mode:
            raise ValueError("FitState metadata and model observation_mode disagree")
        family = self.metadata.setdefault("protein_likelihood", self.model.protein_likelihood)
        if family != self.model.protein_likelihood:
            raise ValueError("FitState metadata and model protein_likelihood disagree")
        self.metadata.setdefault("checkpoint_schema", 4)
        self.metadata.setdefault("eta_mode", self.model.eta_mode)
        self.metadata["protein_guide"] = "mean_field"
        self.metadata["pi_prior_concentration"] = _pi_prior_metadata(self.model.pi_prior_concentration)

    def clone(self):
        return deepcopy(self)

    def validate(self, data, protein_likelihood=None):
        """Reject a reused state whose dimensions, markers or named axes differ."""
        family = self.model.protein_likelihood
        if protein_likelihood is not None and protein_likelihood != family:
            raise ValueError("Cannot reuse a FitState with a different protein_likelihood")
        if self.metadata.get("protein_likelihood", family) != family:
            raise ValueError("FitState metadata and model protein_likelihood disagree")
        validate_protein_input(data, family)
        if (self.model.log_nu.shape != (data.num_spots, data.num_types)
                or self.model.gamma_loc.numel() != data.num_genes
                or not torch.equal(self.model.marker_mask, data.marker_mask)):
            raise ValueError("FitState is incompatible with data dimensions or marker_mask")
        saved = self.metadata.get("data")
        if saved is not None and saved["axes"] != data.metadata()["axes"]:
            raise ValueError("FitState axes differ from data; preserve the fitted names and ordering")
        if saved is not None and saved["coordinate_units"] != data.coordinate_units:
            raise ValueError("FitState coordinate_units differ from data")

    def state_dict(self):
        return {
            "model": self.model.state_dict(), "loss_history": self.loss_history,
            "optimizer_state": self.optimizer_state, "steps": self.steps,
            "initialization_record": deepcopy(getattr(self.model, "initialization_record", None)),
            "metadata": {**self.metadata,
                         "pi_prior_concentration": _pi_prior_metadata(self.model.pi_prior_concentration)},
        }

    def save(self, path):
        torch.save(_python_values(self.state_dict()), Path(path))

    @classmethod
    def load(cls, path, data):
        return cls.from_state_dict(torch.load(path, map_location=data.device, weights_only=True), data)

    @classmethod
    def from_state_dict(cls, payload, data):
        payload = dict(payload)
        metadata = dict(payload["metadata"])
        schema = metadata.get("checkpoint_schema")
        if schema != 4 and not (schema == 3 and metadata.get("protein_likelihood") == "gaussian"):
            raise ValueError("Unsupported checkpoint schema. CellWeaver accepts schema 4 for both "
                             "protein likelihoods and schema 3 for Gaussian fits only.")
        metadata["checkpoint_schema"] = 4
        if metadata.get("data") is None:
            raise ValueError("Checkpoint is missing input axis metadata.")
        family = metadata["protein_likelihood"]
        options = dict(observation_mode=metadata["observation_mode"],
                       rna_chunk_size=metadata.get("rna_chunk_size"))
        if family == "hurdle_gamma":
            from .model import HurdleGammaState
            model = HurdleGammaState.from_state_dict(data, payload["model"], metadata,
                initialization_record=payload["initialization_record"])
        elif family == "gaussian" and "gaussian_hierarchy" in metadata:
            from .model import GaussianHierarchyState
            model = GaussianHierarchyState.from_state_dict(data, payload["model"], metadata)
        elif family == "gaussian":
            # Schema-3 Gaussian states saved before the marker hierarchy.
            model = VariationalState(data, protein_likelihood=family, eta_mode=metadata["eta_mode"], **options)
            model.load_state_dict(payload["model"], strict=True)
        else:
            raise ValueError("Unsupported protein_likelihood in saved state")
        payload.pop("model")
        record = payload.pop("initialization_record")
        if record is not None:
            model.initialization_record = record
        payload["metadata"] = metadata
        state = cls(model=model, **payload)
        state.validate(data)
        return state


@dataclass
class AlignmentResult:
    rotation: float
    translation: np.ndarray
    source_center: np.ndarray
    target_center: np.ndarray
    transformed_spots: np.ndarray
    bandwidth: float
    coarse_history: list[dict] = field(default_factory=list)
    refinement_history: list[dict] = field(default_factory=list)
    coordinate_ranks: dict = field(default_factory=dict)
    reflection: bool = False

    @property
    def linear_matrix(self):
        """Column-vector linear map R F. Without reflection, F is the identity."""
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        rotation = np.array([[c, -s], [s, c]])
        if self.reflection:
            rotation[:, 0] *= -1
        return rotation

    def transform(self, coordinates):
        """Apply the fitted map to arbitrary original RNA coordinates."""
        return (np.asarray(coordinates) - self.source_center) @ self.linear_matrix.T + self.target_center + self.translation


@dataclass
class CellWeaverResult:
    pi: np.ndarray
    cell_probabilities: np.ndarray
    labels: np.ndarray
    mu: np.ndarray
    alignment: AlignmentResult | None
    history: list
    metadata: dict
    posterior: dict
    fit_state: object

    @property
    def pi_mean(self):
        return self.pi

    @property
    def cell_mixtures(self):
        """Posterior mean type mixtures before each cell's protein evidence."""
        return self.posterior["cell_mixture_mean"]

    def uncertainty_score(self, reference_proportions=None):
        """Compute downstream cell-type uncertainty without refitting.

        By default, a is the unweighted mean of ``self.pi`` across spots in
        this result's slice. For a local reference explicitly pass
        ``self.cell_mixtures``. See ``cellweaver.utils.uncertainty_score`` for
        input validation and zero-probability conventions. Returns one NumPy
        score per cell in the same order as ``self.cell_probabilities``.
        Scores are computed on demand and do not alter the saved posterior.
        """
        if reference_proportions is None:
            reference_proportions = self.pi.mean(axis=0)
        return uncertainty_score(self.cell_probabilities, reference_proportions)

    def save(self, path):
        """Save posterior, geometry, histories, provenance and latent/Adam state."""
        geometry = None if self.alignment is None else {
            name: torch.as_tensor(value) if isinstance(value, np.ndarray) else value
            for name, value in asdict(self.alignment).items()}
        payload = {"posterior": {name: torch.as_tensor(value) for name, value in self.posterior.items()},
            "alignment": geometry, "metadata": self.metadata, "history": self.history,
            "fit_state": self.fit_state.state_dict()}
        torch.save(_python_values(payload), path)

    @classmethod
    def load(cls, path, data: CellWeaverData):
        """Restore a complete result using its original, axis-compatible input data."""
        payload = torch.load(path, map_location=data.device, weights_only=True)
        _validate_saved_mapping(payload["metadata"], data)
        state = FitState.from_state_dict(payload["fit_state"], data)
        _validate_result_family(payload["metadata"], state)
        posterior = {name: value.cpu().numpy() for name, value in payload["posterior"].items()}
        geometry = payload["alignment"]
        if geometry is not None:
            geometry = AlignmentResult(**{name: value.cpu().numpy() if torch.is_tensor(value) else value
                for name, value in geometry.items()})
        return cls(pi=posterior["pi_mean"], cell_probabilities=posterior["cell_probabilities"],
            labels=posterior["labels"], mu=posterior["mu_mean"], alignment=geometry,
            history=payload["history"], metadata=payload["metadata"], posterior=posterior, fit_state=state)


# Posterior diagnostics and prediction


@torch.no_grad()
def evaluate_elbo(data, state, spatial_weights=None, *, num_draws=8, seed=1729,
                  chunk_size=None, outside_bandwidth=None,
                  rna_chunk_size=None):
    """Full-data ELBO with unit observation coefficients.

    RNA chunk size inherits the fit setting unless explicitly supplied. The
    protein-only model evaluates its protein likelihood and latent KL.
    """
    if num_draws < 1:
        raise ValueError("num_draws must be positive")
    if rna_chunk_size is None:
        rna_chunk_size = state.metadata.get("rna_chunk_size")
    rna_chunk_size, _ = _execution_options(rna_chunk_size, 1)
    weights = _weights(data, state, spatial_weights, outside_bandwidth)
    value = torch.zeros((), device=data.device, dtype=torch.float64)
    with _rng_scope(data.device, seed):
        for _ in range(num_draws):
            sample = state.model.sample()
            if state.model.observation_mode == "protein_only":
                value += protein_log_likelihood(data, sample, weights, chunk_size=chunk_size,
                                                integrate_log_F=True)
            else:
                value += log_likelihood(data, sample, weights, chunk_size=chunk_size,
                                        rna_chunk_size=rna_chunk_size, integrate_log_F=True)
    return float(value / num_draws - state.model.kl())


@torch.no_grad()
def summarize_posterior(data, state, spatial_weights=None, *, num_draws=64, seed=2718, chunk_size=None, outside_bandwidth=None):
    """Exact latent means and paired-draw posterior cell responsibilities.

    Each draw first normalizes mixture_ik * f_k(x_i) over types. These normalized
    responsibilities are then averaged; ratios of averaged likelihoods would
    estimate a different quantity. Both detected and undetected marker values
    contribute evidence through their fitted foreground/background rates.
    """
    if num_draws < 1:
        raise ValueError("num_draws must be positive")
    weights = _weights(data, state, spatial_weights, outside_bandwidth)
    chunk_size = _protein_chunk_rows(chunk_size, data.num_cells, weights)
    probabilities = data.x.new_zeros(data.num_cells, data.num_types)
    with _rng_scope(data.device, seed):
        for _ in range(num_draws):
            sample = state.model.sample()
            mu = reconstruct_mu(sample["b"], sample["delta"], state.model.marker_mask)
            for start in range(0, data.num_cells, chunk_size):
                ids = slice(start, start + chunk_size)
                mixture = weights(sample["pi"], ids)
                scores = protein_log_prob_from_sample(
                    data.x[ids], mu, sample, protein_likelihood=state.model.protein_likelihood,
                    marker_mask=state.model.marker_mask, relative_detection=True)
                probabilities[ids] += torch.softmax(
                    mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log() + scores, dim=1)
    probabilities /= num_draws
    if not torch.isfinite(probabilities).all():
        raise ValueError("Cell-type probabilities are undefined for a cell with no supported type or nonfinite scores")
    means = state.model.means()
    cell_mixture = torch.cat([
        weights(means["pi"], slice(start, start + chunk_size))
        for start in range(0, data.num_cells, chunk_size)
    ])
    posterior = {name + "_mean": value.detach().clone() for name, value in means.items()}
    if state.model.protein_likelihood == "hurdle_gamma":
        for name in ("eta_bg", "eta_fg"):
            posterior[name] = posterior[name + "_mean"]
            posterior[name + "_sd"] = state.model.posterior_moments(name)["variance"].sqrt().detach().clone()
    return {
        **posterior,
        "cell_mixture_mean": cell_mixture,
        "cell_probabilities": probabilities,
        "labels": probabilities.argmax(1),
    }


def _validate_result_family(metadata, state):
    if not {"observation_mode", "protein_likelihood"} <= metadata.keys():
        raise ValueError("Current CellWeaverResult metadata requires observation_mode and protein_likelihood")
    if metadata["observation_mode"] != state.model.observation_mode:
        raise ValueError("CellWeaverResult and FitState observation_mode disagree")
    saved = metadata["protein_likelihood"]
    if saved != state.model.protein_likelihood:
        raise ValueError("CellWeaverResult and FitState protein_likelihood disagree")
    if saved == "hurdle_gamma" and metadata.get("eta_mode") != state.model.eta_mode:
        raise ValueError("CellWeaverResult and FitState detection models disagree")
    if saved == "gaussian" and metadata.get("gaussian_hierarchy") != state.metadata.get("gaussian_hierarchy"):
        raise ValueError("CellWeaverResult and FitState Gaussian marker hierarchies disagree")


def _validate_saved_mapping(metadata, data):
    """Do not silently switch a saved finite-kernel fit to all-spot prediction."""
    saved = metadata.get("spatial_mapping")
    if metadata.get("mode") == "annotation" and saved is not None:
        current = data.spatial_mapping
        if current is None:
            raise ValueError("This result requires its prepared spatial_mapping; load the mapping NPZ")
        if current.metadata() != saved:
            raise ValueError("The supplied spatial_mapping metadata differs from the fitted result")


def predict_cells(data: CellWeaverData, result: CellWeaverResult, *, x, cell_xy=None,
                  cell_spot=None, bandwidth=None, num_draws=64, seed=2718,
                  chunk_size=None, spatial_mapping=None) -> np.ndarray:
    """Annotate additional cells from a fitted posterior without refitting.

    Returns [new cells, types] posterior probabilities. Omitted ``cell_spot``
    marks every query cell as outside; supply protein intensities and coordinates
    in the fitted protein frame. Annotation keeps known spot indices unchanged.
    Alignment uses the fitted RNA transform and bandwidth for every query cell.
    """
    result.fit_state.validate(data)
    _validate_result_family(result.metadata, result.fit_state)
    _validate_saved_mapping(result.metadata, data)
    if result.alignment is not None and spatial_mapping is not None:
        raise ValueError("a fixed spatial_mapping cannot override fitted alignment geometry")
    if spatial_mapping is not None:
        if cell_spot is None:
            cell_spot = spatial_mapping.cell_spot
        if cell_xy is None:
            cell_xy = spatial_mapping.cell_xy
    if cell_spot is None or result.alignment is not None:
        cell_spot = torch.full((len(x),), -1, device=data.device)
    if result.alignment is None:
        bandwidth = result.metadata.get("outside_bandwidth") if bandwidth is None else bandwidth
        if spatial_mapping is None and data.spatial_mapping is not None:
            from ._spatial import build_spatial_mapping
            if cell_xy is None:
                raise ValueError("finite-radius prediction requires cell_xy or a spatial_mapping")
            spatial_mapping = build_spatial_mapping(
                data.spatial_mapping.spot_xy, as_numpy(cell_xy, passthrough=True),
                bandwidth=data.spatial_mapping.bandwidth if bandwidth is None else bandwidth,
                coverage=data.spatial_mapping.coverage, cell_spot=as_numpy(cell_spot, passthrough=True),
                spot_names=data.spot_names, coordinate_units=data.coordinate_units)
    query = CellWeaverData(
        y=data.y, x=x, xi=data.xi, marker_mask=data.marker_mask,
        exposure=data.exposure, cell_spot=cell_spot, spot_xy=data.spot_xy,
        cell_xy=cell_xy, type_names=data.type_names, device=data.device, dtype=data.dtype,
        gene_names=data.gene_names, protein_names=data.protein_names, spot_names=data.spot_names,
        coordinate_units=data.coordinate_units, provenance=data.provenance,
        pi_prior_concentration=data.pi_prior_concentration,
        spatial_mapping=spatial_mapping)
    if result.alignment is None:
        weights = AnnotationWeights(query, bandwidth)
    else:
        if query.spot_xy is None or query.cell_xy is None:
            raise ValueError("aligned prediction requires original spot_xy and query cell_xy")
        aligned = result.alignment
        bandwidth = aligned.bandwidth if bandwidth is None else bandwidth
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive")
        weights = GaussianSpatialWeights(query.spot_xy, query.cell_xy, bandwidth,
            rotation=aligned.rotation, translation=aligned.translation,
            reflection=aligned.reflection,
            neighbors=result.metadata["alignment_config"]["neighbors"])
        # Use the fitted centers, not the centroid of this query batch.
        weights.source_center.copy_(torch.as_tensor(aligned.source_center))
        weights.target_center.copy_(torch.as_tensor(aligned.target_center))
        weights.requires_grad_(False)
    posterior = summarize_posterior(query, result.fit_state,
        spatial_weights=weights, num_draws=num_draws,
        seed=seed, chunk_size=chunk_size)
    return posterior["cell_probabilities"].cpu().numpy()


# Assemble public results after training


def _result_metadata(data, state, config, geometry, alignment, *, mode,
                     outside_bandwidth, posterior_seed):
    """Describe the fitted model without mixing reporting into fit dispatch."""
    model = state.model
    observation_mode = model.observation_mode
    rna_description = "Protein-only" if observation_mode == "protein_only" else "Poisson"
    if model.protein_likelihood == "hurdle_gamma":
        model_description = f"{rna_description} / {model.eta_mode} hurdle probability / shared-shape Gamma"
    else:
        model_description = f"{rna_description} / Gaussian protein / shared per-protein variance"

    hierarchy_metadata = {}
    if "unified_halfnormal_hierarchy" in state.metadata:
        hierarchy_metadata["unified_halfnormal_hierarchy"] = dict(state.metadata["unified_halfnormal_hierarchy"])
    if "gaussian_hierarchy" in state.metadata:
        hierarchy_metadata.update(
            gaussian_hierarchy=dict(state.metadata["gaussian_hierarchy"]),
            gaussian_variance_prior={"shape": float(model.variance_prior_shape),
                                     "scale": float(model.variance_prior_scale)})
        inference = "Pyro mean-field VI with analytic KL and empirical Bayes"
    elif "unified_halfnormal_hierarchy" in state.metadata:
        inference = state.metadata["inference"]
    elif state.metadata.get("training_backend") == "cuda_graph":
        inference = "CUDA Graph mean-field VI with analytic KL and empirical Bayes"
    else:
        inference = "Pyro collapsed mean-field VI with analytic KL and empirical Bayes"

    return {**data.metadata(), "software": dict(state.metadata["software"]),
            "mode": mode, "observation_mode": observation_mode, "fit_config": asdict(config),
            "outside_bandwidth": getattr(geometry, "bandwidth", outside_bandwidth),
            "alignment_config": asdict(alignment) if alignment is not None else None,
            "type_names": list(data.type_names) if data.type_names is not None else None,
            "protein_likelihood": state.model.protein_likelihood,
            **hierarchy_metadata,
            "posterior_seed": posterior_seed,
            "training_schedule": state.metadata["training_schedule"],
            "training_backend": state.metadata.get("training_backend", "pyro"),
            "training_config": state.metadata["training_config"],
            "eta_mode": state.model.eta_mode,
            "protein_guide": state.metadata["protein_guide"],
            "protein_positive_guide": "lognormal" if model.protein_likelihood == "hurdle_gamma" else None,
            "rna_chunk_size": state.metadata["rna_chunk_size"],
            "num_particles": state.metadata["num_particles"],
            "model": model_description, "inference": inference}


def _build_result(data, state, config, geometry, alignment_result, alignment, *,
                  mode, outside_bandwidth, posterior_seed):
    """Summarize and package a completed fit using the original draw order."""
    posterior_seed = config.seed + 100 if posterior_seed is None else posterior_seed
    posterior = summarize_posterior(data, state, spatial_weights=geometry,
        num_draws=config.posterior_samples, seed=posterior_seed,
        chunk_size=config.chunk_size)

    posterior = {key: as_numpy(value) for key, value in posterior.items()}
    probabilities = posterior["cell_probabilities"]
    metadata = _result_metadata(data, state, config, geometry, alignment,
                                mode=mode, outside_bandwidth=outside_bandwidth,
                                posterior_seed=posterior_seed)
    return CellWeaverResult(
        pi=posterior["pi_mean"], cell_probabilities=probabilities,
        labels=probabilities.argmax(1), mu=posterior["mu_mean"],
        alignment=alignment_result, history=state.loss_history,
        metadata=metadata, posterior=posterior, fit_state=state)
