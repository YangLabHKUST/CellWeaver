"""Pyro model/guide, ELBO, variational updates, and alignment schedules.

Model formulas live in model; geometry solvers in _spatial; posterior queries
and persistence in results. Public fit resolves the training
defaults, executes the selected schedule, then builds a result.
TraceMeanField_ELBO supplies the reparameterized objective and analytical KLs;
trainable tensors stay in FitState and use ordinary PyTorch optimizers.
"""
from copy import deepcopy
from dataclasses import KW_ONLY, InitVar, asdict, dataclass, replace
from functools import partial
from itertools import product
import math
from numbers import Integral
from typing import Callable, Literal
import warnings

import pyro
import pyro.distributions as dist
from pyro import poutine
from pyro.infer import TraceMeanField_ELBO
import torch
from torch.distributions import kl_divergence, register_kl

from ._backends import GraphTraining, select_training_backend, alignment_sdpa
from .preprocessing import CellWeaverData, resolve_pi_prior, _fit_rna_data
from .model import (DEFAULT_S0, log_likelihood, protein_log_likelihood,
                    _validate_protein_chunk_size, resolve_init_tau)
from ._spatial import (
    AnnotationWeights, GaussianSpatialWeights, _weights,
    _MAX_STEP_FRACTION, _geometry_max_evaluations, _geometry_optimizer,
    _geometry_rotation_scale, _GeometryLossHistory, _scaled_geometry_parameters,
    _set_scaled_geometry_parameters, _lbfgs_geometry_proposal, _lbfgs_geometry_updates,
)
from .utils import _rng_scope, _execution_options, validate_positive_int
from .version import __version__
from .results import (
    FitState, AlignmentResult, CellWeaverResult, evaluate_elbo, summarize_posterior,
    predict_cells, _validate_result_family, _validate_saved_mapping,
    _result_metadata, _build_result,
)


# Configuration


@dataclass
class FitConfig:
    """Standard annotation defaults. Steps count joint updates only.

    EB runs after joint steps eb_start + i * eb_every, before the fixed
    tail. Set eb_every=0 to freeze all priors throughout training.
    """
    steps: int = 9000
    lr: float = .002
    batch_size: int | None = None
    chunk_size: int | None = None
    posterior_samples: int = 50
    seed: int = 2026
    eb_every: int = 200
    eb_start: int = 1
    final_fixed_steps: int = 100
    rna_steps: int = 3000
    rna_lr: float = .005
    eb_warmup: InitVar[int | None] = None

    def __post_init__(self, eb_warmup):
        if eb_warmup is not None and self.eb_every:
            raise ValueError("Replace eb_warmup with eb_start (first joint update, one-based)")
        _validate_eb_schedule(self.eb_start, self.eb_every)

    def fit_kwargs(self, *, include_rna=True):
        """Options for fit_model. Alignment manages its own phase lengths."""
        options = asdict(self)
        options.pop("posterior_samples")
        if not include_rna:
            options.pop("rna_steps")
            options.pop("rna_lr")
        return options


def _validate_eb_schedule(eb_start, eb_every):
    for name, value, minimum in (("eb_start", eb_start, 1), ("eb_every", eb_every, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def _resolve_training_schedule(mode, observation_mode, training_schedule, *,
                               rna_steps, rna_lr, rna_warmup=0, config=None, state=None):
    """Validate the caller's inputs before filling in any schedule defaults."""
    if observation_mode not in ("rna_protein", "protein_only"):
        raise ValueError("observation_mode must be 'rna_protein' or 'protein_only'")
    if state is not None and state.model.observation_mode != observation_mode:
        raise ValueError("Cannot reuse a FitState from a different observation_mode")
    if observation_mode == "protein_only":
        if mode != "annotation":
            raise ValueError("observation_mode='protein_only' requires annotation, not alignment")
        if training_schedule not in (None, "protein_only"):
            raise ValueError(f"Remove training_schedule={training_schedule!r} when using "
                             "observation_mode='protein_only'")
        if rna_steps not in (None, 0):
            raise ValueError("Remove rna_steps or set it to 0 for protein_only")
        if rna_lr is not None:
            raise ValueError("Remove rna_lr for protein_only")
        if rna_warmup != 0:
            raise ValueError("Set rna_warmup=0 for protein_only")
        # A shared FitConfig carries RNA defaults even when only changing the seed.
        if config is not None:
            if config.rna_steps not in (0, FitConfig.rna_steps):
                raise ValueError("Remove FitConfig.rna_steps or set it to 0 for protein_only")
            if config.rna_lr != FitConfig.rna_lr:
                raise ValueError("Remove FitConfig.rna_lr for protein_only")
        if training_schedule == "protein_only":
            warnings.warn("Remove the redundant training_schedule='protein_only' argument. "
                          "Use observation_mode='protein_only' alone.",
                          DeprecationWarning, stacklevel=3)
        return "protein_only"
    if training_schedule == "protein_only":
        raise ValueError("Replace training_schedule='protein_only' with observation_mode='protein_only'")
    if training_schedule is not None:
        return training_schedule
    if mode == "alignment":
        return "alignment"
    return "rna_then_joint"


def _default_fit_config(mode, family, schedule):
    """Keep separate budgets for modes that do not use standard annotation."""
    if schedule == "protein_only":
        return FitConfig(steps=7000, lr=.02, posterior_samples=64, seed=0, rna_steps=0)
    # Alignment and single-phase Gaussian training use separate budgets.
    if mode == "alignment" or schedule == "single_phase":
        options = dict(eb_every=100, eb_start=200) if family == "gaussian" else {}
        return FitConfig(steps=2000, lr=.01, batch_size=4096, posterior_samples=64,
                         seed=0, final_fixed_steps=200, **options)
    return FitConfig()


def _annotation_options(config, schedule, *, rna_steps, rna_lr, joint_steps, joint_lr):
    """Merge phase overrides once for both fit entry points and both likelihoods."""
    has_warmup = schedule in ("rna_then_joint", "three_stage")
    if schedule == "single_phase":
        if config.rna_steps not in (0, FitConfig.rna_steps) or config.rna_lr != FitConfig.rna_lr:
            raise ValueError("FitConfig.rna_steps and rna_lr require a staged schedule. "
                             "Use training_schedule='rna_then_joint' for RNA warmup.")
    else:
        overrides = dict(steps=joint_steps, lr=joint_lr)
        if has_warmup:
            overrides.update(rna_steps=rna_steps, rna_lr=rna_lr)
        config = replace(config, **{k: v for k, v in overrides.items() if v is not None})
        joint_steps = config.steps
    options = config.fit_kwargs(include_rna=has_warmup)
    if not has_warmup:
        # Keep explicit phase arguments for the single-phase conflict checks.
        options.update(rna_steps=rna_steps, rna_lr=rna_lr)
    options.update(joint_steps=joint_steps, joint_lr=joint_lr)
    return config, options


@dataclass
class AlignmentConfig:
    """Coordinates and bandwidths use the same physical unit (usually µm).

    L-BFGS proposes a rigid update. Armijo backtracking limits the accepted
    RMS spot displacement per refinement round to half the current bandwidth.
    Set geometry_optimizer='adam' to select Adam explicitly.

    Translation candidates are fractions of the target bounding-box extent.
    Every coarse candidate receives the same variational fit budget and draws.
    ``search_reflections=True`` doubles the placement candidates, comparing
    original and centered first-axis-reflected RNA coordinates. The selected
    reflection remains fixed throughout refinement and prediction.
    ``neighbors=None`` uses the exact all-spot kernel; a finite value is a
    piecewise-differentiable nearest-neighbor approximation. ``grid`` retains
    the original centered coarse search. ``input`` preserves supplied spot
    coordinates; ``input-centroid`` compares that placement with a centroid
    translation proposal. Neither strategy uses reference-aligned coordinates.
    Hurdle-Gamma starts with 3,000 RNA updates, then 500 joint updates
    using the mean spot composition for every cell. Set joint_warmup_steps=0
    to start candidates and refinement directly from the RNA warmup.
    The auto spatial backend uses native efficient SDPA when available.
    Use sdpa to require it, or torch for the chunked distance implementation.
    Geometry updates use posterior means by default (geometry_draws=0).
    Positive geometry_draws averages losses over that many posterior draws.
    evaluation_draws independently controls coarse ELBO scoring.
    Gaussian retains a single 500-step global fit and the winning posterior.
    ``warmup_lr=None`` uses .005 for explicit hierarchical alignment and the
    FitConfig learning rate for the independent model.
    """

    warmup_steps: int | None = None
    coarse_steps: int = 50  # zero scores the shared warmup without candidate updates
    angles: int = 12
    translation_grid: tuple[float, ...] = (-0.1, 0.0, 0.1)
    h_start: float = 500.0
    h_end: float = 50.0
    refine_steps: int = 1000  # q updates per complete posterior fit
    final_steps: int = 200
    neighbors: int | None = None
    evaluation_draws: int = 4
    geometry_lr: float = 0.005
    variational_steps: int = 10
    geometry_steps: int = 1
    geometry_draws: int = 0
    refine_rounds: int = 100  # complete posterior fit -> geometry block
    geometry_auto_scale_rotation: bool = False
    geometry_optimizer: str = "lbfgs"
    geometry_batch_size: int | None = None
    geometry_first_block_steps: int | None = None
    geometry_max_eval: int | None = None
    # grid retains the original coarse-search behavior. input keeps the
    # supplied physical placement; input-centroid compares that placement
    # against a translation-only centroid proposal, with equal fitting budgets.
    initialization_strategy: str = "grid"
    warmup_lr: float | None = None
    # Compare each placement with its centered first-axis reflection.
    search_reflections: bool = True
    joint_warmup_steps: int | None = None

    warmup_checkpoint: str | None = None
    spatial_backend: Literal["auto", "torch", "sdpa", "qkv"] = "auto"

    def _resolve_warmup(self, protein_likelihood):
        """Resolve likelihood-specific defaults without modifying a caller's config."""
        hurdle = protein_likelihood == "hurdle_gamma"
        if not hurdle and self.joint_warmup_steps:
            raise ValueError("joint_warmup_steps is only available for hurdle_gamma alignment")
        if self.warmup_steps is not None and self.joint_warmup_steps is not None:
            return self
        warmup, joint = (3000, 500) if hurdle else (500, 0)
        return replace(self,
            warmup_steps=warmup if self.warmup_steps is None else self.warmup_steps,
            joint_warmup_steps=joint if self.joint_warmup_steps is None else self.joint_warmup_steps)

    @property
    def coarse_candidate_count(self):
        """Number of placements scored before the single refinement run."""
        count = (self.angles * len(self.translation_grid) ** 2
                 if self.initialization_strategy == "grid"
                 else 2 if self.initialization_strategy == "input-centroid" else 1)
        return count * (2 if self.search_reflections else 1)

    def __post_init__(self):
        if not isinstance(self.search_reflections, bool):
            raise ValueError("search_reflections must be a bool")
        if self.warmup_lr is not None and (isinstance(self.warmup_lr, bool) or not math.isfinite(self.warmup_lr) or self.warmup_lr <= 0):
            raise ValueError("warmup_lr must be finite and positive or None")
        if self.initialization_strategy not in ("grid", "input", "input-centroid"):
            raise ValueError("initialization_strategy must be grid, input or input-centroid")
        for value in [self.geometry_first_block_steps,self.geometry_max_eval]:
            if value is not None and (not isinstance(value,Integral) or isinstance(value,bool) or value<1):
                raise ValueError("Optional geometry step/evaluation budgets must be positive integers")
        if self.geometry_batch_size is not None and (not isinstance(self.geometry_batch_size, Integral)
                or isinstance(self.geometry_batch_size, bool) or self.geometry_batch_size < 1):
            raise ValueError("geometry_batch_size must be a positive integer or None")
        if self.geometry_optimizer not in ("adam", "lbfgs"):
            raise ValueError("geometry_optimizer must be adam or lbfgs")
        if not isinstance(self.geometry_auto_scale_rotation, bool):
            raise ValueError("geometry_auto_scale_rotation must be a bool")
        if any(not math.isfinite(value) or value <= 0 for value in (self.h_start, self.h_end, self.geometry_lr)):
            raise ValueError("bandwidths and geometry_lr must be finite and positive")
        if self.h_start < self.h_end:
            raise ValueError("h_start must be at least h_end")
        validate_positive_int(self.warmup_steps, allow_none=True,
                              message="warmup_steps must be a positive integer or None")
        if self.joint_warmup_steps is not None and (
                not isinstance(self.joint_warmup_steps, Integral)
                or isinstance(self.joint_warmup_steps, bool) or self.joint_warmup_steps < 0):
            raise ValueError("joint_warmup_steps must be a nonnegative integer or None")
        if self.spatial_backend not in ("auto", "torch", "sdpa", "qkv"):
            raise ValueError("spatial_backend must be auto, torch or sdpa (legacy alias: qkv)")
        if (not isinstance(self.coarse_steps, Integral) or isinstance(self.coarse_steps, bool)
                or self.coarse_steps < 0):
            raise ValueError("coarse_steps must be a nonnegative integer")
        if (not isinstance(self.geometry_draws, Integral) or isinstance(self.geometry_draws, bool)
                or self.geometry_draws < 0):
            raise ValueError("geometry_draws must be a nonnegative integer")
        counts = (self.refine_steps, self.refine_rounds, self.final_steps,
                  self.angles, self.evaluation_draws, self.variational_steps,
                  self.geometry_steps,)
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1 for value in counts):
            raise ValueError("step counts, angles and evaluation_draws must be positive integers")
        if not self.translation_grid or any(not math.isfinite(value) for value in self.translation_grid):
            raise ValueError("translation_grid must be nonempty and finite")
        if self.neighbors is not None and (not isinstance(self.neighbors, Integral) or isinstance(self.neighbors, bool) or self.neighbors < 2):
            raise ValueError("neighbors must be an integer at least two, or None")


@dataclass(frozen=True)
class GaussianHierarchyConfig:
    """Marker-increment hierarchy for Gaussian observations.

    s0 is the initial scale on log increments. FitConfig's joint EB
    schedule updates theta, s0 and the two variance-prior hyperparameters.
    """
    s0: float = 1.
    init_tau: float | None = None
    init_log_tau_sd: float = .25

    def __post_init__(self):
        resolve_init_tau(self.s0, self.init_tau, self.init_log_tau_sd)


@dataclass(frozen=True)
class HalfNormalInferenceConfig:
    """Inference controls for the HalfNormal hurdle-Gamma model.

    FitConfig owns the joint EB schedule, including the shared scale s0.
    With init_tau=None the initial q(tau) second moment equals s0**2.
    With joint_seed=None the joint sampling stream restarts at the fit seed.
    """
    s0: float = DEFAULT_S0
    init_tau: float | None = None
    init_log_tau_sd: float = .25
    _: KW_ONLY
    kappa_eb: bool = True
    joint_seed: int | None = None
    adam_betas: tuple[float, float] = (.9, .999)
    grad_clip: float = 10.

    # Accept synchronized defaults for paper scripts without
    # serializing an independent schedule into new hierarchy configurations.
    other_eb_start: InitVar[int | None] = None
    other_eb_every: InitVar[int | None] = None
    scale_eb_start: InitVar[int | None] = None
    scale_eb_every: InitVar[int | None] = None
    theta_eb_start: InitVar[int | None] = None
    theta_eb_every: InitVar[int | None] = None
    warmup_eb: InitVar[bool] = False

    def __post_init__(self, other_eb_start, other_eb_every, scale_eb_start, scale_eb_every,
                      theta_eb_start, theta_eb_every, warmup_eb):
        if warmup_eb:
            raise ValueError("RNA warmup has fixed priors. Use FitConfig for joint EB.")
        for start, every in ((other_eb_start, other_eb_every), (scale_eb_start, scale_eb_every),
                             (theta_eb_start, theta_eb_every)):
            for value, default in ((start, FitConfig.eb_start), (every, FitConfig.eb_every)):
                if value is not None and (isinstance(value, bool) or not isinstance(value, Integral)
                                          or value != default):
                    raise ValueError("All EB updates share a schedule. Set eb_start and eb_every "
                                     "in FitConfig for all parameters, including s0.")

    @property
    def resolved_init_tau(self):
        return resolve_init_tau(self.s0, self.init_tau, self.init_log_tau_sd)

    def validate(self, *, joint_steps, final_fixed_steps):
        self.resolved_init_tau  # Validate both automatic and explicit initialization.
        if isinstance(self.grad_clip, bool) or not math.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise ValueError('grad_clip must be finite and positive')
        if not isinstance(self.kappa_eb, bool):
            raise ValueError('kappa_eb must be a bool')
        if self.joint_seed is not None and (isinstance(self.joint_seed, bool)
                or not isinstance(self.joint_seed, Integral) or self.joint_seed < 0):
            raise ValueError('joint_seed must be a nonnegative integer or None')
        if len(self.adam_betas) != 2 or not all(math.isfinite(b) and 0 <= b < 1 for b in self.adam_betas):
            raise ValueError('adam_betas must contain two values in [0, 1)')
        if joint_steps and not 0 <= final_fixed_steps < joint_steps:
            raise ValueError('final_fixed_steps must be smaller than joint_steps. Reduce final_fixed_steps for short fits.')
        return self


def _resolve_halfnormal_config(hierarchy_config):
    """Resolve the shared default hierarchy configuration."""
    hierarchy_config = hierarchy_config or HalfNormalInferenceConfig()
    if not isinstance(hierarchy_config, HalfNormalInferenceConfig):
        raise TypeError("hierarchy_config must be HalfNormalInferenceConfig")
    return hierarchy_config


# Pyro model, guide, and ELBO


def _sum_events(value, dimensions):
    return value.sum(tuple(range(-dimensions, 0)), dtype=torch.float64) if dimensions else value.double()


class _Float64Independent(dist.Independent):
    """Preserve shared-core float64 scalar sums without upcasting latents."""

    def log_prob(self, value):
        return _sum_events(self.base_dist.log_prob(value), self.reinterpreted_batch_ndims)


@register_kl(_Float64Independent, _Float64Independent)
def _independent_kl(q, p):
    return _sum_events(kl_divergence(q.base_dist, p.base_dist), q.reinterpreted_batch_ndims)


def _joint(distribution):
    return _Float64Independent(distribution, len(distribution.batch_shape))


def _sample_latents(distributions, phase):
    sample = {}
    for name, distribution in distributions.items():
        excluded = phase == "rna" and name in ("b", "delta", "kappa", "protein_variance", "eta_logits")
        # A tensor mask retains zero gradients so Adam's step accounting
        # includes RNA-only initialization for every variational parameter.
        mask = distribution.mean.new_tensor(False, dtype=torch.bool) if excluded else True
        with poutine.mask(mask=mask):
            sample[name] = pyro.sample(name, _joint(distribution))
    return sample


def guide(data, state, spatial_weights, *, indices=None, chunk_size=None,
          phase="joint", rna_chunk_size=None):
    return _sample_latents(state.distributions(), phase)


def model(data, state, spatial_weights, *, indices=None, chunk_size=None,
          phase="joint", rna_chunk_size=None, integrate_log_F=False):
    sample = state.expand_hurdle(_sample_latents(state.priors(), phase))
    # Only the observed, label-collapsed likelihood is a factor. Prior/guide
    # sites above are interpreted by Pyro to construct the KL and gradients.
    if phase == "protein" or state.observation_mode == "protein_only":
        likelihood = protein_log_likelihood(
            data, sample, spatial_weights, indices=indices, chunk_size=chunk_size,
            integrate_log_F=integrate_log_F)
    else:
        likelihood = log_likelihood(
            data, sample, spatial_weights, indices=indices, chunk_size=chunk_size,
            phase=phase, rna_chunk_size=rna_chunk_size, integrate_log_F=integrate_log_F)
    pyro.factor("observations", likelihood)


class PyroObjective:
    def __init__(self, num_particles=1):
        validate_positive_int(num_particles, integer_type=int,
                              message="num_particles must be a positive integer")
        self.elbo = TraceMeanField_ELBO(num_particles=num_particles, max_plate_nesting=0)
        # Only the VI estimator substitutes the analytic guide expectation.
        # Direct model traces retain the likelihood conditional on their F draw.
        self.elbo_model = partial(model, integrate_log_F=True)

    def __call__(self, data, state, spatial_weights, **kwargs):
        return self.elbo.differentiable_loss(self.elbo_model, guide, data, state, spatial_weights, **kwargs)


# Training schedules and shared updates


def hierarchy_eb_due(completed, *, eb_start, eb_every, joint_steps, final_fixed_steps):
    """Check a completed, one-based joint step against the shared EB schedule."""
    return bool(eb_every and eb_start <= completed < joint_steps - final_fixed_steps
                and (completed - eb_start) % eb_every == 0)


def update_joint_priors(model, config, step, *, eb_start, eb_every, joint_steps, final_fixed_steps):
    """Update all enabled priors from the same post-Adam variational state."""
    from .model import update_hierarchy_eb

    if not hierarchy_eb_due(step, eb_start=eb_start, eb_every=eb_every,
                            joint_steps=joint_steps, final_fixed_steps=final_fixed_steps):
        return None
    model.update_empirical_bayes(kappa=config.kappa_eb)
    return update_hierarchy_eb(model)


def _training_plan(training_schedule, *, lr, rna_steps, protein_steps, joint_steps,
                   rna_lr, protein_lr, joint_lr):
    if training_schedule not in ("single_phase", "three_stage", "rna_then_joint", "protein_only"):
        raise ValueError("Unknown training schedule; choose single_phase, three_stage or rna_then_joint")
    if training_schedule == "single_phase":
        if any(value is not None for value in (rna_steps, protein_steps, joint_steps,
                rna_lr, protein_lr, joint_lr)):
            raise ValueError("phase lengths and learning rates require a staged training schedule")
        return None
    continuous = training_schedule in ("rna_then_joint", "protein_only")
    if continuous:
        if protein_steps is not None or protein_lr is not None:
            raise ValueError("rna_then_joint uses joint_steps and joint_lr for the entire joint phase")
    phase_options = [] if training_schedule == "protein_only" else [("rna", rna_steps, rna_lr)]
    if not continuous:
        phase_options.append(("protein", protein_steps, protein_lr))
    phase_options.append(("joint", joint_steps, joint_lr))
    phases = []
    for name, count, rate in phase_options:
        minimum = 0 if training_schedule == "rna_then_joint" else 1
        if isinstance(count, bool) or not isinstance(count, Integral) or count < minimum:
            if training_schedule == "rna_then_joint":
                raise ValueError(f"{name}_steps must be a nonnegative integer for rna_then_joint")
            raise ValueError(f"{name}_steps must be a positive integer for three_stage")
        rate = float(lr if rate is None else rate)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{name}_lr must be finite and positive")
        if count:
            phases.append(dict(name=name, steps=int(count), lr=rate))
    if not phases:
        raise ValueError("rna_then_joint requires at least one positive phase length")
    return dict(training_schedule=training_schedule, phases=phases)


class _TrainingBar:
    """Display the existing step ELBO without sampling or reading GPU tensors.

    Alignment counts completed candidates or rounds separately from the
    variational updates that determine when the ELBO is refreshed.
    """

    def __init__(self, verbose, label, total, *, unit="step", steps_per_unit=1):
        self.bar = None
        self.steps = 0
        self.total_steps = total * steps_per_unit
        self.grouped = unit != "step"
        if verbose:
            from tqdm.auto import tqdm
            self.bar = tqdm(total=total, desc=label, unit=unit)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.bar is not None:
            self.bar.close()

    def step(self, loss):
        if self.bar is None:
            return
        self.steps += 1
        show = self.steps % 100 == 0 or self.steps == self.total_steps
        if show:
            self.bar.set_postfix_str(f"ELBO={-loss:.4e}", refresh=False)
        refreshed = not self.grouped and self.bar.update(1)
        if show and not refreshed:
            self.bar.refresh()

    def finish_group(self):
        if self.bar is not None:
            self.bar.update(1)


_PHASE_LABELS = {
    "rna": "RNA warmup",
    "protein": "Protein training",
    "joint": "Joint training",
    "protein_only": "Protein-only training",
}


def _variational_step(data, state, weights, optimizer, objective, *,
                      parameters, batch_size, chunk_size, phase="joint",
                      rna_chunk_size=None, grad_clip=10.):
    """One q update; the caller controls the trainable parameter set and RNG."""
    optimizer.zero_grad(set_to_none=True)
    indices = None
    if batch_size is not None and batch_size < data.num_cells:
        indices = torch.randint(data.num_cells, (batch_size,), device=data.device)
    loss = objective(data, state.model, weights, indices=indices,
                     chunk_size=chunk_size, phase=phase,
                     rna_chunk_size=rna_chunk_size)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite ELBO at update {state.steps}; check input scale or reduce lr")
    observations = data.x.numel() if state.model.observation_mode == "protein_only" else data.y.numel() + data.x.numel()
    (loss / observations).backward()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=grad_clip, error_if_nonfinite=True)
    optimizer.step()
    loss_value = float(loss.detach())
    state.loss_history.append(loss_value)
    state.steps += 1
    return loss_value


def _update_staged_priors(model, name, completed, *, count, continuous, gaussian_hierarchy,
                          hierarchy_config, eb_every, eb_start, final_fixed_steps):
    """Apply post-gradient EB and return ordinary/theta/scale flags plus its event.

    HalfNormal uses a single joint cadence and fixed priors during RNA warmup.
    Both continuous schedules use the same joint-step clock. The explicit
    three-stage schedule keeps its original phase-local multiple-of-N rule.
    """
    theta_updated = scale_updated = False
    event = None
    if hierarchy_config is not None:
        if name == "joint":
            event = update_joint_priors(model, hierarchy_config, completed,
                eb_start=eb_start, eb_every=eb_every, joint_steps=count,
                final_fixed_steps=final_fixed_steps)
        updated = event is not None
        if updated:
            theta_updated = event["theta_updated"]
            scale_updated = event["scale_updated"]
    else:
        if continuous:
            updated = name == "joint" and hierarchy_eb_due(
                completed, eb_start=eb_start, eb_every=eb_every, joint_steps=count,
                final_fixed_steps=final_fixed_steps)
        else:
            updated = bool(name == "joint" and eb_every
                and eb_start <= completed < max(0, count - final_fixed_steps)
                and completed % eb_every == 0)
        if updated:
            model.update_empirical_bayes(kappa=not continuous)
            if gaussian_hierarchy:
                # Empty marker groups skip hierarchy EB but still update variance priors.
                theta_updated = scale_updated = model.active_proteins.numel() > 0
    return updated, theta_updated, scale_updated, event


# Fixed-coordinate training


def _record_training_config(state, weights, plan, *, seed, batch_size,
                            chunk_size, eb_every, eb_start, final_fixed_steps,
                            rna_chunk_size, outside_bandwidth,
                            custom_weights, hierarchy_config, schedule_start, graph,
                            continuous, hierarchy, gaussian_hierarchy):
    """Record the resolved schedule before training starts."""
    state.metadata.update(
        training_history=[], phase_history=[], schedule_start_step=schedule_start,
        schedule_resume="new schedule from supplied state; phase-cursor continuation is not implemented",
        training_config={**deepcopy(plan),
            "total_steps": sum(phase["steps"] for phase in plan["phases"]),
            "seed": seed, "batch_size": batch_size, "chunk_size": chunk_size,
            "rna_chunk_size": rna_chunk_size,
            "num_particles": state.metadata["num_particles"],
            "optimizer_policy": "reset Adam at every phase; optimize active parameters only",
            "eb_policy": "disabled for RNA/protein; joint uses phase-local cadence and fixed-prior tail",
            "eb_every": eb_every, "eb_start": eb_start, "final_fixed_steps": final_fixed_steps,
            "protein_phase_pi": "fresh samples from frozen q(pi), not a posterior-mean plug-in"},
        seed=seed, batch_size=batch_size, eb_every=eb_every, eb_start=eb_start,
        inference="CUDA Graph mean-field ELBO with FP64 Poisson likelihood" if graph else "Pyro TraceMeanField_ELBO",
        software={"cellweaver": __version__, "torch": str(torch.__version__), "pyro": pyro.__version__},
        spatial_mode="custom" if custom_weights else "annotation",
        outside_bandwidth=outside_bandwidth if custom_weights else getattr(weights, "bandwidth", outside_bandwidth),
        loss_history_definition=("summed negative ELBO: "
            "RNA phase omits protein likelihood and KL; protein phase uses the full protein likelihood and KL; "
            "protein phase omits the constant RNA likelihood, retaining RNA KL; "
            "joint uses both observation likelihoods. Phase objectives differ and losses are not directly comparable"))
    if continuous:
        cfg = state.metadata["training_config"]
        cfg.update(optimizer_policy="fresh Adam for warmup and one Adam for the joint phase",
                   eb_policy="warmup boundary and joint cadence; fixed kappa prior",
                   kappa_fit="always", kappa_eb=False)
        cfg.pop("protein_phase_pi")
        state.metadata["loss_history_definition"] = "RNA warmup: K_R-R; joint: K_R+K_P-R-P"
    if hierarchy:
        state.metadata["training_config"].update(
            hierarchy_config=asdict(hierarchy_config),
            eb_policy="synchronized joint EB including s0, with fixed-prior tail",
            kappa_eb=hierarchy_config.kappa_eb,
            joint_seed=seed if hierarchy_config.joint_seed is None else hierarchy_config.joint_seed,
            optimizer_policy="fresh warmup Adam; one continuous joint Adam without EB resets")
        state.metadata["eb_history"] = []
    if state.model.observation_mode == "protein_only":
        state.metadata["loss_history_definition"] = "K_pi + K_P - P"
        state.metadata["training_config"].update(
            optimizer_policy="one Adam for the protein-only phase",
            eb_policy="synchronized protein EB including s0",
            observation_mode="protein_only", rna_initialization="symmetric Dirichlet",
            rna_warmup=False)
    if gaussian_hierarchy and continuous:
        cfg = state.metadata["training_config"]
        cfg.update(eb_policy="joint cadence updates Gaussian marker hierarchy and variance priors")
        cfg.pop("kappa_fit", None)
        cfg.pop("kappa_eb", None)


def _fit_staged(data, state, weights, objective, plan, *, seed, batch_size,
                     chunk_size, eb_every, eb_start, final_fixed_steps, verbose,
                     rna_chunk_size, outside_bandwidth, custom_weights,
                     hierarchy_config=None):
    """Run each phase with its own Adam and preserve the update/checkpoint order.

    Each iteration takes one gradient step, updates EB priors and appends
    the training history before reporting the completed update.
    An optional protein-only phase freezes the RNA guide.
    """
    continuous = plan["training_schedule"] in ("rna_then_joint", "protein_only")
    hierarchy = hierarchy_config is not None
    gaussian_hierarchy = "gaussian_hierarchy" in state.metadata
    named_parameters = list(state.model.named_parameters())
    original_flags = {name: parameter.requires_grad for name, parameter in named_parameters}
    rna_names = {"log_nu", "alpha_loc", "alpha_log_scale", "gamma_loc", "gamma_log_scale"}
    schedule_start = state.steps
    graph = GraphTraining() if state.metadata["training_backend"] == "cuda_graph" else None
    _record_training_config(state, weights, plan,
        seed=seed, batch_size=batch_size, chunk_size=chunk_size,
        eb_every=eb_every, eb_start=eb_start, final_fixed_steps=final_fixed_steps,
        rna_chunk_size=rna_chunk_size,
        outside_bandwidth=outside_bandwidth, custom_weights=custom_weights,
        hierarchy_config=hierarchy_config, schedule_start=schedule_start, graph=graph,
        continuous=continuous, hierarchy=hierarchy, gaussian_hierarchy=gaussian_hierarchy)
    completed = 0
    try:
        with _rng_scope(data.device, seed):
            for phase in plan["phases"]:
                name, count, rate = phase["name"], phase["steps"], phase["lr"]
                if graph is not None:
                    graph.capture = None
                if name == "joint" and hierarchy:
                    # Explicit stage boundary: a longer warmup does not consume
                    # any of the random stream reserved for joint training.
                    joint_seed = seed if hierarchy_config.joint_seed is None else hierarchy_config.joint_seed
                    torch.random.default_generator.manual_seed(joint_seed)
                    if data.device.type == "cuda":
                        index = data.device.index if data.device.index is not None else torch.cuda.current_device()
                        torch.cuda.default_generators[index].manual_seed(joint_seed)
                if hierarchy:
                    state.metadata["inference"] = ("CUDA Graph" if graph else "Pyro") + " mean-field VI with HalfNormal prior and fully analytic KL"
                active_names, active_parameters = [], []
                for parameter_name, parameter in named_parameters:
                    active = (name == "joint" or (parameter_name in rna_names) == (name == "rna"))
                    active = active and original_flags[parameter_name]
                    parameter.requires_grad_(active)
                    parameter.grad = None
                    if active:
                        active_names.append(parameter_name)
                        active_parameters.append(parameter)
                if not active_parameters:
                    raise ValueError(f"No trainable parameters in the {name} phase")
                optimizer = torch.optim.Adam(active_parameters, lr=rate,
                    betas=hierarchy_config.adam_betas if hierarchy else (.9, .999))
                state.metadata["optimizer_active_parameters"] = active_names
                state.metadata["optimizer_policy"] = "reset_per_phase"
                eb_steps = []
                # The optimizer and EB still use the internal joint phase.
                display_phase = "protein_only" if state.model.observation_mode == "protein_only" else name
                with _TrainingBar(verbose, _PHASE_LABELS[display_phase], count) as bar:
                    for step in range(count):
                        state.metadata.update(training_phase=display_phase, phase_step=step,
                            schedule_step=completed,
                            trainable_parameters=[n for n, p in named_parameters if p.requires_grad])
                        if graph is None:
                            loss = _variational_step(data, state, weights, optimizer, objective,
                                parameters=active_parameters, batch_size=batch_size, chunk_size=chunk_size,
                                phase=name, rna_chunk_size=rna_chunk_size,
                                grad_clip=hierarchy_config.grad_clip if hierarchy else 10.)
                        else:
                            loss = graph.step(data, state, weights, optimizer, active_parameters,
                                              name,
                                              grad_clip=hierarchy_config.grad_clip if hierarchy else 10.)
                            state.loss_history.append(loss)
                            state.steps += 1
                        updated, theta_updated, scale_updated, event = _update_staged_priors(
                            state.model, name, step + 1, count=count, continuous=continuous,
                            gaussian_hierarchy=gaussian_hierarchy, hierarchy_config=hierarchy_config,
                            eb_every=eb_every, eb_start=eb_start, final_fixed_steps=final_fixed_steps)
                        if event is not None:
                            state.metadata["eb_history"].append(dict(step=step + 1, **event))
                        eb_updated = bool(updated or theta_updated or scale_updated)
                        if eb_updated:
                            eb_steps.append(step + 1)
                        completed += 1
                        row = dict(
                            phase=name, phase_step=step + 1, step=state.steps,
                            schedule_step=completed, loss=loss, lr=rate,
                            eb_updated=eb_updated)
                        state.metadata["training_history"].append(row)
                        if continuous:
                            row.update(
                                other_eb_updated=updated,
                                theta_eb_updated=theta_updated, scale_eb_updated=scale_updated,
                                kappa_eb_updated=bool(hierarchy and name == "joint" and updated and hierarchy_config.kappa_eb),
                                eb_kl_decrease=event["kl_decrease"] if event else 0.)
                            if gaussian_hierarchy:
                                row.pop("kappa_eb_updated")
                                row.pop("eb_kl_decrease")
                                row.update(variance_prior_eb_updated=updated, s0=float(state.model.s0))
                            elif hierarchy and name == "joint":
                                row["s0"] = float(state.model._uhn_s0)
                        bar.step(loss)
                state.optimizer_state = deepcopy(optimizer.state_dict())
                state.metadata["phase_history"].append({**phase,
                    "active_parameters": active_names, "optimizer_policy": "reset",
                    "eb_steps": eb_steps, "ending_step": state.steps})
    finally:
        for name, parameter in named_parameters:
            parameter.requires_grad_(original_flags[name])
    state.metadata.update(training_phase="complete", phase_step=plan["phases"][-1]["steps"],
        schedule_step=completed, last_phase_steps=completed,
        final_fixed_steps=min(final_fixed_steps, plan["phases"][-1]["steps"]))
    return state


def fit_model(
    data: CellWeaverData,
    spatial_weights: Callable | None = None,
    *,
    steps=None,
    lr=None,
    seed=None,
    state: FitState | None = None,
    extra_parameters=(),
    batch_size=None,
    chunk_size=None,
    eb_every=None,
    eb_start=None,
    final_fixed_steps=None,
    rna_warmup=0,
    verbose: bool = True,
    resume_optimizer=False,
    outside_bandwidth=None,
    protein_likelihood=None,
    eta_mode=None,
    observation_mode="rna_protein",
    training_schedule=None,
    rna_steps=None,
    protein_steps=None,
    joint_steps=None,
    rna_lr=None,
    protein_lr=None,
    joint_lr=None,
    rna_chunk_size=None,
    num_particles=1,
    training_backend="auto",
    hierarchy_config=None,
):
    """Fit the current model with reparameterized VI and scheduled EB updates.

    New fits initialize protein parameters automatically from the observations.
    Hurdle-Gamma uses the HalfNormal hierarchy in every entry point.
    Its RNA warmup and continuous joint phase own separate Adam optimizers.
    Use observation_mode="protein_only" alone for protein observations.
    With RNA and protein, rna_steps=0 skips only the RNA warmup.
    Both likelihoods default to RNA warmup followed by joint training.
    Gaussian also supports explicit single_phase and three_stage schedules.
    Losses are summed negative ELBOs; optimization divides by the scalar observation count.
    A new call starts a phase-local schedule; exact cursor/RNG resume is not
    implied. By default, compatible CUDA fits use CUDA Graph and all others
    use Pyro. Set verbose=False to hide the backend and ELBO progress bars.
    """
    family = (state.model.protein_likelihood if state is not None else "hurdle_gamma") if protein_likelihood is None else protein_likelihood
    schedule = _resolve_training_schedule("annotation", observation_mode, training_schedule,
        rna_steps=rna_steps, rna_lr=rna_lr, rna_warmup=rna_warmup, state=state)
    defaults = _default_fit_config("annotation", family, schedule)
    overrides = dict(steps=steps, lr=lr, seed=seed, eb_every=eb_every,
                     eb_start=eb_start, final_fixed_steps=final_fixed_steps)
    config = replace(defaults, batch_size=batch_size, chunk_size=chunk_size,
                     **{k: v for k, v in overrides.items() if v is not None})
    _, options = _annotation_options(config, schedule, rna_steps=rna_steps, rna_lr=rna_lr,
                                      joint_steps=joint_steps, joint_lr=joint_lr)
    return _fit_model(data, spatial_weights=spatial_weights, state=state,
        extra_parameters=extra_parameters,
        rna_warmup=rna_warmup, verbose=verbose, resume_optimizer=resume_optimizer,
        outside_bandwidth=outside_bandwidth, protein_likelihood=family, eta_mode=eta_mode,
        observation_mode=observation_mode, training_schedule=schedule,
        protein_steps=protein_steps, protein_lr=protein_lr,
        rna_chunk_size=rna_chunk_size, num_particles=num_particles,
        training_backend=training_backend, hierarchy_config=hierarchy_config, **options)


def _fit_model(data, *, steps, lr, seed, state, batch_size, chunk_size, eb_every, eb_start,
               final_fixed_steps, verbose, outside_bandwidth, protein_likelihood, eta_mode,
               observation_mode, training_schedule, rna_steps, protein_steps, joint_steps,
               rna_lr, protein_lr, joint_lr, rna_chunk_size, num_particles, training_backend,
               hierarchy_config, spatial_weights=None,
               extra_parameters=(), rna_warmup=0, resume_optimizer=False):
    """Run the validated annotation schedule shared by fit and fit_model."""
    family = protein_likelihood
    gaussian_config = None
    if family == "hurdle_gamma":
        hierarchy_config = _resolve_halfnormal_config(hierarchy_config)
        if training_schedule not in ("rna_then_joint", "protein_only"):
            raise ValueError("HalfNormal uses rna_then_joint or protein_only")
        if eta_mode not in (None, "ordered-fg-bg-vi"):
            raise ValueError("HalfNormal requires eta_mode='ordered-fg-bg-vi'")
        eta_mode = "ordered-fg-bg-vi"
    elif family == "gaussian":
        if hierarchy_config is not None and not isinstance(hierarchy_config, GaussianHierarchyConfig):
            raise TypeError("Gaussian hierarchy_config must be GaussianHierarchyConfig")
        if eta_mode not in (None, "celltype"):
            raise ValueError("Shared hurdle probabilities require hurdle_gamma")
        gaussian_config, hierarchy_config = hierarchy_config, None
    else:
        raise ValueError("protein_likelihood must be 'hurdle_gamma' or 'gaussian'")
    rna_chunk_size, num_particles = _execution_options(rna_chunk_size, num_particles)
    data = _fit_rna_data(data, rna_chunk_size, observation_mode)
    plan = _training_plan(training_schedule, lr=lr,
        rna_steps=rna_steps, protein_steps=protein_steps, joint_steps=joint_steps,
        rna_lr=rna_lr, protein_lr=protein_lr, joint_lr=joint_lr)
    if plan is not None and (rna_warmup or resume_optimizer):
        raise ValueError("staged training cannot combine single-phase rna_warmup or resume_optimizer; Adam resets per phase")
    if plan is not None:
        if (isinstance(final_fixed_steps, bool) or not isinstance(final_fixed_steps, Integral)
                or final_fixed_steps < 0):
            raise ValueError("final_fixed_steps must be a nonnegative integer")
    if hierarchy_config is not None:
        joint_count = next((p["steps"] for p in plan["phases"] if p["name"] == "joint"), 0)
        hierarchy_config.validate(joint_steps=joint_count, final_fixed_steps=final_fixed_steps)
    pyro_objective = PyroObjective(num_particles=num_particles)
    chunk_size = _validate_protein_chunk_size(chunk_size)
    if (plan is None and steps < 1) or lr <= 0 or (batch_size is not None and batch_size < 1):
        raise ValueError("steps, lr and batch_size must be positive")
    if min(eb_every, eb_start, final_fixed_steps, rna_warmup) < 0:
        raise ValueError("schedule lengths must be nonnegative")
    if rna_warmup > max(0, steps - final_fixed_steps):
        raise ValueError("initialization stages must end before the final fixed-objective phase")
    if state is None:
        if family == "hurdle_gamma":
            from .model import HurdleGammaState
            model = HurdleGammaState(data,
                s0=hierarchy_config.s0, init_tau=hierarchy_config.init_tau,
                init_log_tau_sd=hierarchy_config.init_log_tau_sd,
                observation_mode=observation_mode, rna_chunk_size=rna_chunk_size)
        else:
            from .model import GaussianHierarchyState
            model = GaussianHierarchyState(data, **asdict(gaussian_config or GaussianHierarchyConfig()),
                observation_mode=observation_mode, rna_chunk_size=rna_chunk_size)
        state = FitState(model)
    else:
        state.validate(data, protein_likelihood=protein_likelihood)
        if gaussian_config is not None and "gaussian_hierarchy" not in state.metadata:
            raise ValueError("This Gaussian checkpoint has no marker hierarchy. Omit hierarchy_config or start a new fit.")
        if eta_mode is not None and eta_mode != state.model.eta_mode:
            raise ValueError("Cannot reuse a FitState with a different eta_mode")

    if observation_mode == "protein_only":
        for name in ("alpha_loc", "alpha_log_scale", "gamma_loc", "gamma_log_scale"):
            getattr(state.model, name).requires_grad_(False)
    weights = _weights(data, state, spatial_weights, outside_bandwidth)
    extras = list(extra_parameters)
    if plan is not None and extras:
        raise ValueError("three_stage does not accept extra_parameters")
    backend = select_training_backend(training_backend, data=data, state=state, weights=weights,
        plan=plan, batch_size=batch_size, chunk_size=chunk_size, rna_chunk_size=rna_chunk_size,
        num_particles=num_particles, custom_weights=spatial_weights is not None)
    if verbose:
        label = "CUDA Graph" if backend == "cuda_graph" else "Pyro"
        device = torch.cuda.get_device_name(data.device) if data.device.type == "cuda" else str(data.device).upper()
        print(f"Training backend: {label}\nDevice: {device}")
    state.metadata.update(observation_mode=observation_mode, training_backend=backend, training_backend_requested=training_backend,
                          training_schedule=training_schedule,
                          rna_chunk_size=rna_chunk_size, num_particles=num_particles,
                          software={"cellweaver": __version__, "torch": str(torch.__version__), "pyro": pyro.__version__})
    if plan is not None:
        return _fit_staged(data, state, weights, pyro_objective, plan,
            seed=seed, batch_size=batch_size, chunk_size=chunk_size,
            eb_every=eb_every, eb_start=eb_start, final_fixed_steps=final_fixed_steps,
            verbose=verbose, rna_chunk_size=rna_chunk_size,
            outside_bandwidth=outside_bandwidth, custom_weights=spatial_weights is not None,
            hierarchy_config=hierarchy_config)
    state.metadata["training_config"] = dict(
        training_schedule="single_phase", steps=steps, lr=lr, seed=seed,
        rna_warmup=rna_warmup,
        eb_every=eb_every, eb_start=eb_start, final_fixed_steps=final_fixed_steps,
        batch_size=batch_size, chunk_size=chunk_size,
        rna_chunk_size=rna_chunk_size, num_particles=num_particles)
    groups = [{"params": list(state.model.parameters()), "lr": lr}]
    if extras:
        groups.extend(extras if isinstance(extras[0], dict) else [{"params": extras, "lr": lr}])
    optimizer = torch.optim.Adam(groups)
    if resume_optimizer and state.optimizer_state is not None:
        optimizer.load_state_dict(state.optimizer_state)
    all_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    eb_stop = max(0, steps - final_fixed_steps)
    with _TrainingBar(verbose, "Training", steps) as bar, _rng_scope(data.device, seed):
        for step in range(steps):
            phase = "rna" if step < rna_warmup else "joint"
            loss = _variational_step(data, state, weights, optimizer, pyro_objective,
                parameters=all_parameters, batch_size=batch_size,
                chunk_size=chunk_size, phase=phase,
                rna_chunk_size=rna_chunk_size)
            if eb_every and phase == "joint" and eb_start <= step + 1 < eb_stop and (step + 1) % eb_every == 0:
                state.model.update_empirical_bayes()
            bar.step(loss)
    state.optimizer_state = deepcopy(optimizer.state_dict())
    state.metadata.update({
        "seed": seed, "last_phase_steps": steps, "batch_size": batch_size,
        "eb_every": eb_every, "eb_start": eb_start,
        "final_fixed_steps": min(final_fixed_steps, steps),
        "rna_warmup": rna_warmup,
        "inference": "Pyro TraceMeanField_ELBO",
        "software": {"cellweaver": __version__, "torch": str(torch.__version__), "pyro": pyro.__version__},
        "spatial_mode": "annotation" if spatial_weights is None else "custom",
        "outside_bandwidth": getattr(weights, "bandwidth", outside_bandwidth) if spatial_weights is None else outside_bandwidth,
        "loss_history_definition": "summed negative ELBO; optional RNA-only pretraining followed by joint inference",
        "training_phase": "complete", "phase_step": steps,
    })
    return state


# Alignment geometry and alternating optimization


def _geometry_cell_indices(data, fit_config, config):
    """Draw the native batch, extending it without advancing the fit RNG."""
    # Experiment-only paired sampling: the first batch is exactly the native
    # draw. Extra batches are nested and do not advance the q/fit RNG stream.
    # Thus changing geometry sample count does not also change posterior draws.
    indices = None
    if fit_config.batch_size is not None and fit_config.batch_size < data.num_cells:
        indices = torch.randint(data.num_cells, (fit_config.batch_size,), device=data.device)
    requested = config.geometry_batch_size
    if requested is not None and requested != fit_config.batch_size:
        if indices is None or requested < fit_config.batch_size:
            raise ValueError("This paired experiment requires geometry_batch_size >= posterior batch size")
        if requested >= data.num_cells:
            indices = None
        else:
            extra = requested - len(indices)
            batches = [indices]
            devices = [data.device.index if data.device.index is not None else torch.cuda.current_device()] if data.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                while extra:
                    size = min(fit_config.batch_size, extra)
                    batches.append(torch.randint(data.num_cells, (size,), device=data.device))
                    extra -= size
            indices = torch.cat(batches)
    return indices


def _geometry_block(data, state, geometry, optimizer, fit_config, config):
    """Optimize geometry with frozen posterior parameters and one cell batch.

    Posterior means or samples are computed once per geometry block. No q or EB
    parameter is an optimizer target or an ancestor of this block's loss.
    """
    from .model import protein_log_likelihood

    indices = _geometry_cell_indices(data, fit_config, config)
    with torch.no_grad():
        if config.geometry_draws == 0:
            # Plug the current parameter means into the protein likelihood.
            samples = [state.model.means()]
        else:
            samples = [{name: value.detach() for name, value in state.model.sample().items()}
                       for _ in range(config.geometry_draws)]

    def protein_loss():
        return -sum(protein_log_likelihood(data, sample, geometry,
            indices=indices, chunk_size=fit_config.chunk_size)
            for sample in samples) / len(samples)

    # Protein minibatches already estimate a sum over all protein cells.
    # Normalize geometry per cell so the RNA panel size cannot set its scale.
    # L-BFGS records the normalized closure value. Adam retains the original
    # loss scale in its history and normalizes only before backward().
    if config.geometry_optimizer == "lbfgs":
        def objective():
            return protein_loss() / data.num_cells
        losses = _lbfgs_geometry_updates(geometry, config, objective)
        losses.diagnostics.update(geometry_cell_draws=data.num_cells if indices is None else len(indices),
            geometry_unique_cells=data.num_cells if indices is None else int(indices.unique().numel()),
            geometry_paired_rng=True)
        return losses
    parameters = list(geometry.parameters())
    losses = []
    geometry.requires_grad_(True)
    try:
        for _ in range(config.geometry_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = protein_loss()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite geometry objective; check coordinates or reduce geometry_lr")
            (loss / data.num_cells).backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    finally:
        optimizer.zero_grad(set_to_none=True)
        geometry.requires_grad_(False)
    return losses


def _global_mixture(pi, cell_indices=None, *, num_cells):
    """Equal spot weights, with gradients through the spot proportions."""
    if isinstance(cell_indices, slice):
        n = len(range(num_cells)[cell_indices])
    else:
        n = num_cells if cell_indices is None else len(cell_indices)
    return pi.mean(0).expand(n, -1)


def _fit_blocks(data, state, geometry, fit_config, config, *, steps, seed,
                refine=False, bar,
                rna_chunk_size=None, num_particles=1,
                hierarchy_config=None, hierarchy_total_steps=None, hierarchy_final_steps=0):
    """Fit the posterior completely before each frozen-q geometry block.

    For refinement, ``steps`` is the q budget PER outer round. Inside each
    round, alternate q/EB at fixed geometry and bandwidth, reserving
    ``FitConfig.final_fixed_steps`` for q at fixed priors. Never update EB
    after the last q block, even when that reservation is zero. A completed
    fit means its budget was exhausted, not that convergence was established.
    With geometry=None, joint training uses the mean composition of all
    spots. All coarse fits use a fixed transform and a private posterior.
    Adam retains momentum across rounds; L-BFGS resets curvature each block.
    """
    state.validate(data)
    hierarchy = hierarchy_config is not None
    parameters = ([p for p in state.model.parameters() if p.requires_grad]
                  if hierarchy else list(state.model.parameters()))
    optimizer = torch.optim.Adam(parameters, lr=fit_config.lr,
        betas=hierarchy_config.adam_betas if hierarchy else (.9, .999))
    if hierarchy:
        from .model import HurdleGammaState
        if not isinstance(state.model, HurdleGammaState):
            raise ValueError("Hierarchical alignment requires a Hurdle-Gamma model")
        state.metadata.setdefault("alignment_hierarchy_q_steps", 0)
        state.metadata.setdefault("alignment_training_history", [])
        state.metadata.setdefault("alignment_eb_history", [])
        if hierarchy_total_steps is None:
            hierarchy_total_steps = state.metadata["alignment_hierarchy_q_steps"] + steps * (config.refine_rounds if refine else 1)

    geometry_optimizer, geometry_optimizer_metadata = (_geometry_optimizer(geometry, config)
                                                       if refine else (None, None))
    objective = PyroObjective(num_particles=num_particles)
    if fit_config.final_fixed_steps < 0:
        raise ValueError("final_fixed_steps must be nonnegative")
    rounds = config.refine_rounds if refine else 1
    completed, eb_updates = 0, 0
    history = []
    if geometry is None:
        weights = partial(_global_mixture, num_cells=data.num_cells)
        phase = "global_joint"
    else:
        weights = geometry.requires_grad_(False)
        phase = "refine" if refine else "coarse"
    with _rng_scope(data.device, seed):
        for cycle in range(rounds):
            if refine:
                fraction = cycle / (rounds - 1) if rounds > 1 else 1.0
                geometry.bandwidth = config.h_start * (config.h_end / config.h_start) ** fraction
            fixed_steps = min(fit_config.final_fixed_steps, steps) if refine else 0
            alternating_steps = steps - fixed_steps
            posterior_step, posterior_blocks, last_eb_step = 0, 0, 0
            eb_before = eb_updates
            while posterior_step < steps:
                count = min(config.variational_steps, steps - posterior_step)
                # Split at the fixed-prior boundary, even for uneven budgets.
                if refine and posterior_step < alternating_steps:
                    count = min(count, alternating_steps - posterior_step)
                block_prior_updated = False
                for local_step in range(count):
                    loss = _variational_step(data, state, weights, optimizer, objective,
                        parameters=parameters, batch_size=fit_config.batch_size,
                        chunk_size=fit_config.chunk_size,
                        rna_chunk_size=rna_chunk_size,
                        grad_clip=hierarchy_config.grad_clip if hierarchy else 10.)
                    if hierarchy:
                        q_step = state.metadata["alignment_hierarchy_q_steps"] + 1
                        state.metadata["alignment_hierarchy_q_steps"] = q_step
                        inner_step = posterior_step + local_step + 1
                        permitted = not refine or (inner_step <= alternating_steps and inner_step < steps)
                        event = None
                        if permitted:
                            event = update_joint_priors(
                                state.model, hierarchy_config, q_step, joint_steps=hierarchy_total_steps,
                                eb_start=fit_config.eb_start, eb_every=fit_config.eb_every,
                                final_fixed_steps=hierarchy_final_steps)
                        other = event is not None
                        theta = other and event["theta_updated"]
                        scale = other and event["scale_updated"]
                        if event is not None:
                            eb_updates += 1
                            last_eb_step = inner_step
                            block_prior_updated = True
                            state.metadata["alignment_eb_history"].append(dict(
                                q_step=q_step, phase=phase, cycle=cycle,
                                other=other, theta=theta, scale=scale, event=event))
                        state.metadata["alignment_training_history"].append(dict(
                            phase=phase, cycle=cycle,
                            q_step=q_step, posterior_step=inner_step, loss=loss,
                            other_eb_updated=other, theta_eb_updated=theta, scale_eb_updated=scale,
                            kappa_eb_updated=other and hierarchy_config.kappa_eb,
                            s0=float(state.model._uhn_s0)))
                    bar.step(loss)
                completed += count
                posterior_step += count
                optimizer.zero_grad(set_to_none=True)
                if geometry is None:
                    continue
                record = dict(reflection=geometry.reflection, bandwidth=geometry.bandwidth,
                    cycle=cycle if refine else posterior_blocks, posterior_block=posterior_blocks,
                    step=completed, posterior_step=posterior_step,
                    variational_steps=count, variational_loss=loss)
                posterior_blocks += 1
                updated_prior = block_prior_updated if hierarchy else (
                    fit_config.eb_every != 0 and (not refine or
                    (posterior_step <= alternating_steps and posterior_step < steps)))
                if updated_prior and not hierarchy:
                    state.model.update_empirical_bayes()
                    eb_updates += 1
                    last_eb_step = posterior_step
                record.update(timing="posterior_block" if refine else "post_cycle",
                    prior_updated=updated_prior, eb_updates=eb_updates,
                    geometry_steps=0, geometry_losses=[],
                    rotation=float(geometry.rotation.detach()),
                    translation=geometry.translation.detach().cpu().tolist())
                if not refine:
                    history.append(record)

            if refine:
                # No transform update or bandwidth change occurred during the
                # entire inner fit, including its final fixed-prior q updates.
                geometry_config = (replace(config,geometry_steps=config.geometry_first_block_steps)
                    if cycle==0 and config.geometry_first_block_steps is not None else config)
                geometry_losses = _geometry_block(data, state, geometry,
                    geometry_optimizer, fit_config, geometry_config)
                record = dict(reflection=geometry.reflection,
                    cycle=cycle, step=completed, bandwidth=geometry.bandwidth,
                    timing="post_cycle", variational_steps=posterior_step,
                    posterior_blocks=posterior_blocks, variational_loss=loss,
                    posterior_fixed_steps=posterior_step - last_eb_step,
                    posterior_stop_reason="budget", posterior_eb_updates=eb_updates - eb_before,
                    prior_updated=eb_updates > eb_before, eb_updates=eb_updates,
                    geometry_steps=len(geometry_losses), geometry_losses=list(geometry_losses),
                    rotation=float(geometry.rotation.detach()),
                    translation=geometry.translation.detach().cpu().tolist())
                if hasattr(geometry_losses, "diagnostics"):
                    record.update(geometry_losses.diagnostics)
                if geometry_optimizer_metadata is not None and config.geometry_optimizer == "adam":
                    record.update(geometry_rotation_lr=geometry_optimizer_metadata["rotation_lr"],
                                  geometry_translation_shift_lr=geometry_optimizer_metadata["translation_shift_lr"],
                                  geometry_spot_rms_radius=geometry_optimizer_metadata["spot_rms_radius"])
                history.append(record)
                bar.finish_group()
    if geometry_optimizer_metadata is not None:
        state.metadata["geometry_optimizer"] = geometry_optimizer_metadata
    state.optimizer_state = deepcopy(optimizer.state_dict())
    state.metadata.update(last_phase_steps=completed, seed=seed,
        optimization="nested_posterior_then_geometry" if refine else "alternating_phi_theta",
        eb_updates=eb_updates, cycles=len(history),
        geometry_steps=sum(r["geometry_steps"] for r in history) if refine else 0,
        rna_chunk_size=rna_chunk_size, num_particles=num_particles)
    return state, history


def _finalize_alignment_metadata(state, fit_config, config):
    """Describe the completed unified fit without changing tensors or histories.

    RNA warmup retains its own training_history/phase_history. Subsequent
    global warmup, refinement and fixed-final q records are kept in
    alignment_training_history; geometry records live in AlignmentResult.
    This helper is also safe for correcting metadata on a saved completed fit.
    """
    active = [name for name, parameter in state.model.named_parameters() if parameter.requires_grad]
    geometry = state.metadata.get("alignment_optimization", {})
    state.metadata.update(
        training_phase="complete",
        phase_step=config.final_steps, schedule_step=state.steps,
        last_phase_steps=config.final_steps, final_fixed_steps=config.final_steps,
        batch_size=fit_config.batch_size, optimizer_active_parameters=active,
        trainable_parameters=list(active), optimization="nested_posterior_then_geometry",
        cycles=config.refine_rounds,
        geometry_steps=geometry.get("refinement_geometry_steps", 0),
        eb_updates=len(state.metadata.get("alignment_eb_history", [])),
        optimizer_policy=state.metadata["training_config"]["optimizer_policy"],
        training_history_scope="RNA-only warmup; subsequent q records are in alignment_training_history",
        phase_history_scope="RNA-only warmup; geometry and refinement rounds are in AlignmentResult.refinement_history",
        loss_history_definition="summed negative ELBO: RNA-only warmup, then joint q updates with global or spatial weights")


def fit_alignment(data, fit_config, config, *, verbose=True, protein_likelihood="hurdle_gamma",
                  training_schedule="alignment",
                  rna_chunk_size=None, num_particles=1, hierarchy_config=None,
                  eta_mode=None, coarse_only=False, on_score=None):
    """Coarse search, nested posterior/geometry refinement, and final q refit.

    Only finite ELBO scores are eligible for refinement. If no candidate
    has a finite score, the coarse search raises FloatingPointError.

    Hurdle-Gamma uses the same HalfNormal
    distributions, ordered-Gamma initializer and EB formulas as annotation.
    With coarse_steps=0 all placements use the same frozen posterior and draws.
    Otherwise each candidate fits a copy of the shared posterior.
    config.warmup_checkpoint saves the shared FitState before any scoring.
    coarse_only returns score records before refinement. on_score receives
    a copy of each record as it becomes available. Hurdle-Gamma
    refinement keeps the winning geometry and resumes the shared posterior
    and EB counter. Gaussian continues from the winning candidate.
    Final refitting freezes all priors and geometry.
    """

    if training_schedule != "alignment":
        raise ValueError("three_stage is available only for annotation; alignment retains its nested schedule")
    rna_chunk_size, num_particles = _execution_options(rna_chunk_size, num_particles)
    data = _fit_rna_data(data, rna_chunk_size)
    gaussian_config = None
    if protein_likelihood == "gaussian":
        if hierarchy_config is not None and not isinstance(hierarchy_config, GaussianHierarchyConfig):
            raise TypeError("Gaussian hierarchy_config must be GaussianHierarchyConfig")
        gaussian_config, hierarchy_config = hierarchy_config, None
    if protein_likelihood == "hurdle_gamma":
        hierarchy_config = hierarchy_config or HalfNormalInferenceConfig()
    hierarchy = hierarchy_config is not None
    config = config._resolve_warmup(protein_likelihood)
    # Candidate updates are discarded after scoring for Hurdle-Gamma.
    hierarchy_total_steps = (config.joint_warmup_steps + config.refine_steps * config.refine_rounds
                             + config.final_steps)
    if hierarchy:
        if not isinstance(hierarchy_config, HalfNormalInferenceConfig):
            raise TypeError("hierarchy_config must be HalfNormalInferenceConfig")
        if protein_likelihood != "hurdle_gamma" or eta_mode not in (None, "ordered-fg-bg-vi"):
            raise ValueError("Unified alignment requires hurdle_gamma and ordered-fg-bg-vi eta")
        hierarchy_config.validate(joint_steps=hierarchy_total_steps,
            final_fixed_steps=config.final_steps)
        eta_mode = "ordered-fg-bg-vi"
    q_seed = (fit_config.seed if not hierarchy or hierarchy_config.joint_seed is None
              else hierarchy_config.joint_seed)
    if data.spot_xy is None or data.cell_xy is None:
        raise ValueError("alignment requires spot_xy and cell_xy in common physical units")
    if not (data.spot_xy != data.spot_xy[0]).any():
        raise ValueError("rigid alignment requires at least two spatially distinct spots")
    settings = fit_config.fit_kwargs(include_rna=False)
    settings.pop("steps")
    settings.pop("seed")
    if not hierarchy:
        # The alignment loop owns warmup and final refit; never nest annotation warmup.
        settings["training_schedule"] = "single_phase"
    settings["protein_likelihood"] = protein_likelihood
    settings["eta_mode"] = eta_mode
    if gaussian_config is not None:
        settings["hierarchy_config"] = gaussian_config
    settings.update(rna_chunk_size=rna_chunk_size, verbose=verbose,
                    num_particles=num_particles)

    use_sdpa = alignment_sdpa(data, config)
    # The same mean composition is used for all cells, without a spatial fit.
    global_mixture = partial(_global_mixture, num_cells=data.num_cells)

    if hierarchy:
        warm_settings = {**settings, "eb_every": 0, "final_fixed_steps": 0,
                         "rna_lr": FitConfig.rna_lr if config.warmup_lr is None else config.warmup_lr}
        warm = fit_model(data, spatial_weights=global_mixture, steps=config.warmup_steps,
            seed=fit_config.seed, training_schedule="rna_then_joint",
            rna_steps=config.warmup_steps, joint_steps=0,
            hierarchy_config=hierarchy_config, **warm_settings)
        warm.metadata.update(alignment_hierarchy_q_steps=0, alignment_training_history=[],
            alignment_eb_history=[], alignment_warmup_steps=config.warmup_steps,
            alignment_warmup_eb=False)
        if config.joint_warmup_steps:
            joint_seed = q_seed + 20
            joint_fit = replace(fit_config, lr=0.01)
            with _TrainingBar(verbose, "Global joint warmup", config.joint_warmup_steps) as bar:
                warm, _ = _fit_blocks(data, warm, None, joint_fit, config,
                    steps=config.joint_warmup_steps, seed=joint_seed, bar=bar,
                    rna_chunk_size=rna_chunk_size, num_particles=num_particles,
                    hierarchy_config=hierarchy_config, hierarchy_total_steps=hierarchy_total_steps,
                    hierarchy_final_steps=config.final_steps)
            warm.metadata["global_joint_warmup"] = dict(
                steps=config.joint_warmup_steps, lr=joint_fit.lr, seed=joint_seed)
    else:
        warm = fit_model(data, spatial_weights=global_mixture, steps=config.warmup_steps,
                         seed=fit_config.seed, **{**settings, "lr": fit_config.lr if config.warmup_lr is None else config.warmup_lr})
    if config.warmup_checkpoint is not None:
        warm.save(config.warmup_checkpoint)
    # Compare placements with equal posterior budgets and the same draw seeds.
    records = []
    best_score, best_state, best_geometry = -float("inf"), None, None
    selected_candidate = None
    if config.initialization_strategy == "grid":
        extent = (data.cell_xy.max(0).values - data.cell_xy.min(0).values).detach().cpu().numpy()
        candidates = [(2 * math.pi * angle / config.angles,
                       (float(tx * extent[0]), float(ty * extent[1])), "grid")
                      for angle, tx, ty in product(range(config.angles), config.translation_grid, config.translation_grid)]
    else:
        shift = (data.spot_xy.mean(0) - data.cell_xy.mean(0)).detach().cpu().tolist()
        candidates = [(0., shift, "input")]
        if config.initialization_strategy == "input-centroid":
            candidates.append((0., (0., 0.), "centroid"))
    reflections = (False, True) if config.search_reflections else (False,)
    candidates = [(angle, shift, kind, reflection) for reflection in reflections
                  for angle, shift, kind in candidates]
    cache = None
    if (use_sdpa and config.coarse_steps == 0 and protein_likelihood == "hurdle_gamma"
            and config.evaluation_draws * data.num_types <= 128):
        from ._alignment_cache import FrozenScores
        cache = FrozenScores(data, warm, fit_config.seed + 2, config.evaluation_draws,
                             rna_chunk_size)
    with _TrainingBar(verbose, "Coarse search", len(candidates), unit="candidate",
                      steps_per_unit=config.coarse_steps) as bar:
        for index, (angle, shift, candidate_kind, reflection) in enumerate(candidates):
            geometry = GaussianSpatialWeights(data.spot_xy, data.cell_xy, config.h_start,
                rotation=angle, translation=shift, neighbors=config.neighbors, reflection=reflection, sdpa=use_sdpa)
            geometry.requires_grad_(False)
            if config.coarse_steps == 0:
                candidate, candidate_history = warm, []
            else:
                candidate, candidate_history = _fit_blocks(data, warm.clone(), geometry,
                    fit_config, config, steps=config.coarse_steps, seed=q_seed + 1, bar=bar,
                    rna_chunk_size=rna_chunk_size, num_particles=num_particles,
                    hierarchy_config=hierarchy_config,
                    hierarchy_total_steps=hierarchy_total_steps + config.coarse_steps,
                    hierarchy_final_steps=config.final_steps)
            score = cache.score(geometry) if cache is not None else evaluate_elbo(
                data, candidate, spatial_weights=geometry,
                num_draws=config.evaluation_draws, seed=fit_config.seed + 2,
                chunk_size=fit_config.chunk_size,
                rna_chunk_size=rna_chunk_size)
            record = dict(candidate=index, initialization=candidate_kind, reflection=reflection,
                rotation=float(geometry.rotation.detach()),
                translation=geometry.translation.detach().cpu().tolist(), elbo=float(score),
                bandwidth=config.h_start, steps=config.coarse_steps,
                cycles=len(candidate_history),
                # Frozen candidates reuse warm, whose EB count belongs to warmup.
                eb_updates=0 if config.coarse_steps == 0 else candidate.metadata.get("eb_updates", 0))
            records.append(record)
            if on_score is not None:
                on_score(deepcopy(record))
            bar.finish_group()
            if math.isfinite(score) and score > best_score:
                best_score, best_geometry = score, geometry
                if not hierarchy:
                    best_state = candidate
                selected_candidate = index

    used_cache = cache is not None
    del cache
    if best_geometry is None:
        raise FloatingPointError(
            "All alignment candidates produced non-finite ELBO values. "
            "Check the input data and optimization settings."
        )

    if coarse_only:
        return records

    # Hurdle-Gamma keeps only the selected transform. All candidate fits
    # used clones, so warm still holds the original model and EB counter.
    refinement_start = warm if hierarchy else best_state
    with _TrainingBar(verbose, "Refinement", config.refine_rounds, unit="round",
                      steps_per_unit=config.refine_steps) as bar:
        refined, history = _fit_blocks(data, refinement_start, best_geometry, fit_config, config,
            steps=config.refine_steps, seed=q_seed + 3, refine=True, bar=bar,
            rna_chunk_size=rna_chunk_size, num_particles=num_particles,
            hierarchy_config=hierarchy_config, hierarchy_total_steps=hierarchy_total_steps,
            hierarchy_final_steps=config.final_steps)
    refinement_metadata = {key: refined.metadata[key] for key in
                           ("last_phase_steps", "cycles", "eb_updates", "geometry_steps")}
    best_geometry.bandwidth = config.h_end
    best_geometry.requires_grad_(False)
    terminal = dict(reflection=best_geometry.reflection,
        step=refinement_metadata["last_phase_steps"], timing="terminal", bandwidth=config.h_end,
        rotation=float(best_geometry.rotation.detach()),
        translation=best_geometry.translation.detach().cpu().tolist())
    history.append(terminal)
    # Freeze both geometry and EB priors throughout the final variational fit.
    if hierarchy:
        first_final_row = len(refined.metadata["alignment_training_history"])
        fixed_fit = replace(fit_config, eb_every=0)
        with _TrainingBar(verbose, "Final refit", config.final_steps) as bar:
            final, _ = _fit_blocks(data, refined, best_geometry, fixed_fit, config,
                steps=config.final_steps, seed=q_seed + 4, bar=bar,
                rna_chunk_size=rna_chunk_size, num_particles=num_particles,
                hierarchy_config=hierarchy_config, hierarchy_total_steps=hierarchy_total_steps,
                hierarchy_final_steps=config.final_steps)
        for row in final.metadata["alignment_training_history"][first_final_row:]:
            row.update(phase="final", cycle=config.refine_rounds)
        final.metadata.update(training_schedule="alignment", training_phase="complete",
            training_backend="pyro", inference="Pyro mean-field VI with HalfNormal prior and alternating rigid geometry",
            alignment_hierarchy_config=asdict(hierarchy_config),
            eb_start=fit_config.eb_start, eb_every=fit_config.eb_every,
            training_config=dict(training_schedule="alignment", total_steps=final.steps,
                eb_start=fit_config.eb_start, eb_every=fit_config.eb_every,
                warmup_steps=config.warmup_steps, joint_warmup_steps=config.joint_warmup_steps,
                coarse_steps=config.coarse_steps, coarse_steps_retained=0,
                refinement_q_steps=config.refine_steps * config.refine_rounds,
                final_steps=config.final_steps,
                hierarchy_config=asdict(hierarchy_config),
                optimizer_policy="fresh RNA/global/coarse/refinement/final Adam; continuous within refinement rounds",
                rna_chunk_size=rna_chunk_size, num_particles=num_particles,
                batch_size=fit_config.batch_size, chunk_size=fit_config.chunk_size,
                warmup_seed=fit_config.seed, q_seed_base=q_seed))
    else:
        final_settings = {**settings, "eb_every": 0, "final_fixed_steps": config.final_steps}
        final = fit_model(data, state=refined, spatial_weights=best_geometry,
            steps=config.final_steps, seed=q_seed + 4, **final_settings)
    final.metadata["spatial_mode"] = "alignment"
    final.metadata["alignment_optimization"] = {
        "algorithm": "nested_posterior_then_geometry",
        "initialization_strategy": config.initialization_strategy,
        "search_reflections": config.search_reflections,
        "reflection": best_geometry.reflection,
        "reflection_convention": "centered first-axis flip before rotation",
        "candidate_count": len(candidates),
        "selected_candidate": selected_candidate,
        "spatial_backend": "sdpa" if use_sdpa else "torch",
        "frozen_score_cache": used_cache,
        "protein_hierarchy": "halfnormal" if hierarchy else "gaussian-log-increments",
        "backend": "pyro",
        "q_seed_base": q_seed,
        "refinement_start": "shared_warmup" if hierarchy else "selected_candidate",
        "hierarchy_eb_counter": "shared warmup then refinement; final refit fixed" if hierarchy else None,
        "variational_steps_per_cycle": config.refine_steps,
        "variational_steps_per_inner_block": config.variational_steps,
        "posterior_fixed_steps_requested": min(fit_config.final_fixed_steps, config.refine_steps),
        "posterior_stop_rule": "budget",
        "refinement_variational_steps": refinement_metadata["last_phase_steps"],
        "geometry_steps_per_cycle": config.geometry_steps,
        "geometry_draws": config.geometry_draws,
        "geometry_estimator": "posterior_mean" if config.geometry_draws == 0 else "monte_carlo",
        "refinement_cycles": refinement_metadata["cycles"],
        "refinement_eb_updates": refinement_metadata["eb_updates"],
        "refinement_geometry_steps": refinement_metadata["geometry_steps"],
        "prior_updates_enabled": fit_config.eb_every != 0,
        "rna_chunk_size": rna_chunk_size,
        "num_particles": num_particles,
    }
    if hierarchy:
        _finalize_alignment_metadata(final, fit_config, config)
    result = AlignmentResult(
        reflection=best_geometry.reflection,
        rotation=float(best_geometry.rotation.detach()),
        translation=best_geometry.translation.detach().cpu().numpy(),
        source_center=best_geometry.source_center.cpu().numpy(),
        target_center=best_geometry.target_center.cpu().numpy(),
        transformed_spots=best_geometry.transformed_spots().detach().cpu().numpy(),
        bandwidth=config.h_end, coarse_history=records, refinement_history=history,
        coordinate_ranks={name: int(torch.linalg.matrix_rank(xy - xy.mean(0)))
            for name, xy in (("spots", data.spot_xy), ("cells", data.cell_xy))})
    return final, best_geometry, result


# Public fit entry point


def fit(data: CellWeaverData, *, mode: Literal["annotation", "alignment"] = "annotation",
        config: FitConfig | None = None, alignment: AlignmentConfig | None = None,
        outside_bandwidth: float | None = None, verbose: bool = True,
        protein_likelihood: Literal["hurdle_gamma", "gaussian"] = "hurdle_gamma",
        training_schedule=None, rna_steps=None, protein_steps=None, joint_steps=None,
        rna_lr=None, protein_lr=None, joint_lr=None,
        eta_mode=None, observation_mode="rna_protein", rna_chunk_size=None,
        num_particles=1, training_backend: Literal["auto", "pyro", "cuda_graph", "eager"] = "auto",
        hierarchy_config: HalfNormalInferenceConfig | GaussianHierarchyConfig | None = None,
        initial_state: FitState | None = None,
        pi_prior="cell-count", spot_cell_counts=None, pi_prior_c_min=0.1,
        posterior_seed=None) -> CellWeaverResult:
    """Fit posterior cell identities with annotation or rigid alignment.

    Pass the output of ``prepare_data`` directly for alignment. For annotation,
    first use ``data = construct_mapping(data, ...)`` or supply ``cell_spot``
    when constructing ``CellWeaverData`` from arrays.

    Both modes use the same HalfNormal hurdle-Gamma model, ordered
    two-Gamma initialization, latent ordered foreground/background detection rates and a mean-field protein guide.
    Gaussian shares marker increments within each protein, uses a signed Normal
    background and fits an InverseGamma prior to the per-protein variances via EB.
    GaussianHierarchyConfig sets its marker-hierarchy initialization.
    Both likelihoods use the same FitConfig defaults for annotation: RNA
    warmup followed by continuous joint Adam. To select single-phase Gaussian
    training, set training_schedule='single_phase'.
    Use rna_steps=0 to skip warmup while keeping the RNA likelihood.
    Use observation_mode="protein_only" alone to exclude RNA observations
    and RNA initialization. Fixed spatial mapping and valid input fields
    are still required. Reserve training_schedule for advanced schedules.
    Alignment uses its nested q/geometry schedule.

    training_backend="auto" selects CUDA Graph for compatible full-batch
    hurdle-Gamma annotation and Pyro otherwise. Explicit "cuda_graph" raises
    if unsupported. CellWeaver manages validation during graph capture.
    The selected backend is recorded in result.metadata["training_backend"].

    Progress bars show the current training ELBO estimate every 100 updates
    within each stage and on its last update. Set verbose=False to hide
    the backend, device and progress bars.
    The stored loss at each step is the negative ELBO estimate.

    By default, annotation counts cells assigned to each spot in cell_spot,
    excluding -1. Pass spot_cell_counts in RNA row order to override those
    counts. Alignment uses a uniform prior unless counts are supplied.
    pi_prior="uniform" skips counting. An explicit data.pi_prior_concentration
    takes precedence over both modes. Spots with zero cells use unit concentrations.

    FitConfig controls RNA warmup and joint training, including synchronized EB.
    Explicit phase arguments override the corresponding FitConfig fields.
    New fits initialize protein parameters automatically from the observations.
    Use initial_state to reuse a compatible annotation state. The RNA likelihood
    enters the joint objective with its fixed unit coefficient.
    """
    if mode not in ("annotation", "alignment"):
        raise ValueError("mode must be 'annotation' or 'alignment'")
    if mode == "annotation" and data.cell_spot is None:
        raise ValueError("annotation requires a supplied cell_spot mapping; "
                         "call data = construct_mapping(data, ...) before fit")
    hurdle_gamma = protein_likelihood == "hurdle_gamma"
    if hurdle_gamma:
        hierarchy_config = _resolve_halfnormal_config(hierarchy_config)
        if eta_mode not in (None, "ordered-fg-bg-vi"):
            raise ValueError("HalfNormal requires ordered-fg-bg-vi eta")
        eta_mode = "ordered-fg-bg-vi"
    training_schedule = _resolve_training_schedule(
        mode, observation_mode, training_schedule,
        rna_steps=rna_steps, rna_lr=rna_lr, config=config, state=initial_state)
    if initial_state is not None and mode == "alignment":
        raise ValueError("initial_state is not an alignment initializer; supply initial spot coordinates")
    if config is None:
        config = _default_fit_config(mode, protein_likelihood, training_schedule)
    data = resolve_pi_prior(data, mode=pi_prior, counts=spot_cell_counts,
                            c_min=pi_prior_c_min, infer_from_mapping=mode == "annotation")
    if initial_state is not None and data.pi_prior_concentration is not None:
        if not torch.equal(data.pi_prior_concentration,
                           initial_state.model.pi_prior_concentration.to(data.device)):
            raise ValueError("initial_state pi prior differs from data.pi_prior_concentration")
    if config.posterior_samples < 1:
        raise ValueError("posterior_samples must be positive")
    if mode == "annotation":
        if alignment is not None:
            raise ValueError("alignment configuration is only used in alignment mode")
        config, options = _annotation_options(config, training_schedule,
            rna_steps=rna_steps, rna_lr=rna_lr, joint_steps=joint_steps, joint_lr=joint_lr)
        state = _fit_model(data, outside_bandwidth=outside_bandwidth, training_backend=training_backend,
                          protein_likelihood=protein_likelihood, verbose=verbose,
                          eta_mode=eta_mode, observation_mode=observation_mode,
                          hierarchy_config=hierarchy_config, state=initial_state,
                          training_schedule=training_schedule, protein_steps=protein_steps,
                          protein_lr=protein_lr, rna_chunk_size=rna_chunk_size,
                          num_particles=num_particles, **options)
        geometry = AnnotationWeights(data, outside_bandwidth)
        alignment_result = None
    else:
        if training_backend not in ("auto", "pyro", "eager"):
            raise ValueError("alignment uses eager/Pyro CUDA or CPU; dynamic geometry cannot use fixed-mapping CUDA Graph")
        if training_schedule != "alignment" or any(value is not None for value in (
                rna_steps, protein_steps, joint_steps, rna_lr, protein_lr,
                joint_lr)):
            raise ValueError("three_stage and its phase options are available only for annotation")
        if outside_bandwidth is not None:
            raise ValueError("alignment uses AlignmentConfig bandwidths, not outside_bandwidth")
        alignment = (alignment or AlignmentConfig())._resolve_warmup(protein_likelihood)
        state, geometry, alignment_result = fit_alignment(
            data, config, alignment, verbose=verbose, protein_likelihood=protein_likelihood,
            rna_chunk_size=rna_chunk_size, num_particles=num_particles,
            hierarchy_config=hierarchy_config, eta_mode=eta_mode)
    return _build_result(data, state, config, geometry, alignment_result, alignment,
        mode=mode, outside_bandwidth=outside_bandwidth, posterior_seed=posterior_seed)
