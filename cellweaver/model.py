"""CellWeaver observation models, priors, variational distributions and EB formulas.

RNA uses a collapsed Poisson likelihood. Protein observations use hurdle-Gamma
or Gaussian likelihoods with the corresponding marker hierarchy. Cell-type labels
are marginalized with logsumexp. This module defines model mathematics and
parameter state; inference chooses when and how often to update that state.
"""
import math
from copy import deepcopy

import torch
from scipy.optimize import brentq
from scipy.special import digamma
from torch import nn
from torch.nn import functional as F
from torch.distributions import (
    Beta, Dirichlet, Distribution, Gamma, HalfNormal, InverseGamma, LogNormal,
    Normal, constraints, kl_divergence, register_kl,
)
from torch.utils.checkpoint import checkpoint

from .preprocessing import (CellWeaverData, SparseRNACounts, _DenseRNAFitData,
                            validate_rna_chunk_size, is_sparse_rna, _validate_values,
                            _build_dense_rna_constants, _fit_rna_data)
from ._initialization import (_rna_initialization, prepare_protein_initialization,
                              ordered_two_normal_initialization)
from .utils import validate_positive_int


# RNA likelihood: dense/sparse execution retains the same reduction order.
def _rate_log(pi, alpha, gamma, xi64, log_exposure):
    return ((pi.double() @ xi64).log() + alpha.double()[:, None]
            + gamma.double()[None, :] + log_exposure[:, None])


def _dense_poisson_block(pi, alpha, gamma, xi, exposure, counts):
    rate_log = _rate_log(pi, alpha, gamma, xi.double(), exposure.double().log())
    counts = counts.double()
    return (counts * rate_log - rate_log.exp() - torch.lgamma(counts + 1)).sum()


def _sparse_poisson_block(pi, alpha, gamma, xi, exposure, rows, columns, values):
    rate_log = _rate_log(pi, alpha, gamma, xi.double(), exposure.double().log())
    counts = values.double()
    observed = (counts * rate_log[rows, columns] - torch.lgamma(counts + 1)).sum()
    # Implicit zeros contribute -lambda. Their log-factorial is exactly zero.
    return observed - rate_log.exp().sum()


def rna_log_likelihood(data, sample, *, chunk_size=None):
    """Full, exact Poisson log likelihood; chunk_size counts spot rows.

    None evaluates all spot rows together. During fitting, unchunked dense
    observations reuse fixed transformations. Explicit chunks share the same
    latent draw and checkpoint differentiable block intermediates.
    """
    chunk_size = validate_rna_chunk_size(chunk_size)
    counts = data.y
    sparse_counts = isinstance(counts, SparseRNACounts)
    if chunk_size is None:
        latents = (sample["pi"], sample["alpha"], sample["gamma"])
        if sparse_counts:
            return _sparse_poisson_block(*latents, data.xi, data.exposure,
                                         *counts.row_entries(0, data.num_spots))
        constants = data.dense_constants() if isinstance(data, _DenseRNAFitData) else None
        if constants is None:
            return _dense_poisson_block(*latents, data.xi, data.exposure, counts)
        counts64, log_factorial, xi64, log_exposure = constants
        rate_log = _rate_log(*latents, xi64, log_exposure)
        return (counts64 * rate_log - rate_log.exp() - log_factorial).sum()
    value = torch.zeros((), device=data.device, dtype=torch.float64)
    for start in range(0, data.num_spots, chunk_size):
        stop = min(start + chunk_size, data.num_spots)
        args = (sample["pi"][start:stop], sample["alpha"][start:stop], sample["gamma"],
                data.xi, data.exposure[start:stop])
        if sparse_counts:
            function, args = _sparse_poisson_block, (*args, *counts.row_entries(start, stop))
        else:
            function, args = _dense_poisson_block, (*args, counts[start:stop])
        if torch.is_grad_enabled() and any(argument.requires_grad for argument in args):
            # Pass all block-specific tensors explicitly: backward must never
            # close over a loop variable that has advanced to the final block.
            block = checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            block = function(*args)
        value = value + block
    return value


# Observation likelihoods and shared variational state.

def validate_protein_input(data, protein_likelihood):
    """Validate the explicitly selected protein family without altering inputs."""
    if protein_likelihood not in ("hurdle_gamma", "gaussian"):
        raise ValueError("protein_likelihood must be 'hurdle_gamma' or 'gaussian'")
    if not torch.isfinite(data.x).all():
        raise ValueError("Protein measurements must be finite")
    if protein_likelihood == "hurdle_gamma" and (data.x < 0).any():
        raise ValueError("hurdle_gamma requires nonnegative protein measurements")


def _fixed_protein_observations(x):
    """Cache only parameter-independent transforms for one immutable graph input.

    GraphTraining's tensor identity/version key invalidates the owning capture
    when observations change. Keep exactly the original operations and dtypes.
    """
    if x.requires_grad:
        raise ValueError("Fixed protein observations must not require gradients")
    detected = x > 0
    return (detected, detected.to(x.dtype), (~detected).to(x.dtype),
            torch.where(detected, x, torch.ones_like(x)).log())


def _positive_gamma_scores(x, detected, mu, kappa, *, observation_constants=None):
    if observation_constants is None:
        log_x = torch.where(detected, x, torch.ones_like(x)).log()
    else:
        _, detected_float, _, log_x = observation_constants
    rate = kappa / mu
    constant = kappa * rate.log() - torch.lgamma(kappa)
    if observation_constants is None:
        detected_float = detected.to(x.dtype)
    return (detected_float @ constant.T
            + (log_x @ (kappa - 1)).unsqueeze(1) - x @ rate.T)


def _hurdle_scores(x, mu, kappa, eta_bg, eta_fg, marker_mask, *, with_common):
    """Relative type scores and the common log detection factor per cell.

    Per protein we factor out the largest probability of the observed event
    among the available types. A shared detection rate then contributes exactly
    zero to relative scores. Separate support indicators keep 0 * log(0) out of
    matrix products and allow structural zeros without an intensity floor.
    """
    if eta_bg.shape != x.shape[-1:] or eta_fg.shape != eta_bg.shape or marker_mask.shape != mu.shape:
        raise ValueError("Expected two [protein] detection vectors and a [type, protein] marker mask")
    detected = x > 0
    d = detected.to(x.dtype)
    scores = _positive_gamma_scores(x, detected, mu, kappa)

    eta = torch.where(marker_mask, eta_fg, eta_bg)
    log_pos = eta.log()
    log_zero = torch.log1p(-eta)
    common_pos = log_pos.amax(0)
    common_zero = log_zero.amax(0)
    pos_ok, zero_ok = eta > 0, eta < 1
    rel_pos = torch.where(pos_ok, log_pos - common_pos, 0.).to(x.dtype)
    rel_zero = torch.where(zero_ok, log_zero - common_zero, 0.).to(x.dtype)
    # Sum d*pos + (1-d)*zero without creating a cell-by-type-by-protein tensor.
    scores = scores + d @ (rel_pos - rel_zero).T + rel_zero.sum(-1)
    impossible_pos = (~pos_ok & pos_ok.any(0)).to(x.dtype)
    impossible_zero = (~zero_ok & zero_ok.any(0)).to(x.dtype)
    conflicts = d @ (impossible_pos - impossible_zero).T + impossible_zero.sum(-1)
    scores = scores.masked_fill(conflicts > 0, -torch.inf)
    common = None
    if with_common:
        common = torch.where(detected, common_pos.to(x.dtype), common_zero.to(x.dtype)).sum(-1, dtype=torch.float64)
    return scores, common


def _sample_hurdle_scores(x, mu, sample, marker_mask, *, with_common, integrate_log_F=False,
                          observation_constants=None):
    """Factor the ordered hurdle into type-relative scores and a shared term.

    F is the foreground detection probability, R the background/foreground
    ratio. Every detection contributes one common log F. The ELBO can take
    its guide expectation exactly, while zero events use this same joint
    draw of F and R inside the cell mixture.
    """
    if "log_F" not in sample:
        # Direct callers may supply fixed rates, including exact endpoints.
        return _hurdle_scores(x, mu, sample["kappa"], sample["eta_bg"], sample["eta_fg"],
                              marker_mask, with_common=with_common)
    log_F, log_R = sample["log_F"], sample["log_R"]
    log_miss_fg, log_miss_ratio = sample["log_1mF"], sample["log_1mR"]
    # 1-FR = (1-F) + F(1-R). In the other tail log1p preserves a small FR.
    log_FR = log_F + log_R
    log_miss_bg = torch.where(
        log_FR < -math.log(2.),
        torch.log1p(-log_FR.clamp_max(-math.log(2.)).exp()),
        torch.logaddexp(log_miss_fg, log_F + log_miss_ratio))
    # log[(1-F)/(1-FR)] stays accurate even when both miss rates approach one.
    relative_miss_fg = -torch.nn.functional.softplus(log_F + log_miss_ratio - log_miss_fg)
    has_bg, has_fg = (~marker_mask).any(0), marker_mask.any(0)
    relative_hit = torch.where(~marker_mask & has_fg, log_R, 0.)
    relative_miss = torch.where(marker_mask & has_bg, relative_miss_fg, 0.)
    if observation_constants is None:
        detected = x > 0
        scores = _positive_gamma_scores(x, detected, mu, sample["kappa"])
        scores = (scores + detected.to(x.dtype) @ relative_hit.to(x.dtype).T
                  + (~detected).to(x.dtype) @ relative_miss.to(x.dtype).T)
    else:
        detected, detected_float, missing_float, _ = observation_constants
        scores = _positive_gamma_scores(x, detected, mu, sample["kappa"],
                                        observation_constants=observation_constants)
        scores = (scores + detected_float @ relative_hit.to(x.dtype).T
                  + missing_float @ relative_miss.to(x.dtype).T)
    if not with_common:
        return scores, None
    common_hit = sample["expected_log_F"] if integrate_log_F else log_F
    common_hit = common_hit + torch.where(has_fg, 0., log_R)
    common_miss = torch.where(has_bg, log_miss_bg, log_miss_fg)
    common = torch.where(detected, common_hit, common_miss).sum(-1, dtype=torch.float64)
    return scores, common


def gaussian_protein_log_prob(x, mu, variance):
    """Return Gaussian log densities, retaining all type-independent terms.

    Protein variances are shared across types. Measurements and baselines may
    be signed; zero is an ordinary Gaussian observation, not a hurdle event.
    """
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Protein variance must be finite and positive")
    # A prior-predictive draw can carry the float64 precision of the EB hyperparameters.
    dtype = torch.promote_types(mu.dtype, variance.dtype)
    x, mu, variance = x.to(dtype), mu.to(dtype), variance.to(dtype)
    inverse = variance.reciprocal()
    square = torch.einsum("cp,...p->...c", x.square(), inverse).unsqueeze(-1)
    cross = torch.einsum("cp,...kp->...ck", x, mu * inverse.unsqueeze(-2))
    center = (mu.square() * inverse.unsqueeze(-2)).sum(-1).unsqueeze(-2)
    normalizer = (variance.log() + math.log(2 * math.pi)).sum(-1)[..., None, None]
    return -.5 * (normalizer + square - 2 * cross + center)


def protein_log_prob_from_sample(x, mu, sample, protein_likelihood=None, *, marker_mask, relative_detection=False):
    """Score each cell under every candidate type using the protein sample."""
    if protein_likelihood is None:
        protein_likelihood = "gaussian" if "protein_variance" in sample else "hurdle_gamma"
    if protein_likelihood == "gaussian":
        if "protein_variance" not in sample or any(key in sample for key in ("kappa", "eta_bg", "eta_fg")):
            raise ValueError("Invalid Gaussian protein sample")
        return gaussian_protein_log_prob(x, mu, sample["protein_variance"])
    if protein_likelihood == "hurdle_gamma":
        if "kappa" not in sample or "protein_variance" in sample:
            raise ValueError("Hurdle-Gamma samples require kappa and detection rates")
        scores, common = _sample_hurdle_scores(
            x, mu, sample, marker_mask, with_common=not relative_detection)
        return scores if relative_detection else scores + common[:, None]
    raise ValueError("protein_likelihood must be 'hurdle_gamma' or 'gaussian'")


@register_kl(LogNormal, InverseGamma)
def _lognormal_inversegamma_kl(q, p):
    """Analytic KL, including the concentrated inverse-Gamma priors fitted by EB."""
    m, s = q.loc.double(), q.scale.double()
    a, b = p.concentration.double(), p.rate.double()
    # The usual log-Gamma expression subtracts terms of order a*log(a).
    # Separate its Stirling remainder from the two nonnegative moment terms.
    small = a.clamp_max(64.)
    exact = torch.lgamma(small) - (small - .5) * small.log() + small - .5 * math.log(2 * math.pi)
    inv = a.clamp_min(64.).reciprocal()
    series = inv * (1/12 - inv.square() * (1/360 - inv.square()/1260))
    remainder = torch.where(a < 64., exact, series)
    log_precision_ratio = b.log() - a.log() - m + .5 * s.square()
    log_spread_ratio = a.log() + 2 * s.log()
    return (remainder + a * (log_precision_ratio.expm1() - log_precision_ratio)
            + .5 * (log_spread_ratio.expm1() - log_spread_ratio))


def reconstruct_mu(b, delta, marker_mask):
    """The only type-specific mean increments are at known marker pairs."""
    increment = b.new_zeros(marker_mask.shape).masked_scatter(marker_mask, delta)
    return b.unsqueeze(0) + increment




class BaseVariationalState(nn.Module):
    """Shared RNA guide, fixed input data, and EB operations for current models."""

    def __init__(self, data, *, protein_likelihood, eta_mode, observation_mode, rna_chunk_size=None):
        super().__init__()
        validate_protein_input(data, protein_likelihood)
        if observation_mode not in ("rna_protein", "protein_only"):
            raise ValueError("Unknown observation_mode")
        self.observation_mode = observation_mode
        self.eta_mode = eta_mode
        self.protein_likelihood = protein_likelihood
        self.input_metadata = data.metadata()
        concentration = data.pi_prior_concentration
        self.register_buffer("pi_prior_concentration", (
            data.x.new_ones((data.num_spots, data.num_types))
            if concentration is None else concentration.clone()))
        self.register_buffer("marker_mask", data.marker_mask.clone())
        pi, alpha = self._initial_rna(data, rna_chunk_size)
        self.log_nu = nn.Parameter((pi * max(40, 2 * data.num_types) + 0.1).log())
        for name, initial in (("alpha", alpha), ("gamma", data.y.new_zeros(data.num_genes))):
            self.register_parameter(name + "_loc", nn.Parameter(initial.clone()))
            self.register_parameter(name + "_log_scale", nn.Parameter(torch.full_like(initial, math.log(.15))))
            self.register_buffer(name + "_prior_var", data.y.new_tensor(1.0))
        if observation_mode == "protein_only":
            for name in ("alpha_loc", "alpha_log_scale", "gamma_loc", "gamma_log_scale"):
                getattr(self, name).requires_grad_(False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "pi_prior_concentration"
        value = state_dict.get(key)
        if value is not None and (not torch.is_tensor(value)
                or value.shape != self.pi_prior_concentration.shape
                or not torch.isfinite(value).all() or (value <= 0).any()):
            error_msgs.append(key + " must be a finite positive [spots, types] matrix")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def _initial_rna(self, data, chunk_size):
        if self.observation_mode == "protein_only":
            return (data.x.new_full((data.num_spots, data.num_types), 1. / data.num_types),
                    data.x.new_zeros(data.num_spots))
        return _rna_initialization(data, rna_chunk_size=chunk_size)

    def _rna_distributions(self, *, prior=False):
        q = {"pi": Dirichlet(self.pi_prior_concentration if prior else self.log_nu.exp())}
        if self.observation_mode != "protein_only":
            for name in ("alpha", "gamma"):
                loc = getattr(self, name + "_loc")
                q[name] = (Normal(torch.zeros_like(loc), getattr(self, name + "_prior_var").sqrt())
                           if prior else Normal(loc, getattr(self, name + "_log_scale").exp()))
        return q

    def expand_hurdle(self, sample):
        return sample

    def sample(self):
        return self.expand_hurdle({name: q.rsample() for name, q in self.distributions().items()})

    def kl(self):
        q, p = self.distributions(), self.priors()
        rna = q["pi"].mean.new_zeros((), dtype=torch.float64)
        protein = rna.clone()
        for name in q:
            term = kl_divergence(q[name], p[name]).sum(dtype=torch.float64)
            if name in ("pi", "alpha", "gamma"):
                rna = rna + term
            else:
                protein = protein + term
        return rna + protein

    @torch.no_grad()
    def update_empirical_bayes(self, variance_floor=1e-6, *, other=True, kappa=True):
        """Pooled log-space moment M-step; hierarchy centers have their own EB."""
        names = []
        if other:
            for name in (() if self.observation_mode == "protein_only" else ("alpha", "gamma")):
                loc, log_scale = getattr(self, name + "_loc"), getattr(self, name + "_log_scale")
                getattr(self, name + "_prior_var").copy_((loc.square() + (2 * log_scale).exp()).mean().clamp_min(variance_floor))
            names.extend(self._pooled_protein_priors)
        if kappa and self.protein_likelihood == "hurdle_gamma":
            names.append("kappa")
        for name in names:
            loc = getattr(self, name + "_loc")
            if loc.numel():
                center = loc.mean()
                variance = ((loc - center).square() + (2 * getattr(self, name + "_log_scale")).exp()).mean()
                getattr(self, name + "_prior_loc").copy_(center)
                getattr(self, name + "_prior_var").copy_(variance.clamp_min(variance_floor))

    def posterior_moments(self, name, *, space="original"):
        """Current marginal mean/variance, with explicit original or log space.

        Log space is defined only for positive LogNormal latents. RNA alpha
        and gamma already live in their model's unconstrained coordinates.
        """
        if space not in ("original", "log"):
            raise ValueError("space must be original or log")
        q = self.distributions()[name]
        if space == "log":
            if not isinstance(q, LogNormal):
                raise ValueError(f"{name} has no LogNormal marginal")
            return dict(mean=q.loc, variance=q.scale.square())
        return dict(mean=q.mean, variance=q.variance)

    def means(self):
        result = {name: q.mean for name, q in self.distributions().items()}
        self.expand_hurdle(result)
        result["mu"] = reconstruct_mu(result["b"], result["delta"], self.marker_mask)
        return result


def gaussian_initial_locations(data):
    """Locations for the signed baseline, active log increments and log variances."""
    q40 = torch.quantile(data.x, .4, dim=0)
    q80 = torch.quantile(data.x, .8, dim=0)
    log_delta = (q80 - q40).clamp_min(1e-3).log().expand_as(data.marker_mask)[data.marker_mask]
    log_variance = data.x.var(0, unbiased=False).clamp_min(.01).log()
    return q40, log_delta, log_variance


class VariationalState(BaseVariationalState):
    """Mean-field Gaussian state for checkpoints without a marker hierarchy."""
    _pooled_protein_priors = ("b", "delta")

    def __init__(self, data: CellWeaverData, protein_likelihood="gaussian", rna_chunk_size=None,
                 eta_mode="celltype", observation_mode="rna_protein"):
        if protein_likelihood != "gaussian":
            raise ValueError("Use HurdleGammaState for hurdle_gamma")
        if eta_mode != "celltype":
            raise ValueError("Shared hurdle probabilities require hurdle_gamma")
        super().__init__(data, protein_likelihood=protein_likelihood, eta_mode=eta_mode,
                         observation_mode=observation_mode, rna_chunk_size=rna_chunk_size)
        q40, delta_loc, variance_loc = gaussian_initial_locations(data)
        for name, initial in (("b", q40), ("delta", delta_loc), ("protein_variance", variance_loc)):
            self.register_parameter(name + "_loc", nn.Parameter(initial.clone()))
            self.register_parameter(name + "_log_scale", nn.Parameter(torch.full_like(initial, math.log(.1))))
        for name, center in (("b", data.x.new_tensor(0.0)), ("delta", delta_loc.mean())):
            self.register_buffer(name + "_prior_loc", center.clone())
            self.register_buffer(name + "_prior_var", data.x.new_tensor(1.0))
        self.register_buffer("variance_prior_shape", data.x.new_tensor(3.0))
        self.register_buffer("variance_prior_scale", data.x.new_tensor(2.0))

    def priors(self):
        priors = self._rna_distributions(prior=True)
        for name in ("b", "delta"):
            family = Normal if name == "b" else LogNormal
            priors[name] = family(getattr(self, name + "_prior_loc"),
                                  getattr(self, name + "_prior_var").sqrt()).expand(
                                      getattr(self, name + "_loc").shape)
        priors["protein_variance"] = InverseGamma(
            self.variance_prior_shape, self.variance_prior_scale).expand(self.protein_variance_loc.shape)
        return priors

    def distributions(self):
        q = self._rna_distributions()
        for name in ("b", "delta", "protein_variance"):
            family = Normal if name == "b" else LogNormal
            q[name] = family(getattr(self, name + "_loc"), getattr(self, name + "_log_scale").exp())
        return q


def _validate_protein_chunk_size(value):
    validate_positive_int(value, allow_none=True,
        message="chunk_size must be a positive integer number of cell rows, or None")
    return None if value is None else int(value)


def _protein_chunk_rows(value, cell_count, spatial_weights):
    """Fixed mappings use the selected batch. Dynamic distance queries keep their row limit."""
    value = _validate_protein_chunk_size(value)
    if value is not None:
        return value
    if getattr(spatial_weights, "supports_full_mixture", False):
        return max(1, cell_count)
    return 4096


def log_likelihood(data, sample, spatial_weights, *, indices=None, chunk_size=None,
                   phase="joint", rna_chunk_size=None,
                   integrate_log_F=False):
    """True summed log likelihood; a cell minibatch is scaled by N / B.

    RNA mixture/rate arithmetic and scalar reductions use float64 to avoid
    float32 products underflowing before log. Parameters and their stored
    gradients retain the input dtype; no epsilon is added to the Poisson mean.
    The RNA likelihood always enters with coefficient one.
    By default (``rna_chunk_size=None``), the RNA likelihood uses all spots
    in one block for both dense and sparse counts. A positive integer limits
    the number of spots per block and enables activation checkpointing during
    training. Every block contributes to the same summed RNA likelihood.
    """
    rna_chunk_size = validate_rna_chunk_size(rna_chunk_size)
    rna = rna_log_likelihood(data, sample, chunk_size=rna_chunk_size)
    if phase == "rna":
        return rna
    return rna + protein_log_likelihood(
        data, sample, spatial_weights, indices=indices, chunk_size=chunk_size,
        integrate_log_F=integrate_log_F)


def protein_log_likelihood(data, sample, spatial_weights, *, indices=None, chunk_size=None,
                            mu=None, integrate_log_F=False, observation_constants=None):
    """Collapsed protein log likelihood, scaled by N/B for a cell minibatch.

    This is the entire geometry-dependent part of the ELBO. Keeping it
    separate avoids recomputing RNA and KL constants in the geometry block.
    ``sample`` may contain detached posterior draws to keep q fixed.
    Fixed mappings may compute the selected cells' mixtures once per draw;
    splitting that tensor shares one mapping backward across protein chunks.
    """
    if mu is None:
        mu = reconstruct_mu(sample["b"], sample["delta"], data.marker_mask)
    cell_count = data.num_cells if indices is None else len(indices)
    chunk_size = _protein_chunk_rows(chunk_size, cell_count, spatial_weights)
    if observation_constants is not None:
        if indices is not None or chunk_size < cell_count or observation_constants[0].shape != data.x.shape:
            raise ValueError("Cached protein observations require the full unchanged cell batch")
    protein = torch.zeros((), device=data.device, dtype=torch.float64)
    mixture_chunks = None
    if getattr(spatial_weights, "supports_full_mixture", False):
        mixture = spatial_weights(sample["pi"], indices)
        mixture_chunks = (mixture,) if cell_count <= chunk_size else torch.split(mixture, chunk_size, dim=0)
    for chunk, start in enumerate(range(0, cell_count, chunk_size)):
        ids = slice(start, start + chunk_size) if indices is None else indices[start:start + chunk_size]
        mixture = spatial_weights(sample["pi"], ids) if mixture_chunks is None else mixture_chunks[chunk]
        log_mixture = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
        x = data.x[ids]
        if "protein_variance" in sample:
            score = gaussian_protein_log_prob(x, mu, sample["protein_variance"])
            common = None
        else:
            score, common = _sample_hurdle_scores(x, mu, sample, data.marker_mask,
                with_common=True, integrate_log_F=integrate_log_F,
                observation_constants=observation_constants)
        # Each cell mixture is a spatially weighted average of spot proportions.
        mixed = torch.logsumexp(log_mixture + score, dim=1).sum(dtype=torch.float64)
        protein = protein + mixed
        if common is not None:
            protein = protein + common.sum()
    return protein * (data.num_cells / cell_count)



# Protein priors, guides, analytic KLs and hierarchy empirical Bayes.

# Shared scale initialization, guide layout and hierarchy EB.
def resolve_init_tau(s0, init_tau=None, init_log_tau_sd=.25):
    """Resolve the initial q(tau) median, matching E_q[tau**2] to s0**2.

    q(log tau) has SD init_log_tau_sd, so its RMS is
    init_tau * exp(init_log_tau_sd**2). Explicit medians remain unchanged.
    """
    for name, value in (("s0", s0), ("init_log_tau_sd", init_log_tau_sd)):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if init_tau is None:
        init_tau = s0 * math.exp(-init_log_tau_sd * init_log_tau_sd)
        if not math.isfinite(init_tau) or init_tau <= 0:
            raise ValueError('Automatic init_tau is not finite and positive; check s0 and init_log_tau_sd')
    elif isinstance(init_tau, bool) or not math.isfinite(init_tau) or init_tau <= 0:
        raise ValueError('init_tau must be finite and positive, or None for automatic initialization')
    return init_tau


LOG2PI = math.log(2 * math.pi)


def _lognormal_moments(loc, variance, space):
    """Convert already selected log-Normal moments; callers validate space."""
    if space == 'log':
        return dict(mean=loc, variance=variance)
    return dict(mean=(loc + .5 * variance).exp(),
                variance=variance.expm1() * (2 * loc + variance).exp())


class MeanFieldGuide(Distribution):
    """One vector-valued event with independently reparameterized coordinates."""
    arg_constraints = {}
    support = constraints.real_vector
    has_rsample = True

    def __init__(self, loc, log_scale):
        self.loc = loc
        self.log_scale = log_scale
        self.scale = log_scale.exp()
        super().__init__(torch.Size(), loc.shape, validate_args=False)

    @property
    def mean(self):
        return self.loc

    @property
    def variance(self):
        return self.scale.square()

    def rsample_from_noise(self, noise):
        if noise.shape[-1:] != self.event_shape:
            raise ValueError('Base noise must end in the guide event dimension')
        return self.loc + self.scale * noise

    def rsample(self, sample_shape=torch.Size()):
        noise = torch.randn(sample_shape + self.event_shape, dtype=self.loc.dtype, device=self.loc.device)
        return self.rsample_from_noise(noise)

    def log_prob(self, value):
        standardized = (value - self.loc) / self.scale
        return (-.5 * (standardized.square() + LOG2PI) - self.log_scale).sum(-1, dtype=torch.float64)

    def entropy(self):
        return .5 * self.event_shape[0] * (1 + LOG2PI) + self.log_scale.sum(dtype=torch.float64)


def groups_from_mask(mask):
    """Active marker-pair indices grouped by protein, including empty groups."""
    groups = [[] for _ in range(mask.shape[1])]
    for pair, protein in enumerate(mask.nonzero()[:, 1].tolist()):
        groups[protein].append(pair)
    return groups


def initialize_marker_guide(model, data, *, s0, init_tau, init_log_tau_sd, delta_loc, delta_log_scale):
    """Pack h=log(tau) then z=log(delta) for each active protein.

    Exposed marker increments follow marker_mask.nonzero() order. The index
    buffers translate between these two orders and are rebuilt from the mask.
    The _uhn_ state keys are part of the checkpoint format.
    """
    groups = groups_from_mask(data.marker_mask)
    model._uhn_specs = [(protein, pairs) for protein, pairs in enumerate(groups) if pairs]
    h_positions = []
    num_pairs = sum(map(len, groups))
    if delta_loc.shape != (num_pairs,) or delta_log_scale.shape != delta_loc.shape:
        raise ValueError('Marker initialization must provide one log mean and log scale per active pair')
    z_positions = [0] * num_pairs
    pair_h = [0] * num_pairs
    theta = data.x.new_zeros(data.num_proteins)
    offset = 0
    for protein, pairs in model._uhn_specs:
        h_positions.append(offset)
        for rank, pair in enumerate(pairs, start=1):
            z_positions[pair] = offset + rank
            pair_h[pair] = offset
        offset += len(pairs) + 1
        theta[protein] = delta_loc[pairs].mean()

    indices = {
        'h_positions': h_positions,
        'z_positions': z_positions,
        'pair_h': pair_h,
        'active_proteins': [protein for protein, _ in model._uhn_specs],
        'pair_counts': [len(pairs) for _, pairs in model._uhn_specs],
    }
    for name, values in indices.items():
        index = torch.tensor(values, dtype=torch.long, device=data.device)
        model.register_buffer('_uhn_' + name, index, persistent=False)
    model.register_buffer('_uhn_pair_protein', data.marker_mask.nonzero()[:, 1], persistent=False)
    model.register_buffer('_uhn_theta', theta)
    model.register_buffer('_uhn_s0', data.x.new_tensor(s0))
    loc = delta_loc.new_full((offset,), math.log(init_tau))
    log_scale = delta_loc.new_full((offset,), math.log(init_log_tau_sd))
    loc[model._uhn_z_positions] = delta_loc
    log_scale[model._uhn_z_positions] = delta_log_scale
    model.marker_loc = nn.Parameter(loc)
    model.marker_log_scale = nn.Parameter(log_scale)


def validate_marker_parameters(model, parameters):
    """Validate the saved marker vectors before installing the trained state."""
    for name in ('marker_loc', 'marker_log_scale'):
        value = parameters.get(name)
        if (not torch.is_tensor(value) or not value.is_floating_point()
                or value.shape != model.marker_loc.shape or not torch.isfinite(value).all()):
            raise ValueError(f'Checkpoint {name} must be a finite vector in marker event order')


def _marker_expectations(model):
    h = model.marker_loc[model._uhn_h_positions].double()
    vh = model.marker_log_scale[model._uhn_h_positions].exp().double().square()
    z = model.marker_loc[model._uhn_z_positions].double()
    total = z.new_zeros(model._uhn_theta.shape).scatter_add_(0, model._uhn_pair_protein, z)
    center = total[model._uhn_active_proteins] / model._uhn_pair_counts
    return h, vh, center


def _diagnostic_rows(model, h, vh, center):
    # Transfer the reporting values together instead of synchronizing once per field.
    values = torch.stack((model._uhn_theta[model._uhn_active_proteins].double(),
                          center, h, vh, h + .5 * vh, 2 * (h + vh)), dim=1).tolist()
    rows = []
    for (protein, pairs), (theta, target, loc, variance, log_first, log_second) in zip(model._uhn_specs, values):
        rows.append(dict(protein_index=protein, n_active_types=len(pairs), theta=theta,
                         theta_target=target, simple_mean_log_delta=target,
                         log_tau_mean=loc, log_tau_variance=variance,
                         log_E_tau=log_first, log_E_tau2=log_second))
    return rows


@torch.no_grad()
def scale_target(model, rows=None):
    if rows is None:
        h, vh, _ = _marker_expectations(model)
        logs = 2 * (h + vh)
    else:
        logs = torch.tensor([row['log_E_tau2'] for row in rows], dtype=torch.float64)
    if not logs.numel():
        raise ValueError('s0 has no EB target without active proteins')
    return float((.5 * (torch.logsumexp(logs, 0) - math.log(len(logs)))).exp())


@torch.no_grad()
def update_hierarchy_eb(model, *, theta=True, scale=True):
    """Maximize the expected marker log prior at the current mean-field factors."""
    if not model._uhn_specs:
        return dict(theta_updated=False, scale_updated=False, old_s0=float(model._uhn_s0),
                    new_s0=float(model._uhn_s0), scale_target=None,
                    proteins_in_scale_eb=0, singleton_proteins=0,
                    kl_before=0., kl_after=0., kl_decrease=0., rows=[])
    h, vh, center = _marker_expectations(model)
    rows = _diagnostic_rows(model, h, vh, center)
    target = scale_target(model, rows) if scale else None
    if scale and (not math.isfinite(target) or target <= 0):
        raise FloatingPointError('s0 EB target must be finite and positive')
    old_theta, old_s0 = model._uhn_theta.clone(), model._uhn_s0.clone()
    guide = model.hierarchy_guide()
    prior = model.priors()['delta']
    before = float(kl_divergence(guide, prior))
    try:
        if theta:
            model._uhn_theta.index_copy_(0, model._uhn_active_proteins, center.to(old_theta))
        if scale:
            model._uhn_s0.fill_(target)
        after = float(kl_divergence(guide, prior))
        if not math.isfinite(after) or after > before + 2e-6 * max(1., abs(before), abs(after)):
            raise FloatingPointError('Fixed-guide hierarchy EB increased KL')
    except Exception:
        model._uhn_theta.copy_(old_theta)
        model._uhn_s0.copy_(old_s0)
        raise
    for row, new_theta in zip(rows, model._uhn_theta[model._uhn_active_proteins].tolist()):
        row['theta_after'] = new_theta
    return dict(theta_updated=theta, scale_updated=scale, old_s0=float(old_s0),
                new_s0=float(model._uhn_s0), scale_target=target,
                proteins_in_scale_eb=len(rows), singleton_proteins=sum(r['n_active_types'] == 1 for r in rows),
                kl_before=before, kl_after=after, kl_decrease=before-after, rows=rows)


# Ordered foreground/background detection for hurdle-Gamma observations.
class LogitBeta(Distribution):
    """Distribution of logit(X) for X ~ Beta(alpha, beta), with analytic KL."""
    arg_constraints = {"alpha": constraints.positive, "beta": constraints.positive}
    support = constraints.real
    has_rsample = True

    def __init__(self, alpha, beta):
        self.alpha, self.beta = torch.broadcast_tensors(alpha, beta)
        super().__init__(self.alpha.shape)

    @property
    def mean(self):
        return self.alpha.digamma() - self.beta.digamma()

    def rsample(self, sample_shape=torch.Size()):
        # G_a = G_(a+1) * U**(1/a). Work with log G directly: even for small
        # a this avoids underflow in a Gamma draw and in forming G_a/(G_a+G_b).
        shapes = torch.stack((self.alpha, self.beta), dim=-1)
        augmented = Gamma(shapes + 1., torch.ones_like(shapes)).rsample(sample_shape)
        neg_log_uniform = torch.empty_like(augmented).exponential_()
        log_gamma = augmented.log() - neg_log_uniform / shapes
        return log_gamma[..., 0] - log_gamma[..., 1]

    def log_prob(self, logits):
        # Includes the logistic transformation's Jacobian.
        log_normalizer = self.alpha.lgamma() + self.beta.lgamma() - (self.alpha + self.beta).lgamma()
        return self.alpha * F.logsigmoid(logits) + self.beta * F.logsigmoid(-logits) - log_normalizer


@register_kl(LogitBeta, LogitBeta)
def _logit_beta_kl(q, p):
    # KL is invariant under the common invertible logit transform.
    return kl_divergence(Beta(q.alpha, q.beta), Beta(p.alpha, p.beta))


def initial_detection_log_shapes(x):
    """Initialize log(alpha),log(beta) in [protein, F/R, shape] layout."""
    n = x.shape[0]
    positive = (x > 0).sum(0).double()
    # Use the exact foreground conjugate posterior when every cell detects
    # this protein. On mixed columns use only a weak pooled-rate initializer.
    rate = positive / n
    mixed_weight = min(n, 8)
    alpha_f = torch.where(positive == n, positive + 2., 2. + mixed_weight * rate)
    beta_f = torch.where(positive == n, torch.ones_like(rate), 1. + mixed_weight * (1. - rate))
    f_shapes = torch.stack((alpha_f, beta_f), dim=-1)
    return torch.stack((f_shapes, torch.ones_like(f_shapes)), dim=1).log()


def detection_logs(logits):
    f, r = logits.unbind(-1)
    return {"log_F": F.logsigmoid(f), "log_1mF": F.logsigmoid(-f),
            "log_R": F.logsigmoid(r), "log_1mR": F.logsigmoid(-r)}


def detection_moments(q):
    total = q.alpha + q.beta
    mean = q.alpha / total
    variance = mean * (q.beta / total) / (total + 1.)
    f, r = mean.unbind(-1)
    vf, vr = variance.unbind(-1)
    # Var(FR) under independent F and R. This form stays accurate near 1.
    return {"eta_fg": {"mean": f, "variance": vf},
            "eta_bg": {"mean": f * r, "variance": vf * vr + vf * r.square() + vr * f.square()}}


# Hurdle-Gamma marker hierarchy; the old state name remains an alias.
MODEL_VERSION = 8


class UnifiedPrior(Distribution):
    """Packed log-tau/log-delta hierarchy followed by independent log-kappa."""
    arg_constraints = {}
    support = constraints.real_vector
    has_rsample = True

    def __init__(self, model):
        self.owner = model
        super().__init__(torch.Size(), torch.Size([model._uhn_dimension]), validate_args=False)

    @property
    def mean(self):
        m = self.owner
        mean_log_tau = m._uhn_s0.log() - (0.5772156649015329 + math.log(2)) / 2
        return torch.cat([*[torch.cat([mean_log_tau.reshape(1), m._uhn_theta[p].expand(len(ids))])
                            for p, ids in m._uhn_specs], m.kappa_prior_loc.expand_as(m.kappa_loc)])

    def rsample(self, sample_shape=torch.Size()):
        m, out = self.owner, []
        log_kappa = Normal(m.kappa_prior_loc, m.kappa_prior_var.sqrt()).expand(m.kappa_loc.shape).rsample(sample_shape)
        for p, ids in m._uhn_specs:
            tau = HalfNormal(m._uhn_s0).rsample(sample_shape)
            noise = torch.randn(sample_shape + (len(ids),), device=tau.device, dtype=tau.dtype)
            z = m._uhn_theta[p] + tau[..., None] * noise
            out.append(torch.cat([tau.log()[..., None], z], -1))
        return torch.cat([*out, log_kappa], -1)

    def log_prob(self, value):
        m, w = self.owner, value.double()
        h = w[..., m._uhn_h_positions]
        total = (HalfNormal(m._uhn_s0.double()).log_prob(h.exp()) + h).sum(-1)
        log_kappa = w[..., m._uhn_kappa_positions]
        # log kappa has a Normal prior (the transformed native LogNormal prior).
        total += Normal(m.kappa_prior_loc.double(), m.kappa_prior_var.double().sqrt()).log_prob(log_kappa).sum(-1)
        z = w[..., m._uhn_z_positions]
        total += Normal(m._uhn_theta[m._uhn_pair_protein].double(),
                        w[..., m._uhn_pair_h].exp()).log_prob(z).sum(-1)
        return total


@register_kl(MeanFieldGuide, UnifiedPrior)
def marker_kappa_kl(q, p):
    """Exact joint KL, registered for both Pyro and the CUDA objective.

    KL = -H(q) - E[log p]; the prior sum has tau, delta|tau and kappa terms.
    """
    model = p.owner
    loc, variance = q.loc.double(), q.scale.double().square()
    tau_index = model._uhn_h_positions
    log_tau, log_tau_variance = loc[tau_index], variance[tau_index]
    s0 = model._uhn_s0.double()
    # E[log p(log tau)]: the HalfNormal density includes the log Jacobian.
    expected_log_prior = (.5 * math.log(2 / math.pi) - s0.log()
            - .5 * (2 * log_tau + 2 * log_tau_variance).exp() / s0.square() + log_tau).sum()
    delta_index = model._uhn_z_positions
    if delta_index.numel():
        pair_tau_index, proteins = model._uhn_pair_h, model._uhn_pair_protein
        residual = loc[delta_index] - model._uhn_theta[proteins].double()
        # Independence gives E[tau^-2] * E[(log delta - theta)^2].
        weighted_square = ((-2 * loc[pair_tau_index] + 2 * variance[pair_tau_index]).exp()
                           * (variance[delta_index] + residual.square()))
        expected_log_prior = expected_log_prior + (
            -.5 * LOG2PI - loc[pair_tau_index] - .5 * weighted_square).sum()
    kappa_index = model._uhn_kappa_positions
    prior_variance = model.kappa_prior_var.double()
    # Add the ordinary log-kappa Normal prior once, then subtract q entropy.
    expected_log_prior = expected_log_prior + (-.5 * (
        LOG2PI + prior_variance.log()
        + (variance[kappa_index] + (loc[kappa_index] - model.kappa_prior_loc.double()).square())
        / prior_variance)).sum()
    return -q.entropy() - expected_log_prior


DEFAULT_S0 = 1e-3


class HurdleGammaState(BaseVariationalState):
    """Hurdle-Gamma model with RNA and protein variational factors.

    Protein factors cover b/kappa and independent log(tau)/log(delta).
    Detection uses independent Beta guides for foreground F and background ratio R.
    init_tau=None sets the initial q(tau) RMS to s0; an explicit value is its median.
    Metadata records the resolved median for restoration without reinitialization.
    theta, s0, EB prior moments and fixed markers are buffers; initial values are
    kept separately in an unregistered record.
    """
    _pooled_protein_priors = ('b',)

    def __init__(self, data, *, s0=DEFAULT_S0,
                 init_tau=None, init_log_tau_sd=.25,
                 rna_chunk_size=None,
                 observation_mode='rna_protein', _initialization_record=None):
        init_tau = resolve_init_tau(s0, init_tau, init_log_tau_sd)
        super().__init__(data, protein_likelihood='hurdle_gamma',
                         eta_mode='ordered-fg-bg-vi', observation_mode=observation_mode,
                         rna_chunk_size=rna_chunk_size)
        # Only checkpoint restoration reuses a saved record. New fits use measured intensities.
        if _initialization_record is None:
            record = prepare_protein_initialization(data)
        else:
            record = deepcopy(_initialization_record)
        self.eta_log_shapes = nn.Parameter(initial_detection_log_shapes(data.x))
        self.initialization_record = record
        for name in ('b', 'kappa'):
            self.register_parameter(name + '_loc', nn.Parameter(record['log_means'][name].to(data.x).clone()))
            self.register_parameter(name + '_log_scale', nn.Parameter(record['log_scales'][name].to(data.x).clone()))
        for name, value in record['priors'].items():
            self.register_buffer(name, value.to(data.x).clone())
        self._hierarchy_settings = dict(s0=s0, init_tau=init_tau, init_log_tau_sd=init_log_tau_sd)
        initialize_marker_guide(self, data, **self._hierarchy_settings,
            delta_loc=record['log_means']['delta'].to(data.x),
            delta_log_scale=record['log_scales']['delta'].to(data.x))
        marker_dimension = self.marker_loc.numel()
        self._uhn_dimension = marker_dimension + data.num_proteins
        self.register_buffer('_uhn_kappa_positions', torch.arange(marker_dimension, self._uhn_dimension,
                             device=data.device), persistent=False)

    def hierarchy_guide(self):
        return MeanFieldGuide(torch.cat((self.marker_loc, self.kappa_loc)),
                              torch.cat((self.marker_log_scale, self.kappa_log_scale)))

    def detection_guide(self):
        alpha, beta = self.eta_log_shapes.exp().unbind(-1)
        return LogitBeta(alpha, beta)

    def detection_positive_log_mean(self):
        """E_q[log F] used to integrate the type-common positive-detection term."""
        f_alpha, f_beta = self.eta_log_shapes[:, 0, :].exp().unbind(-1)
        return f_alpha.digamma() - (f_alpha + f_beta).digamma()

    def distributions(self):
        q = self._rna_distributions()
        q['b'] = LogNormal(self.b_loc, self.b_log_scale.exp())
        q['delta'] = self.hierarchy_guide()
        q['eta_logits'] = self.detection_guide()
        return q

    def priors(self):
        p = self._rna_distributions(prior=True)
        p['b'] = LogNormal(self.b_prior_loc, self.b_prior_var.sqrt()).expand(self.b_loc.shape)
        p['delta'] = UnifiedPrior(self)
        ones = torch.ones_like(self.eta_log_shapes[:, :, 0])
        alpha = torch.stack((2. * ones[:, 0], ones[:, 1]), dim=-1)
        p['eta_logits'] = LogitBeta(alpha, ones)
        return p

    def _unpack_hierarchy(self, sample):
        joint = sample['delta']
        sample['kappa'] = joint[..., self._uhn_kappa_positions].exp()
        sample['delta'] = joint[..., self._uhn_z_positions].exp()

    def expand_hurdle(self, sample):
        self._unpack_hierarchy(sample)
        sample.update(detection_logs(sample['eta_logits']))
        sample['eta_fg'] = sample['log_F'].exp()
        sample['eta_bg'] = (sample['log_F'] + sample['log_R']).exp()
        sample['expected_log_F'] = self.detection_positive_log_mean()
        return sample

    def means(self):
        distributions = self.distributions()
        detection = detection_moments(distributions.pop('eta_logits'))
        result = {k: v.mean for k, v in distributions.items()}
        result.update({name: value['mean'] for name, value in detection.items()})
        q = distributions['delta']
        result['delta'] = q.loc + .5 * q.variance
        self._unpack_hierarchy(result)
        result['mu'] = reconstruct_mu(result['b'], result['delta'], self.marker_mask)
        return result

    @property
    def theta(self):
        """Per-protein EB center of log(delta), including inactive proteins."""
        return self._uhn_theta.clone()

    @property
    def s0(self):
        """Current HalfNormal prior scale, an EB hyperparameter."""
        return self._uhn_s0.clone()

    @property
    def active_proteins(self):
        """Protein indices in the order returned by tau posterior moments."""
        return self._uhn_active_proteins.clone()

    def posterior_moments(self, name, *, space='original'):
        """Differentiable marginal moments in original or log space.

        Delta follows marker-pair order; tau follows active-protein order.
        Original-space moments include the exact LogNormal correction.
        """
        if name in ('eta_fg', 'eta_bg'):
            if space != 'original':
                raise ValueError('Detection-rate posterior moments are reported on the probability scale')
            return detection_moments(self.detection_guide())[name]
        if name not in ('delta', 'tau', 'kappa'):
            return super().posterior_moments(name, space=space)
        if space not in ('original', 'log'):
            raise ValueError('space must be original or log')
        if name == 'kappa':
            loc, variance = self.kappa_loc, self.kappa_log_scale.exp().square()
        else:
            index = self._uhn_h_positions if name == 'tau' else self._uhn_z_positions
            loc = self.marker_loc[index]
            variance = self.marker_log_scale[index].exp().square()
        return _lognormal_moments(loc, variance, space)

    def hierarchy_metadata(self):
        """Constructor and model specification for strict current-state loading."""
        return dict(version=MODEL_VERSION, groups=groups_from_mask(self.marker_mask),
            **self._hierarchy_settings,
            tau_prior='HalfNormal(s0)',
            conditional_prior='log(delta_cp) ~ Normal(theta_p,tau_p**2)',
            tau_parameterization='absolute log-increment scale; conditional SD=tau',
            theta='per-protein EB point estimate',
            eta_mode='ordered-fg-bg-vi',
            detection_prior='uniform on 0 < eta_bg < eta_fg < 1',
            detection_guide='independent Beta on F=eta_fg and R=eta_bg/eta_fg',
            protein_guide='mean_field',
            kl_method='fully analytic Gaussian and LogNormal moments',
            kappa_prior_counted_once=True,
            singleton_policy='same hierarchy and s0 EB as every other active protein', r_p=False)

    @classmethod
    def from_state_dict(cls, data, parameters, metadata, *, initialization_record):
        """Validate the saved Hurdle-Gamma hierarchy and restore the trained parameters."""
        spec = metadata['unified_halfnormal_hierarchy']
        if (spec.get('version') != MODEL_VERSION or spec.get('protein_guide') != 'mean_field'
                or spec.get('eta_mode') != 'ordered-fg-bg-vi'
                or metadata.get('eta_mode') != 'ordered-fg-bg-vi'):
            raise ValueError('Incompatible Hurdle-Gamma checkpoint. Expected a supported mean-field '
                             'hierarchy with ordered foreground and background detection rates.')
        if (spec['groups'] != groups_from_mask(data.marker_mask)
                or spec.get('conditional_prior') != 'log(delta_cp) ~ Normal(theta_p,tau_p**2)'
                or 'quadrature_points' in spec):
            raise ValueError('Incompatible Hurdle-Gamma marker hierarchy. Check the marker groups and conditional prior.')
        shapes = parameters.get('eta_log_shapes')
        if (not torch.is_tensor(shapes) or not shapes.is_floating_point()
                or shapes.shape != (data.num_proteins, 2, 2)):
            raise ValueError('Checkpoint requires log Beta shapes [proteins, 2, 2]')
        concentrations = shapes.double().exp()
        if not torch.isfinite(concentrations).all() or (concentrations <= 0).any():
            raise ValueError('Checkpoint Beta shapes must be finite and positive')
        if initialization_record is None:
            raise ValueError('Hurdle-Gamma checkpoint requires the original protein initialization record')
        if not torch.equal(parameters['marker_mask'].to(data.device), data.marker_mask):
            raise ValueError('Hurdle-Gamma marker mask differs')
        model = cls(data, _initialization_record=initialization_record,
            observation_mode=metadata['observation_mode'],
            rna_chunk_size=metadata.get('rna_chunk_size'),
            **{key: spec[key] for key in ('s0', 'init_tau', 'init_log_tau_sd')})
        validate_marker_parameters(model, parameters)
        model.load_state_dict(parameters, strict=True)
        return model


# Gaussian marker hierarchy and pooled residual-variance EB.
class MarkerPrior(Distribution):
    """Density with respect to dh dz, h=log(tau), z=log(delta)."""
    arg_constraints = {}
    support = constraints.real_vector
    has_rsample = True

    def __init__(self, model):
        self.owner = model
        super().__init__(torch.Size(), torch.Size((model.marker_loc.numel(),)), validate_args=False)

    @property
    def mean(self):
        model = self.owner
        mean_h = model._uhn_s0.log() - .5 * (math.log(2) + 0.5772156649015329)
        return self._pack(mean_h.expand_as(model._uhn_active_proteins), model._uhn_theta[model._uhn_pair_protein])

    def _pack(self, h, z):
        m = self.owner
        packed = h.new_empty(h.shape[:-1] + self.event_shape)
        packed[..., m._uhn_h_positions] = h
        packed[..., m._uhn_z_positions] = z
        return packed

    def rsample(self, sample_shape=torch.Size()):
        model = self.owner
        tau = HalfNormal(model._uhn_s0).expand(model._uhn_active_proteins.shape).rsample(sample_shape)
        noise = torch.randn(sample_shape + model._uhn_pair_protein.shape, device=tau.device, dtype=tau.dtype)
        z = model._uhn_theta[model._uhn_pair_protein] + tau[..., model._uhn_pair_group] * noise
        return self._pack(tau.log(), z)

    def log_prob(self, value):
        m, value = self.owner, value.double()
        h, z = value[..., m._uhn_h_positions], value[..., m._uhn_z_positions]
        tau_density = HalfNormal(m._uhn_s0.double()).log_prob(h.exp()) + h
        increments = Normal(m._uhn_theta[m._uhn_pair_protein].double(), h[..., m._uhn_pair_group].exp())
        return tau_density.sum(-1) + increments.log_prob(z).sum(-1)


@register_kl(MeanFieldGuide, MarkerPrior)
def _marker_kl(q, p):
    """KL for independent log tau and log increments under the hierarchical prior."""
    m = p.owner
    variance = q.scale.double().square()
    h, vh = q.loc[m._uhn_h_positions].double(), variance[m._uhn_h_positions]
    s0 = m._uhn_s0.double()
    tau_logp = (.5 * math.log(2 / math.pi) - s0.log() + h
                - .5 * (2 * (h - s0.log() + vh)).exp())
    iz, j = m._uhn_z_positions, m._uhn_pair_group
    residual = q.loc[iz].double() - m._uhn_theta[m._uhn_pair_protein].double()
    # Independence under q factors E[(z-theta)^2 / tau^2] into two moments.
    squared = (variance[iz] + residual.square()) * (2 * (vh[j] - h[j])).exp()
    delta_logp = -.5 * math.log(2 * math.pi) - h[j] - .5 * squared
    return -q.entropy() - tau_logp.sum() - delta_logp.sum()


def _inverse_gamma_eb(loc, log_scale):
    """Maximize E_q[log p(v|a,b)] over shared shape a and scale b."""
    loc, log_scale = loc.double(), log_scale.double()
    mean_loc = loc.mean()
    half_variance = .5 * (2 * log_scale).exp()
    relative = (mean_loc - loc) + half_variance
    # Gap = mean(m) + log mean E[1/v]. Avoid cancellation if all variances
    # nearly agree. The exact mean of relative is mean(half_variance).
    if relative.abs().max() < .5:
        gap = (half_variance.mean() + (relative.expm1() - relative).mean()).log1p()
    else:
        gap = torch.logsumexp(relative, dim=0) - math.log(loc.numel())
    d = float(gap)
    if not math.isfinite(d) or d <= 0:
        raise FloatingPointError('Variance EB requires a finite positive precision Jensen gap')

    def score(shape):
        # log(a)-digamma(a) loses precision at very large a.
        if shape > 1e4:
            inv = 1 / shape
            return inv * (.5 + inv * (1/12 - inv**2 / 120)) - d
        return math.log(shape) - digamma(shape) - d

    # 1/(2a) <= log(a)-digamma(a) <= 1/a. Slightly widen the
    # bracket so the limiting roots also survive floating point rounding.
    shape = brentq(score, .49 / d, 1.01 / d, xtol=5e-324, rtol=1e-14)
    scale = (math.log(shape) + mean_loc - gap).exp()
    if not math.isfinite(shape) or not bool(torch.isfinite(scale) & (scale > 0)):
        raise FloatingPointError('Variance EB optimum exceeds the representable range')
    return shape, scale


class GaussianHierarchyState(BaseVariationalState):
    """Signed baseline, positive marker increments and per-protein residual variance."""
    _pooled_protein_priors = ('b',)

    def __init__(self, data, *, s0=1., init_tau=None, init_log_tau_sd=.25,
                 observation_mode='rna_protein',
                 rna_chunk_size=None, _restoring=False):
        init_tau = resolve_init_tau(s0, init_tau, init_log_tau_sd)
        super().__init__(data, protein_likelihood='gaussian', eta_mode='celltype',
                         observation_mode=observation_mode, rna_chunk_size=rna_chunk_size)
        guide_sd = .1
        delta_sd = min(guide_sd, init_tau)
        if _restoring:
            # Only allocate the checkpoint layout. The strict load below supplies
            # the trained parameters for both quantile- and mixture-initialized fits.
            b = variance_loc = log_delta_by_protein = data.x.new_zeros(data.num_proteins)
        else:
            b, delta, variance, diagnostics = ordered_two_normal_initialization(data)
            self.initialization_record = {'diagnostics': diagnostics}
            # Match the fitted means on the measurement scale, E[exp(Z)].
            variance_loc = variance.log() - .5 * guide_sd**2
            log_delta_by_protein = delta.log() - .5 * delta_sd**2
        pair_protein = data.marker_mask.nonzero()[:, 1]
        delta_loc = log_delta_by_protein[pair_protein]
        for name, initial in [('b', b), ('protein_variance', variance_loc)]:
            self.register_parameter(name + '_loc', nn.Parameter(initial.clone()))
            self.register_parameter(name + '_log_scale', nn.Parameter(torch.full_like(initial, math.log(guide_sd))))
        self.register_buffer('b_prior_loc', data.x.new_tensor(0.))
        self.register_buffer('b_prior_var', data.x.new_tensor(1.))
        self.register_buffer('variance_prior_shape', data.x.new_tensor(3., dtype=torch.float64))
        self.register_buffer('variance_prior_scale', data.x.new_tensor(2., dtype=torch.float64))

        self._hierarchy_settings = dict(s0=s0, init_tau=init_tau, init_log_tau_sd=init_log_tau_sd)
        initialize_marker_guide(self, data, **self._hierarchy_settings, delta_loc=delta_loc,
                                delta_log_scale=torch.full_like(delta_loc, math.log(delta_sd)))
        # theta uses the original protein axis, but tau only has active proteins.
        self.register_buffer('_uhn_pair_group', torch.searchsorted(
            self._uhn_active_proteins, pair_protein.contiguous()), persistent=False)

    @property
    def theta(self):
        return self._uhn_theta.clone()

    @property
    def s0(self):
        return self._uhn_s0.clone()

    @property
    def active_proteins(self):
        return self._uhn_active_proteins.clone()

    def hierarchy_guide(self):
        return MeanFieldGuide(self.marker_loc, self.marker_log_scale)

    def distributions(self):
        q = self._rna_distributions()
        q['b'] = Normal(self.b_loc, self.b_log_scale.exp())
        q['delta'] = self.hierarchy_guide()
        q['protein_variance'] = LogNormal(self.protein_variance_loc, self.protein_variance_log_scale.exp())
        return q

    def priors(self):
        p = self._rna_distributions(prior=True)
        p['b'] = Normal(self.b_prior_loc, self.b_prior_var.sqrt()).expand(self.b_loc.shape)
        p['delta'] = MarkerPrior(self)
        variance_prior = InverseGamma(self.variance_prior_shape, self.variance_prior_scale)
        p['protein_variance'] = variance_prior.expand(self.protein_variance_loc.shape)
        return p

    def expand_hurdle(self, sample):
        sample['delta'] = sample['delta'][..., self._uhn_z_positions].exp()
        # Prior samples use float64 EB hyperparameters; the likelihood uses
        # the observation dtype, also used by the replayed posterior draws.
        sample['protein_variance'] = sample['protein_variance'].to(sample['b'])
        return sample

    def means(self):
        q = self.distributions()
        result = {key: dist.mean for key, dist in q.items()}
        log_means = q['delta'].loc + .5 * q['delta'].variance
        result['delta'] = log_means[self._uhn_z_positions].exp()
        result['tau'] = log_means[self._uhn_h_positions].exp()
        result['mu'] = reconstruct_mu(result['b'], result['delta'], self.marker_mask)
        return result

    def posterior_moments(self, name, *, space='original'):
        if name not in ('tau', 'delta'):
            return super().posterior_moments(name, space=space)
        if space not in ('original', 'log'):
            raise ValueError('space must be original or log')
        q = self.hierarchy_guide()
        index = self._uhn_h_positions if name == 'tau' else self._uhn_z_positions
        loc, var = q.loc[index], q.variance[index]
        return _lognormal_moments(loc, var, space)

    @torch.no_grad()
    def update_empirical_bayes(self, variance_floor=1e-6, *, other=True, kappa=True,
                               theta=True, scale=True):
        if other:
            shape, variance_scale = _inverse_gamma_eb(self.protein_variance_loc,
                                                      self.protein_variance_log_scale)
            if theta or scale:
                update_hierarchy_eb(self, theta=theta, scale=scale)
            self.variance_prior_shape.fill_(shape)
            self.variance_prior_scale.copy_(variance_scale)
        super().update_empirical_bayes(variance_floor, other=other, kappa=False)

    def hierarchy_metadata(self):
        return dict(version=2, protein_guide='mean_field', groups=groups_from_mask(self.marker_mask),
                    **self._hierarchy_settings,
                    tau_prior='HalfNormal(s0)', conditional_prior='log(delta_kj) ~ Normal(theta_j,tau_j**2)',
                    variance_prior='InverseGamma(shape,scale); both pooled by variational EB from (3,2)',
                    background_prior='Normal', theta='per-protein EB point estimate')

    @classmethod
    def from_state_dict(cls, data, parameters, metadata):
        spec = metadata['gaussian_hierarchy']
        if spec.get('version') != 2 or spec.get('protein_guide') != 'mean_field':
            raise ValueError('Incompatible Gaussian checkpoint. Expected a supported mean-field marker hierarchy.')
        if (spec['groups'] != groups_from_mask(data.marker_mask)
                or not torch.equal(parameters['marker_mask'].to(data.device), data.marker_mask)):
            raise ValueError('Gaussian hierarchy checkpoint marker mask differs from the input')
        model = cls(data, _restoring=True, observation_mode=metadata['observation_mode'],
                    rna_chunk_size=metadata.get('rna_chunk_size'),
                    **{key: spec[key] for key in ('s0', 'init_tau', 'init_log_tau_sd')})
        validate_marker_parameters(model, parameters)
        model.load_state_dict(parameters, strict=True)
        return model
