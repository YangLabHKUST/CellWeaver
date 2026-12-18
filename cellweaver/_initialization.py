"""Initial parameter estimates for the RNA and protein models.

Positive measurements use the Gamma mixture; signed measurements use Normal
components. Fits use protein observations only, without labels or GC regions.
"""
import math

import numpy as np
import torch
from scipy.optimize import brentq, minimize
from scipy.special import digamma, expit, gammaln, logit
from threadpoolctl import threadpool_limits

from .preprocessing import SparseRNACounts, validate_rna_chunk_size
from .utils import as_numpy


# Positive-data Gamma mixture and reusable initialization records.
def _ordered_gamma_objective(v, y, logy, weights):
    """Mean negative log likelihood and exact gradient in constrained coordinates."""
    m0, lr, lk, lw = v
    mu0, mu1, k, w = np.exp(m0), np.exp(m0 + lr), np.exp(lk), expit(lw)
    logf0 = k * (lk - m0) - gammaln(k) + (k - 1) * logy - k * y / mu0
    ratio = -k * lr + k * y * (1 / mu0 - 1 / mu1)
    r = expit(lw + ratio)
    logmix = logf0 + np.logaddexp(-np.logaddexp(0, lw), -np.logaddexp(0, -lw) + ratio)
    scaled = (1 - r) * y / mu0 + r * y / mu1
    gradients = (k * (scaled - 1), k * r * (y / mu1 - 1),
                 k * (lk + 1 - digamma(k) + logy - m0 - r * lr - scaled), r - w)
    return -float(weights @ logmix), -np.array([weights @ g for g in gradients])


def _shape_start(d):
    low, high = np.log(100) - digamma(100), np.log(.05) - digamma(.05)
    return brentq(lambda k: np.log(k) - digamma(k) - d, .05, 100) if low < d < high else (100 if d <= low else .05)


def fit_ordered_two_gamma(values):
    """Fit ordered means and a common Gamma shape to one protein's positives.

    Returns ``b``, ``delta``, ``kappa``, the auxiliary mixture weight, and fit
    diagnostics. Zero observations are excluded. An all-zero protein cannot
    identify a Gamma fit and must be excluded before fitting.

    BLAS uses up to four threads during this fit to reproduce the reduction
    order used for the paper's two-Gamma initialization.
    """
    with threadpool_limits(limits=4, user_api="blas"):
        return _fit_ordered_two_gamma(values)


def _fit_ordered_two_gamma(values):
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Protein values must be a nonempty finite nonnegative vector')
    y = y[y > 0]
    if not len(y):
        raise ValueError('All-zero protein has no positive Gamma observations. Check the measurements or remove this protein from x, marker_mask and protein_names before fitting.')
    logy = np.log(y)
    chunks = np.array_split(np.sort(y), min(4096, len(y)))
    nodes = np.array([v.mean() for v in chunks])
    node_log = np.array([np.log(v).mean() for v in chunks])
    weights = np.array([len(v) for v in chunks], dtype=float) / len(y)
    bounds = [(np.log(y.min()) - 7, np.log(y.max()) + 3), (1e-5, np.log(1e5)),
              (np.log(.05), np.log(100)), (logit(1e-5), logit(1 - 1e-5))]
    candidates = []
    for q in [.25, .5, .75, .9, .97, .995]:
        cut = np.quantile(y, q)
        low, high = y[y <= cut], y[y > cut]
        if not len(high):
            continue
        w, m0, m1 = len(high) / len(y), low.mean(), high.mean()
        k = _shape_start((1 - w) * np.log(m0) + w * np.log(m1) - logy.mean())
        v = np.array([np.log(m0), np.log(m1 / m0), np.log(k), logit(w)])
        fit = minimize(_ordered_gamma_objective, v, args=(nodes, node_log, weights), jac=True,
                       bounds=bounds, method='L-BFGS-B',
                       options=dict(maxiter=500, ftol=1e-12, gtol=1e-7))
        candidates.append((fit.fun, q, fit.x))
    # A constant positive sample has no split. Use the same constrained
    # likelihood at its coincident-means boundary, rather than another model.
    constant = not candidates
    if constant:
        v = np.array([np.log(y.mean()), 1e-5, np.log(100), logit(1e-5)])
        candidates.append((_ordered_gamma_objective(v, nodes, node_log, weights)[0], None, v))
    candidates.sort(key=lambda t: t[0])
    chosen = [candidates[0]]
    for candidate in candidates[1:]:
        if all(np.linalg.norm(candidate[2] - z[2]) > .05 for z in chosen):
            chosen.append(candidate)
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        for candidate in candidates:
            if not any(candidate is z for z in chosen):
                chosen.append(candidate)
            if len(chosen) == 3:
                break
    full, starts = [], []
    ww = np.full(len(y), 1 / len(y))
    for _, q, v in chosen:
        fit = minimize(_ordered_gamma_objective, v, args=(y, logy, ww), jac=True,
                       bounds=bounds, method='L-BFGS-B',
                       options=dict(maxiter=500, ftol=1e-13, gtol=1e-7))
        full.append(fit)
        starts.append(dict(start_split_quantile=q, success=bool(fit.success), iterations=int(fit.nit),
                           mean_nll=float(fit.fun), message=str(fit.message)))
    fit = min(full, key=lambda f: f.fun)
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise FloatingPointError('Ordered two-Gamma fit produced nonfinite parameters')
    m0, lr, lk, lw = fit.x
    b, foreground, kappa, high_fraction = np.exp(m0), np.exp(m0 + lr), np.exp(lk), expit(lw)
    flags = [key + '_at_bound' for key, v, (lo, hi) in
             zip(['b', 'mean_ratio', 'kappa', 'high_weight'], fit.x, bounds)
             if min(abs(v - lo), abs(v - hi)) < 1e-3]
    if foreground / b < 1.1:
        flags.append('weak_mean_separation')
    if not fit.success:
        flags.append('optimizer_not_converged')
    if constant:
        flags.append('constant_positive_values')
    return dict(b=float(b), foreground_mean=float(foreground), delta=float(foreground - b),
                kappa=float(kappa), high_fraction=float(high_fraction), n_positive=len(y),
                mean_log_likelihood=-float(fit.fun), converged=bool(fit.success),
                exact_refinement_runs=len(full), exact_start_nll_range=float(np.ptp([f.fun for f in full])),
                flags=flags, starts=starts)


@torch.no_grad()
def ordered_two_gamma_initialization(data):
    """Report automatic Gamma targets with delta in marker_mask.nonzero() order."""
    rows = []
    for p in range(data.num_proteins):
        try:
            row = fit_ordered_two_gamma(as_numpy(data.x[:, p]))
        except (ValueError, FloatingPointError) as exc:
            name = data.protein_names[p] if data.protein_names is not None else p
            raise type(exc)(f'Protein {name!r}: {exc}') from exc
        rows.append(row)
    b, delta, kappa = [data.x.new_tensor([row[key] for row in rows]) for key in ('b', 'delta', 'kappa')]
    result = dict(b=b, delta=delta.expand_as(data.marker_mask)[data.marker_mask], kappa=kappa,
                diagnostics=dict(
                    method='ordered_two_gamma_shared_shape', proteins=rows,
                    fitting='6 binned starts; up to 3 exact full-data L-BFGS-B refinements; analytic gradients'))
    if data.protein_names is not None:
        result['protein_names'] = list(data.protein_names)
    return result


@torch.no_grad()
def prepare_protein_initialization(data):
    """Convert automatic Gamma targets to a detached log-space checkpoint record."""
    init = ordered_two_gamma_initialization(data)
    targets, scales, priors = {}, {}, {}
    for name in ('b', 'delta', 'kappa'):
        target = init[name]
        if not torch.isfinite(target).all() or (target <= 0).any():
            raise ValueError(f'Automatic {name} initialization must be finite and positive')
        scale = target.new_tensor(math.log(.15)).expand_as(target)
        transformed = target.log() - .5 * (2 * scale).exp()
        if not torch.isfinite(transformed).all():
            raise ValueError(f'Automatic {name} initialization produced nonfinite log means')
        targets[name], scales[name] = transformed.clone(), scale.clone()
        if name != 'delta':
            priors[name + '_prior_loc'] = transformed.mean()
            priors[name + '_prior_var'] = data.x.new_ones(())
    return dict(log_means=targets, log_scales=scales, priors=priors,
                diagnostics=dict(init['diagnostics'], supplied=False))


# Report automatic targets for inspection without training a model.
initialize_ordered_two_gamma = ordered_two_gamma_initialization


# Signed-data Normal mixture with a within-component variance floor.
# Two distinct intensity levels otherwise permit an unbounded likelihood.
_RELATIVE_VARIANCE_FLOOR = 1e-6


def _fit_em(x, weights, start, *, max_steps, tolerance):
    """Weighted maximum likelihood with two ordered means and one common variance."""
    low, high, variance, fraction = start
    previous = -np.inf
    for step in range(max_steps + 1):
        low_resid = x - low
        high_resid = x - high
        log_low = math.log1p(-fraction) - .5 * low_resid**2 / variance
        log_high = math.log(fraction) - .5 * high_resid**2 / variance
        average = (weights * np.logaddexp(log_low, log_high)).sum() - .5 * math.log(2 * math.pi * variance)
        converged = abs(average - previous) <= tolerance * (1 + abs(average))
        if converged or step == max_steps:
            return (low, high, variance, fraction), float(average), step, bool(converged)
        previous = average
        # Compute both tails directly, even when one rounds to one.
        odds = log_high - log_low
        w0, w1 = weights * expit(-odds), weights * expit(odds)
        n0, n1 = w0.sum(), w1.sum()
        if min(n0, n1) <= np.finfo(float).eps:
            return (low, high, variance, fraction), float(average), step, False
        low, high = (w0 * x).sum() / n0, (w1 * x).sum() / n1
        variance = max((w0 * (x - low)**2 + w1 * (x - high)**2).sum(), _RELATIVE_VARIANCE_FLOOR)
        fraction = n1 / (n0 + n1)


def _search_grid(x):
    """Pool sorted observations for screening starts; retain rare separated levels."""
    if x.size <= 2048:
        return x, np.full(x.size, 1 / x.size)
    # Combine equal-count and equal-width bins to retain dense regions and tails.
    rank_edges = np.linspace(0, x.size, 1025, dtype=np.intp)
    level_edges = x.searchsorted(np.linspace(x[0], x[-1], 1025))
    edges = np.unique(np.concatenate((rank_edges, level_edges)))
    counts = np.diff(edges)
    return np.add.reduceat(x, edges[:-1]) / counts, counts / x.size


def fit_ordered_two_normal(values):
    """Fit low/high component means, high fraction and shared within-component variance."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError('Gaussian protein values must be a nonempty finite vector')
    xmin, xmax = float(values.min()), float(values.max())
    if xmin == xmax:
        # No data identify a contrast or within-group spread. Retain the previous
        # constant-protein initialization and mark the fit as unidentifiable.
        return dict(b=xmin, delta=.001, protein_variance=.01, high_fraction=None,
                    n_cells=len(values), method='constant_fallback', variance_floor_used=True,
                    converged=False, iterations=0)

    midpoint = .5 * xmin + .5 * xmax
    radius = max(xmax - midpoint, midpoint - xmin)
    centered = (values - midpoint) / radius
    center = centered.mean()
    spread = centered.std()
    unit = float(spread * radius)
    x = np.sort((centered - center) / spread)
    nodes, weights = _search_grid(x)
    cumulative = np.cumsum(weights)
    cuts = np.searchsorted(cumulative, [.005, .05, .25, .5, .75, .95, .995]) + 1
    cuts = np.unique(np.append(cuts, np.argmax(np.diff(nodes)) + 1))
    starts = []
    for cut in cuts:
        if cut >= len(nodes):
            continue
        w0, w1 = weights[:cut], weights[cut:]
        lo, hi = np.average(nodes[:cut], weights=w0), np.average(nodes[cut:], weights=w1)
        if hi <= lo:
            continue
        v = (w0 * (nodes[:cut] - lo)**2).sum() + (w1 * (nodes[cut:] - hi)**2).sum()
        start = (lo, hi, max(v, _RELATIVE_VARIANCE_FLOOR), float(w1.sum()))
        starts.append(_fit_em(nodes, weights, start, max_steps=150, tolerance=1e-8))
    starts.sort(key=lambda result: result[1], reverse=True)
    exact_weights = np.full(x.size, 1 / x.size)
    # Refine the two most promising distinct solutions against every observation.
    seeds = []
    for params, _, _, _ in starts:
        if not any(np.allclose(params, existing, rtol=1e-4, atol=1e-5) for existing in seeds):
            seeds.append(params)
        if len(seeds) == 2:
            break
    fits = [_fit_em(x, exact_weights, seed, max_steps=300, tolerance=1e-10) for seed in seeds]
    (lo, hi, v, fraction), _, steps, converged = max(fits, key=lambda result: result[1])
    b = float(midpoint + (center + spread * lo) * radius)
    delta = float((hi - lo) * unit)
    variance = float((math.sqrt(v) * unit)**2)
    if not all(map(math.isfinite, (b, delta, variance))) or delta <= 0 or variance <= 0:
        raise ValueError('Gaussian mixture parameters are outside the representable range')
    return dict(b=b, delta=delta, protein_variance=variance, high_fraction=float(fraction),
                n_cells=len(values), method='ordered_two_normal_shared_variance',
                variance_floor_used=bool(v <= _RELATIVE_VARIANCE_FLOOR),
                converged=converged, iterations=steps)


@torch.no_grad()
def ordered_two_normal_initialization(data):
    """Return original-space target means and fit diagnostics in protein column order."""
    rows = []
    for j in range(data.num_proteins):
        try:
            rows.append(fit_ordered_two_normal(as_numpy(data.x[:, j])))
        except (ValueError, FloatingPointError, OverflowError) as exc:
            name = data.protein_names[j] if data.protein_names is not None else j
            raise ValueError(f'Protein {name!r}: {exc}') from exc
    b, delta, variance = [data.x.new_tensor([row[key] for row in rows])
                          for key in ('b', 'delta', 'protein_variance')]
    if not (torch.isfinite(b).all() and torch.isfinite(delta).all() and torch.isfinite(variance).all()
            and (delta > 0).all() and (variance > 0).all()):
        raise ValueError('Gaussian mixture targets exceed protein data dtype range')
    return b, delta, variance, dict(method='ordered_two_normal_shared_variance', proteins=rows)


# RNA proportions and exposure adjustment from fixed reference signatures.

@torch.no_grad()
def _rna_initialization(data, iterations=200, *, rna_chunk_size=None):
    """Batched projected-gradient NNLS, independent of cell-type ground truth."""
    rna_chunk_size = validate_rna_chunk_size(rna_chunk_size)
    # Rescaling both sides improves float32 conditioning but leaves NNLS intact.
    signature = data.xi / data.xi.abs().max()
    bounded = isinstance(data.y, SparseRNACounts) or rna_chunk_size is not None
    if not bounded:
        # Preserve the original dense initialization and its reduction order.
        target = (data.y / data.exposure[:, None]) / data.xi.abs().max()
        gram = signature @ signature.T
        linear = target @ signature.T
    else:
        gram = signature @ signature.T
        if isinstance(data.y, SparseRNACounts):
            linear = (data.y.matmul(signature.T) / data.exposure[:, None]) / data.xi.abs().max()
        else:
            linear = data.y.new_zeros((data.num_spots, data.num_types))
            for start in range(0, data.num_spots, rna_chunk_size):
                stop = min(start + rna_chunk_size, data.num_spots)
                target = (data.y[start:stop] / data.exposure[start:stop, None]) / data.xi.abs().max()
                linear[start:stop] = target @ signature.T
    step = torch.linalg.eigvalsh(gram)[-1].reciprocal()
    coefficients = linear.clamp_min(0) / gram.diag().clamp_min(1e-12)
    momentum = coefficients.clone()
    t = 1.0
    for _ in range(iterations):
        updated = (momentum - step * (momentum @ gram - linear)).clamp_min(0)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        momentum = updated + ((t - 1) / t_new) * (updated - coefficients)
        coefficients, t = updated, t_new
    proportions = coefficients + 0.01 * coefficients.mean(1, keepdim=True) + 1e-8
    proportions /= proportions.sum(1, keepdim=True)
    expected_total = data.exposure * ((proportions @ data.xi.sum(1)) if bounded
                                      else (proportions @ data.xi).sum(1))
    alpha = ((data.y.sum(1) + 0.5) / (expected_total + 0.5)).log()
    return proportions, alpha
