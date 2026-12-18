"""Shared helpers for selection, validation, serialization and downstream scores.

Reference selection ranks genes by t-test scores for each cell type.
"""
from contextlib import contextmanager
from numbers import Integral

import numpy as np
import torch


def as_numpy(value, *, passthrough=False):
    """Detach tensors to CPU NumPy arrays without copying when possible.

    By default, objects exposing ``detach`` use ``detach().cpu().numpy()``;
    other values use ``np.asarray``. With ``passthrough=True``, only actual
    Torch tensors are converted, and all other objects are returned unchanged.
    CPU tensors and existing arrays can share storage with the returned array;
    moving a tensor from another device to CPU necessarily transfers its data.
    """
    tensor_like = torch.is_tensor(value) if passthrough else hasattr(value, "detach")
    if tensor_like:
        return value.detach().cpu().numpy()
    return value if passthrough else np.asarray(value)


def uncertainty_score(cell_probabilities, reference_proportions):
    """Return per-cell assignment uncertainty H(p) / (H(p) + KL(p || a)).

    Parameters
    ----------
    cell_probabilities : array-like or torch.Tensor, shape (n_cells, n_types)
        Posterior cell-type probabilities, in the fitted type order.
    reference_proportions : array-like or torch.Tensor
        Shape (n_types,) for a shared reference, normally the unweighted mean
        of fitted spot proportions across one slice: ``result.pi.mean(axis=0)``.
        Shape (n_cells, n_types) supplies an explicit reference per cell. Rows
        and type columns must already match ``cell_probabilities``; spot rows
        are not automatically mapped to cells.

    Returns
    -------
    numpy.ndarray, shape (n_cells,)
        Float64 scores in [0, 1], computed as
        ``-sum(p * log(p)) / -sum(p * log(a))`` using natural logarithms.
        Higher scores indicate greater uncertainty relative to the reference;
        this heuristic is not a calibrated probability of misclassification.
        Inputs are detached to CPU and are never modified.

    Notes
    -----
    Inputs must be finite, nonnegative probability distributions summing to
    one (rtol=1e-5, atol=1e-8). Accepted rounding error is renormalized before
    scoring. Counts and logits must be converted to probabilities beforehand.
    Zero-probability terms contribute zero without epsilon smoothing. If
    ``p[k] > 0`` where ``a[k] == 0``, cross-entropy is infinite and the score
    is zero. When p and a are the same point mass (including n_types=1), the
    formula is 0/0; by convention return zero for this certain assignment.
    Otherwise p=a gives one, and a uniform reference gives H(p)/log(n_types).
    """
    p = _score_probabilities(cell_probabilities, "cell_probabilities")
    a = _score_probabilities(reference_proportions, "reference_proportions")
    if p.ndim != 2:
        raise ValueError("cell_probabilities must have shape (n_cells, n_types)")
    if a.shape != (p.shape[1],) and a.shape != p.shape:
        raise ValueError("reference_proportions must have shape (n_types,) or (n_cells, n_types)")

    log_p = np.zeros_like(p)
    np.log(p, out=log_p, where=p > 0)
    entropy = -(p * log_p).sum(axis=1)
    log_a = np.full_like(a, -np.inf)
    np.log(a, out=log_a, where=a > 0)
    terms = np.zeros_like(p)
    np.multiply(p, log_a, out=terms, where=p > 0)
    cross_entropy = -terms.sum(axis=1)
    scores = np.zeros(p.shape[0], dtype=np.float64)
    np.divide(entropy, cross_entropy, out=scores, where=cross_entropy > 0)
    # Only roundoff can take valid probability inputs outside the unit interval.
    return np.clip(scores, 0.0, 1.0)


def _score_probabilities(value, name):
    """Validate a probability array and normalize only accepted roundoff."""
    array = as_numpy(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real probabilities")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim not in (1, 2) or array.shape[-1] == 0:
        raise ValueError(f"{name} must be a vector or matrix with at least one type")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"{name} must contain finite, nonnegative probabilities")
    totals = array.sum(axis=-1, keepdims=True)
    if not np.allclose(totals, 1.0, rtol=1e-5, atol=1e-8):
        raise ValueError(f"{name} must sum to one along the cell-type axis")
    return array / totals


def _python_values(value):
    """Convert NumPy metadata to native containers/scalars; retain model tensors."""
    if isinstance(value, np.ndarray):
        return _python_values(value.tolist())
    if isinstance(value, np.generic):
        return float(value) if isinstance(value, np.floating) else value.item()
    if isinstance(value, dict):
        return {key: _python_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_python_values(item) for item in value)
    return value


@contextmanager
def _rng_scope(device, seed):
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        for index in cuda_devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        yield


# Shared scalar execution-option validation.

def validate_positive_int(value, *, allow_none=False, integer_type=Integral,
                          message="value must be a positive integer"):
    """Validate a positive integer and return the original value unchanged.

    Booleans are rejected. ``integer_type=int`` preserves APIs that accept
    built-in integers rather than all ``numbers.Integral`` implementations.
    Callers retain control over optional None values and their error message.
    """
    if value is None and allow_none:
        return value
    if isinstance(value, bool) or not isinstance(value, integer_type) or value < 1:
        raise ValueError(message)
    return value


def _execution_options(rna_chunk_size, num_particles):
    for name, value in (("rna_chunk_size", rna_chunk_size), ("num_particles", num_particles)):
        validate_positive_int(value, allow_none=name == "rna_chunk_size",
            message=f"{name} must be a positive integer" + (" or None" if name == "rna_chunk_size" else ""))
    return None if rna_chunk_size is None else int(rna_chunk_size), int(num_particles)


def select_reference_genes(ref, *, celltype_ref_col, n_hvg_group):
    """Select a sorted union of top t-test-ranked genes per reference type.

    ``ref`` is the validated, filtered count reference supplied by
    ``prepare_reference``. Ranking uses log1p counts, no positive-score filter,
    and no total gene cap. The supplied reference matrix is not transformed.
    Scanpy is imported only when this preparation helper is called.
    """
    import scanpy as sc

    ranking = ref.copy()
    sc.pp.log1p(ranking)
    sc.tl.rank_genes_groups(ranking, groupby=celltype_ref_col,
                           method="t-test", key_added="ttest", use_raw=False)
    names = ranking.uns["ttest"]["names"]
    genes = sorted({str(gene) for name in names.dtype.names
                    for gene in names[name][:int(n_hvg_group)]})
    if not genes:
        raise ValueError("T-test selection returned no genes")
    return genes
