"""Prepare reference signatures, named inputs and spatial data for CellWeaver.

Sections follow data preparation: RNA containers and fit-local cache, validated
CellWeaverData and composition priors, then reference and AnnData preparation.
Optional AnnData/Scanpy imports remain local to the preparation functions.
"""
from dataclasses import dataclass, field
from copy import copy, deepcopy
import hashlib
import json
from typing import Sequence
import warnings

import numpy as np
from scipy import sparse
import torch

from ._spatial import SpatialMapping, _units, build_spatial_mapping
from .utils import as_numpy, select_reference_genes, validate_positive_int


# RNA storage and fixed-data views. No probability model is defined here.
def validate_rna_chunk_size(value):
    validate_positive_int(value, allow_none=True,
        message="rna_chunk_size must be a positive integer number of spot rows, or None")
    return None if value is None else int(value)


def is_sparse_rna(value):
    return (isinstance(value, SparseRNACounts) or sparse.issparse(value)
            or (torch.is_tensor(value) and value.layout != torch.strided))


def _validate_values(values):
    if (values.is_complex() or not torch.isfinite(values).all() or (values < 0).any()
            or (values.is_floating_point() and not torch.equal(values, values.round()))):
        raise ValueError("y must contain finite, nonnegative integer RNA counts")


class SparseRNACounts:
    """Detached, canonical COO counts with a small Tensor-compatible interface.

    Accept SciPy sparse matrices/arrays and torch sparse COO/CSR tensors.
    ``numel()`` counts all observations, including implicit zeros, so existing
    loss normalization is unchanged. ``sum(1)`` computes dense library sizes
    without densifying counts. Use ``to_dense()`` only for an explicit export.
    """

    ndim = 2
    is_sparse = True
    requires_grad = False
    layout = torch.sparse_coo

    def __init__(self, counts, *, device=None, dtype=torch.float32):
        if isinstance(counts, SparseRNACounts):
            self._set_tensor(counts._tensor.to(device=device, dtype=dtype))
            return
        if sparse.issparse(counts):
            if len(counts.shape) != 2 or min(counts.shape) == 0:
                raise ValueError("y must be a nonempty matrix")
            coo = counts.tocoo(copy=True)
            try:
                valid = (not np.iscomplexobj(coo.data) and np.isfinite(coo.data).all()
                         and (coo.data >= 0).all() and np.equal(coo.data, np.rint(coo.data)).all())
            except TypeError as error:
                raise ValueError("y must contain numeric RNA counts") from error
            if not valid:
                raise ValueError("y must contain finite, nonnegative integer RNA counts")
            indices = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long)
            # NumPy unsigned count dtypes are not supported by every torch
            # version. Conversion is over stored entries, never the full Y.
            values = torch.as_tensor(np.asarray(coo.data, dtype=np.float64))
            shape = tuple(coo.shape)
        elif torch.is_tensor(counts):
            if counts.ndim != 2 or min(counts.shape) == 0:
                raise ValueError("y must be a nonempty matrix")
            shape = tuple(counts.shape)
            if counts.layout == torch.sparse_coo:
                if counts.sparse_dim() != 2 or counts.dense_dim() != 0:
                    raise ValueError("y must have two sparse dimensions and scalar counts")
                indices, values = counts._indices(), counts._values()
            elif counts.layout == torch.sparse_csr:
                pointer, columns, values = counts.crow_indices(), counts.col_indices(), counts.values()
                if (pointer.shape != (shape[0] + 1,) or columns.ndim != 1 or values.ndim != 1
                        or columns.numel() != values.numel() or pointer[0] != 0
                        or pointer[-1] != values.numel() or (pointer[1:] < pointer[:-1]).any()):
                    raise ValueError("Invalid RNA CSR structure")
                rows = torch.repeat_interleave(torch.arange(shape[0], device=pointer.device),
                                               pointer[1:] - pointer[:-1])
                indices = torch.stack((rows, columns))
            else:
                raise ValueError("Sparse RNA tensors must use COO or CSR layout")
            _validate_values(values)
        else:
            raise TypeError("SparseRNACounts requires SciPy sparse or torch COO/CSR counts")
        if (indices.shape != (2, values.numel()) or (indices < 0).any()
                or (indices[0] >= shape[0]).any() or (indices[1] >= shape[1]).any()):
            raise ValueError("Sparse RNA indices are outside the matrix axes")
        target = values.device if device is None else device
        # Clone both buffers, including already coalesced or one-entry inputs.
        indices = indices.detach().to(device=target, dtype=torch.long).clone()
        values = values.detach().to(device=target, dtype=dtype).clone()
        tensor = torch.sparse_coo_tensor(indices, values, shape, device=target, dtype=dtype).coalesce()
        self._set_tensor(tensor)

    def _set_tensor(self, tensor):
        self._tensor = tensor.detach().coalesce()
        _validate_values(self._tensor.values())
        sizes = torch.bincount(self._tensor.indices()[0], minlength=self.shape[0]).cpu()
        self._row_pointer = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)))

    @property
    def shape(self):
        return self._tensor.shape

    @property
    def device(self):
        return self._tensor.device

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def nnz(self):
        return self._tensor._nnz()

    def __len__(self):
        return self.shape[0]

    def numel(self):
        return self.shape[0] * self.shape[1]

    def sum(self, dim=None, keepdim=False):
        if dim is None:
            result = self._tensor.values().sum()
            return result.reshape(1, 1) if keepdim else result
        if dim not in (0, 1, -1, -2):
            raise ValueError("RNA sum dimension must be 0 or 1")
        dim %= 2
        indices = self._tensor.indices()[1 - dim]
        result = self.new_zeros(self.shape[1 - dim])
        result.scatter_add_(0, indices, self._tensor.values())
        return result.unsqueeze(dim) if keepdim else result

    def new_tensor(self, value, **kwargs):
        return self._tensor.values().new_tensor(value, **kwargs)

    def new_zeros(self, *size, **kwargs):
        return self._tensor.values().new_zeros(*size, **kwargs)

    def to(self, device=None, dtype=None):
        if isinstance(device, torch.dtype):
            device, dtype = None, device
        result = object.__new__(type(self))
        result._set_tensor(self._tensor.to(device=device, dtype=self.dtype if dtype is None else dtype))
        return result

    def detach(self):
        return self

    def cpu(self):
        return self.to(device="cpu")

    def double(self):
        return self.to(dtype=torch.float64)

    def to_dense(self):
        """Explicitly materialize counts; model and preparation never call this."""
        return self._tensor.to_dense()

    def matmul(self, right):
        return torch.sparse.mm(self._tensor, right)

    def row_entries(self, start, stop):
        lo, hi = int(self._row_pointer[start]), int(self._row_pointer[stop])
        indices = self._tensor.indices()
        return indices[0, lo:hi] - start, indices[1, lo:hi], self._tensor.values()[lo:hi]


def _build_dense_rna_constants(counts, xi, exposure):
    counts64 = counts.double()
    return counts64, torch.lgamma(counts64 + 1), xi.double(), exposure.double().log()


class _DenseRNAFitData:
    """Fit-local view of CellWeaverData. Only fixed RNA transformations are cached."""

    def __init__(self, data):
        self._data = data
        self._sources = self._versions = self._constants = None

    def __getattr__(self, name):
        return getattr(self._data, name)

    def dense_constants(self):
        sources = (self._data.y, self._data.xi, self._data.exposure)
        # Differentiable inputs need a fresh graph. Inference tensors cannot
        # report in-place changes because they do not have a version counter.
        if any(t.requires_grad or t.is_inference() for t in sources):
            self._sources = self._versions = self._constants = None
            return None
        versions = tuple(t._version for t in sources)
        if (versions != self._versions
                or any(a is not b for a, b in zip(sources, self._sources))):
            self._constants = _build_dense_rna_constants(*sources)
            self._sources, self._versions = sources, versions
        return self._constants


def _fit_rna_data(data, chunk_size, observation_mode="rna_protein"):
    if (chunk_size is not None or observation_mode == "protein_only" or isinstance(data.y, SparseRNACounts)
            or isinstance(data, _DenseRNAFitData)):
        return data
    return _DenseRNAFitData(data)


# Validated input axes and fixed composition priors.

def _pi_prior_metadata(concentration):
    """Compact, device-independent provenance; full values live in model state."""
    if concentration is None:
        return None
    value = concentration.detach().to(device='cpu', dtype=torch.float64).contiguous()
    totals = value.sum(1)
    return {"family": "Dirichlet", "shape": list(value.shape),
            "sha256_float64": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
            "component_min": float(value.min()), "component_max": float(value.max()),
            "total_min": float(totals.min()), "total_max": float(totals.max())}


@dataclass
class CellWeaverData:
    """RNA counts, protein intensities, reference signatures and marker links.

    ``y`` is spots × genes, ``x`` cells × proteins, ``xi`` types × genes,
    and ``marker_mask`` types × proteins. ``exposure`` must use the same gene
    denominator as the reference signatures. ``prepare_data`` uses the selected
    gene library size, matching STitch3D's selected-gene reference normalization.
    Signatures are used as supplied: normalization is a preprocessing choice.
    Protein values must be finite but may be signed. The chosen protein model
    validates its support at fit/prediction time; data do not select a model.
    Sparse RNA stays in ``SparseRNACounts``; dense RNA remains a torch Tensor.
    Sparse counts expose shape/device/dtype, numel(), sum(), and explicit
    to_dense() without allocating a dense matrix during validation or fitting.
    For annotation, ``cell_spot`` gives observed spot indices; -1 marks cells
    outside RNA spots. Keep these cells and supply coordinates plus a spatial
    bandwidth to ``fit`` so their mixtures can be interpolated from spots.
    ``pi_prior_concentration`` optionally sets the exact [spots, types]
    Dirichlet prior alpha. When omitted, fit() resolves the prior at fit time.
    This does not constrain variational concentrations. Slice the matrix along
    with the spot and type axes.
    """

    y: torch.Tensor | SparseRNACounts
    x: torch.Tensor
    xi: torch.Tensor
    marker_mask: torch.Tensor
    exposure: torch.Tensor | None = None
    cell_spot: torch.Tensor | None = None
    spot_xy: torch.Tensor | None = None
    cell_xy: torch.Tensor | None = None
    type_names: Sequence[str] | None = None
    device: str | torch.device | None = None
    dtype: torch.dtype = torch.float32
    gene_names: Sequence[str] | None = None
    protein_names: Sequence[str] | None = None
    spot_names: Sequence[str] | None = None
    coordinate_units: str | None = None
    provenance: dict = field(default_factory=dict)
    cell_names: Sequence[str] | None = None
    spatial_mapping: object | None = None
    # Exact Dirichlet alpha per [spot, type], not a total concentration.
    # None preserves the original symmetric Dirichlet(1,...,1) prior.
    pi_prior_concentration: torch.Tensor | None = None
    # Keep original coordinate precision for radius tests and exact cache checks.
    _source_xy: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        target = self.device if self.device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        for name in ("y", "x", "xi"):
            value = getattr(self, name)
            if name == "y" and is_sparse_rna(value):
                self.y = SparseRNACounts(value, device=target, dtype=self.dtype)
                continue
            if hasattr(value, "toarray"):
                value = value.toarray()
            value = torch.as_tensor(value, device=target, dtype=self.dtype).detach()
            if value.ndim != 2 or min(value.shape) == 0:
                raise ValueError(f"{name} must be a nonempty matrix")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
            if name != "x" and (value < 0).any():
                raise ValueError(f"{name} must be nonnegative")
            setattr(self, name, value)
        self.device = self.y.device
        if self.pi_prior_concentration is not None:
            concentration = torch.as_tensor(self.pi_prior_concentration, device=self.device,
                                            dtype=self.dtype).detach().clone()
            if (concentration.shape != (self.num_spots, self.num_types)
                    or not torch.isfinite(concentration).all() or (concentration <= 0).any()):
                raise ValueError("pi_prior_concentration must be a finite positive [spots, types] matrix")
            self.pi_prior_concentration = concentration
        mask = torch.as_tensor(self.marker_mask, device=self.device)
        if mask.shape != (self.num_types, self.num_proteins):
            raise ValueError("marker_mask must have shape [types, proteins]")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("marker_mask must contain only boolean or 0/1 entries")
        self.marker_mask = mask.bool()
        if self.y.shape[1] != self.xi.shape[1]:
            raise ValueError("y and xi must contain the same genes in the same order")
        if not isinstance(self.y, SparseRNACounts) and not torch.equal(self.y, self.y.round()):
            raise ValueError("y must contain RNA counts, not normalized expression")
        if (self.xi.sum(0) == 0).any() or (self.xi.sum(1) == 0).any():
            raise ValueError("xi must have positive mass for every gene and type")
        self.exposure = self.y.sum(1) if self.exposure is None else torch.as_tensor(
            self.exposure, device=self.device, dtype=self.dtype
        ).detach()
        if self.exposure.shape != (self.num_spots,) or not torch.isfinite(self.exposure).all() or (self.exposure <= 0).any():
            raise ValueError("exposure must contain one finite positive library size per spot")
        for name, size in (("spot_xy", self.num_spots), ("cell_xy", self.num_cells)):
            value = getattr(self, name)
            if value is not None:
                value = torch.as_tensor(value, device=self.device, dtype=self.dtype).detach()
                if value.shape != (size, 2) or not torch.isfinite(value).all():
                    raise ValueError(f"{name} must have shape [{size}, 2] and finite coordinates")
                setattr(self, name, value)
        if self.type_names is None:
            self.type_names = tuple(str(i) for i in range(self.num_types))
        for name, size in (("type_names", self.num_types), ("gene_names", self.num_genes),
                           ("protein_names", self.num_proteins), ("spot_names", self.num_spots),
                           ("cell_names", self.num_cells)):
            values = getattr(self, name)
            if values is not None:
                values = tuple(str(value) for value in values)
                if len(values) != size or len(set(values)) != size:
                    raise ValueError(f"{name} must contain one unique name per axis entry")
                setattr(self, name, values)
        self._validate_mapping()
        # Caller-supplied preprocessing records remain portable in checkpoints.
        self.provenance = json.loads(json.dumps(self.provenance, allow_nan=False))

    def _validate_mapping(self):
        if self.cell_spot is not None:
            mapping = torch.as_tensor(self.cell_spot, device=self.device)
            if mapping.shape != (self.num_cells,) or not torch.isfinite(mapping).all() or (mapping != mapping.round()).any():
                raise ValueError("cell_spot must contain one integer index per cell")
            if ((mapping < -1) | (mapping >= self.num_spots)).any():
                raise ValueError("cell_spot values must be spot indices or -1 for outside cells")
            self.cell_spot = mapping.long()
        if self.spatial_mapping is not None:
            mapping = self.spatial_mapping
            if not isinstance(mapping, SpatialMapping):
                raise TypeError("spatial_mapping must be a SpatialMapping")
            if mapping.distances.shape != (self.num_spots, self.num_cells):
                raise ValueError("spatial_mapping shape does not match the input axes")
            for name in ("spot_names", "cell_names"):
                supplied = getattr(self, name)
                if supplied is not None and tuple(supplied) != tuple(getattr(mapping, name)):
                    raise ValueError(f"spatial_mapping {name} do not match input order")
                setattr(self, name, tuple(getattr(mapping, name)))
            for name in ("cell_spot", "spot_xy", "cell_xy"):
                dtype = torch.long if name == "cell_spot" else self.dtype
                expected = torch.as_tensor(getattr(mapping, name), device=self.device, dtype=dtype)
                supplied = getattr(self, name)
                if supplied is not None and not torch.equal(supplied, expected):
                    raise ValueError(f"spatial_mapping {name} do not match input values")
                setattr(self, name, expected)
            if self.coordinate_units is not None and self.coordinate_units != mapping.coordinate_units:
                raise ValueError("spatial_mapping coordinate_units do not match inputs")
            self.coordinate_units = mapping.coordinate_units
            self._source_xy = {"spot_xy": mapping.spot_xy, "cell_xy": mapping.cell_xy}

    def _mapping_xy(self, name):
        current = getattr(self, name)
        if current is None:
            raise ValueError(f"construct_mapping requires {name} coordinates")
        # A caller may have replaced the model coordinates after preparation.
        original = self._source_xy.get(name)
        if original is not None and torch.equal(current, torch.as_tensor(
                original, dtype=current.dtype, device=current.device)):
            return original
        return as_numpy(current)

    def metadata(self):
        return {"axes": {name: list(getattr(self, name)) if getattr(self, name) is not None else None
                for name in ("type_names", "gene_names", "protein_names", "spot_names")},
            "cell_names": list(self.cell_names) if self.cell_names is not None else None,
            "coordinate_units": self.coordinate_units, "provenance": deepcopy(self.provenance),
            "pi_prior_concentration": _pi_prior_metadata(self.pi_prior_concentration),
            "spatial_mapping": None if self.spatial_mapping is None else self.spatial_mapping.metadata()}

    @property
    def num_spots(self):
        return self.y.shape[0]

    @property
    def num_genes(self):
        return self.y.shape[1]

    @property
    def num_cells(self):
        return self.x.shape[0]

    @property
    def num_proteins(self):
        return self.x.shape[1]

    @property
    def num_types(self):
        return self.xi.shape[0]

    def to(self, device):
        """Return a validated copy on another device without modifying inputs."""
        result = CellWeaverData(
            self.y, self.x, self.xi, self.marker_mask, self.exposure,
            self.cell_spot, self.spot_xy, self.cell_xy, self.type_names,
            device=device, dtype=self.dtype,
            gene_names=self.gene_names, protein_names=self.protein_names,
            spot_names=self.spot_names, coordinate_units=self.coordinate_units,
            provenance=self.provenance, cell_names=self.cell_names,
            spatial_mapping=self.spatial_mapping,
            pi_prior_concentration=self.pi_prior_concentration,
        )
        result._source_xy = self._source_xy
        return result


# Fixed spot-composition priors from physical capture-area counts.

def build_spot_pi_prior(cell_counts, num_types, *, mode="cell-count", c_min=0.1):
    """Return an [spots, types] concentration matrix and its provenance.

    Counts are measured capture-area counts, not Gaussian interpolation masses.
    Spots with zero cells use a uniform Dirichlet(1,...,1) prior.
    The guide concentration is never constrained.
    """
    if isinstance(num_types, (bool, np.bool_)) or not isinstance(num_types, (int, np.integer)) or num_types < 1:
        raise ValueError("num_types must be a positive integer")
    counts = np.asarray(cell_counts)
    if counts.ndim != 1 or not counts.size:
        raise ValueError("cell_counts must be a nonempty vector")
    if not np.issubdtype(counts.dtype, np.number) or not np.isfinite(counts).all():
        raise ValueError("cell_counts must contain finite nonnegative integers")
    if (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("cell_counts must contain finite nonnegative integers")
    if mode not in ("uniform", "cell-count"):
        raise ValueError("mode must be 'uniform' or 'cell-count'")
    if not np.isfinite(c_min) or not 0 < c_min <= num_types:
        raise ValueError("c_min must be finite, positive, and at most num_types")
    total = np.full(counts.size, float(num_types))
    if mode == "cell-count":
        supported = counts > 0
        total[supported] = np.clip(counts[supported] - 1.0, c_min, num_types)
    concentration = np.repeat((total / num_types)[:, None], num_types, axis=1)
    metadata = {
        "mode": mode, "num_types": int(num_types), "c_min": float(c_min),
        "mean_composition": "uniform over cell types",
        "formula": "N>0: c=min(K,max(c_min,N-1)); N=0: c=K; alpha_sk=c_s/K",
        "zero_count_policy": "retain Dirichlet(1,...,1); RNA-positive but segmentation-empty is not evidence of one type",
        "guide": "Dirichlet(exp(log_nu)); every variational concentration remains freely learned",
        "spots": int(counts.size), "counted_cells": int(counts.sum()),
        "zero_count_spots": int((counts == 0).sum()),
        "prior_changed_spots": int((total < num_types).sum()),
        "total_concentration_min": float(total.min()),
        "total_concentration_max": float(total.max()),
    }
    return concentration, metadata


def resolve_pi_prior(data, mode="cell-count", counts=None, c_min=0.1, *,
                     infer_from_mapping=True):
    """Resolve a prior without replacing explicitly supplied concentrations.

    ``counts`` must be physical within-spot counts in data spot order.
    For fixed annotation, count hard assignments when counts are omitted.
    Alignment has no established correspondence, so it needs independent
    counts to use a count-based prior. Never count interpolated assignments.
    """
    if mode not in ('uniform', 'cell-count'):
        raise ValueError("pi_prior must be 'uniform' or 'cell-count'")
    if data.pi_prior_concentration is not None:
        resolved = copy(data)
        resolved.provenance = {**data.provenance, "pi_prior_source": "supplied"}
        return resolved
    if mode == 'uniform':
        return data
    source = "spot_cell_counts"
    if counts is None:
        if not infer_from_mapping:
            resolved = copy(data)
            resolved.provenance = {**data.provenance, "pi_prior_source": "uniform_alignment"}
            return resolved
        if data.cell_spot is None:
            raise ValueError("annotation requires a supplied cell_spot mapping")
        mapping = data.cell_spot.detach().cpu().numpy()
        counts = np.bincount(mapping[mapping >= 0], minlength=data.num_spots)
        source = "cell_spot"
    if torch.is_tensor(counts):
        counts = counts.detach().cpu().numpy()
    concentration, metadata = build_spot_pi_prior(counts, data.num_types, mode=mode, c_min=c_min)
    if concentration.shape[0] != data.num_spots:
        raise ValueError('spot_cell_counts must have one entry per data spot in matching order')
    resolved = copy(data)
    resolved.pi_prior_concentration = torch.as_tensor(concentration, device=data.device, dtype=data.dtype)
    resolved.provenance = {**data.provenance, "pi_prior": metadata, "pi_prior_source": source}
    return resolved


def cell_count_pi_prior(cell_counts, num_types, *, c_min=0.1):
    """Return a fixed symmetric concentration matrix from physical spot counts."""
    return build_spot_pi_prior(cell_counts, num_types, mode="cell-count", c_min=c_min)[0]


# Reference signatures and AnnData preparation.

@dataclass
class ReferenceData:
    """Type-by-gene signatures with explicit, ordered axes and preparation records."""

    xi: np.ndarray
    type_names: list[str]
    gene_names: list[str]
    provenance: dict = field(default_factory=dict)
    counts_per_type: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.xi = np.asarray(self.xi, dtype=np.float64)
        self.type_names = list(self.type_names)
        self.gene_names = list(self.gene_names)
        if self.xi.shape != (len(self.type_names), len(self.gene_names)) or 0 in self.xi.shape:
            raise ValueError("xi must be a nonempty type-by-gene matrix matching its named axes")
        for name, values in (("type_names", self.type_names), ("gene_names", self.gene_names)):
            if any(not isinstance(value, str) or not value for value in values) or len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique, nonempty strings")
        if (not np.isfinite(self.xi).all() or (self.xi < 0).any()
                or (self.xi.sum(0) <= 0).any() or (self.xi.sum(1) <= 0).any()):
            raise ValueError("xi must be finite, nonnegative, and have positive mass for every type and gene")
        self.provenance = json.loads(json.dumps(self.provenance, allow_nan=False))
        self.counts_per_type = {str(key): int(value) for key, value in self.counts_per_type.items()}

    def save(self, path):
        """Write a portable NPZ cache; no preparation step writes files automatically."""
        with open(path, "wb") as handle:
            np.savez_compressed(handle, xi=self.xi,
                type_names=np.asarray(self.type_names, dtype=str),
                gene_names=np.asarray(self.gene_names, dtype=str),
                provenance_json=np.asarray(json.dumps(self.provenance, allow_nan=False)),
                counts_per_type_json=np.asarray(json.dumps(self.counts_per_type)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as payload:
            return cls(xi=payload["xi"].copy(),
                type_names=payload["type_names"].tolist(),
                gene_names=payload["gene_names"].tolist(),
                provenance=json.loads(payload["provenance_json"].item()),
                counts_per_type=json.loads(payload["counts_per_type_json"].item()))


def prepare_reference(adata_sc, *, celltype_ref_col="celltype", sample_col=None,
                      celltype_ref=None, n_hvg_group=500, counts_layer=None,
                      gene_universe=None):
    """Build STitch3D-style signatures without modifying the supplied AnnData.

    Select the union of each type's top t-test-ranked genes on log1p(counts),
    without a positive-score requirement. Then normalize each reference cell
    over the SELECTED genes to sum to one, and average within type. With
    ``sample_col``, average eligible type-by-sample means equally; each such
    group needs at least three cells after selected-gene zero-cell filtering.

    ``counts_layer=None`` explicitly selects ``.X``; otherwise the named layer
    must exist. ``gene_universe`` limits candidates by intersection, retaining
    its order before ranking. It should be the common measured gene axis of
    the intended spatial samples. This function does not select that scope or
    compute spatial RNA exposure. Final type and gene axes are sorted.
    """
    # These dependencies are needed only for preparation, not model imports.
    import anndata as ad
    import scanpy as sc
    from scipy import sparse

    if isinstance(n_hvg_group, (bool, np.bool_)) or not isinstance(n_hvg_group, (int, np.integer)) or n_hvg_group < 1:
        raise ValueError("n_hvg_group must be a positive integer")
    if celltype_ref_col not in adata_sc.obs:
        raise KeyError(f"Missing reference label column: {celltype_ref_col}")
    labels = adata_sc.obs[celltype_ref_col]
    if labels.isna().any():
        raise ValueError("Reference cell-type labels must not be missing")
    labels = labels.astype(str)
    if (labels == "").any():
        raise ValueError("Reference cell-type labels must not be empty")
    if sample_col is not None:
        if sample_col not in adata_sc.obs:
            raise KeyError(f"Missing reference sample column: {sample_col}")
        if adata_sc.obs[sample_col].isna().any():
            raise ValueError("Reference sample labels must not be missing")
    if adata_sc.var_names.isna().any() or not adata_sc.var_names.is_unique:
        raise ValueError("Reference gene names must be present and unique; resolve duplicates explicitly")
    if any(not isinstance(name, str) or not name for name in adata_sc.var_names):
        raise ValueError("Reference gene names must be nonempty strings")
    if celltype_ref is not None:
        if (not isinstance(celltype_ref, list) or not celltype_ref
                or any(not isinstance(name, str) or not name for name in celltype_ref)
                or len(set(celltype_ref)) != len(celltype_ref)):
            raise ValueError("celltype_ref must be a nonempty list of unique cell-type strings")
        missing = set(celltype_ref) - set(labels)
        if missing:
            raise ValueError(f"Requested reference types are absent: {sorted(missing)}")
        types = sorted(celltype_ref)
    else:
        counts = labels.value_counts()
        types = sorted(counts.index[counts > 1].tolist())
    if len(types) < 2:
        raise ValueError("T-test gene selection requires at least two retained reference types")
    if counts_layer is not None and counts_layer not in adata_sc.layers:
        raise KeyError(f"Missing reference count layer: {counts_layer}")
    matrix = adata_sc.X if counts_layer is None else adata_sc.layers[counts_layer]
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    try:
        valid_counts = (np.isfinite(values).all() and (values >= 0).all()
                        and np.equal(values, np.rint(values)).all())
    except TypeError as error:
        raise ValueError("Reference expression must contain numeric RNA counts") from error
    if not valid_counts:
        raise ValueError("Reference expression must contain finite, nonnegative integer RNA counts")
    matrix = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    ref = ad.AnnData(X=matrix, obs=adata_sc.obs.copy(), var=adata_sc.var.copy())
    ref.obs[celltype_ref_col] = labels.to_numpy()
    if sample_col is not None:
        ref.obs[sample_col] = adata_sc.obs[sample_col].astype(str).to_numpy()
    ref = ref[labels.isin(types).to_numpy(),
              ~ref.var_names.str.startswith(("MT-", "mt-"))].copy()
    if ref.n_vars == 0:
        raise ValueError("No reference genes remain after mitochondrial-gene exclusion")
    sc.pp.filter_cells(ref, min_genes=1)
    sc.pp.filter_genes(ref, min_cells=1)
    if gene_universe is not None:
        if isinstance(gene_universe, (str, bytes)):
            raise ValueError("gene_universe must be a sequence of gene names, not a string")
        universe = list(gene_universe)
        if (not universe or any(not isinstance(name, str) or not name for name in universe)
                or len(set(universe)) != len(universe)):
            raise ValueError("gene_universe must contain unique, nonempty gene names")
        available = set(ref.var_names)
        candidates = [name for name in universe if name in available]
        ref = ref[:, candidates].copy()
    if ref.n_vars == 0:
        raise ValueError("No reference genes remain in the requested gene universe")
    retained_counts = ref.obs[celltype_ref_col].value_counts()
    small = {name: int(retained_counts.get(name, 0)) for name in types if retained_counts.get(name, 0) < 2}
    if small:
        raise ValueError(f"T-test selection requires at least two retained cells per type: {small}")
    candidate_names = ref.var_names.tolist()
    ref.obs[celltype_ref_col] = ref.obs[celltype_ref_col].astype("category")
    genes = select_reference_genes(ref, celltype_ref_col=celltype_ref_col, n_hvg_group=n_hvg_group)
    selected = ref[:, genes].copy()
    sc.pp.filter_cells(selected, min_genes=1)
    selected_counts = selected.obs[celltype_ref_col].value_counts()
    missing = [name for name in types if selected_counts.get(name, 0) == 0]
    if missing:
        raise ValueError(f"Types have no nonzero cells on selected genes: {missing}")
    sc.pp.normalize_total(selected, target_sum=1)
    selected_labels = selected.obs[celltype_ref_col].astype(str).to_numpy()
    profiles, batch_counts = [], {}
    for name in types:
        type_rows = selected_labels == name
        if sample_col is None:
            profile = np.asarray(selected.X[type_rows].mean(0)).ravel()
        else:
            samples = selected.obs[sample_col].astype(str).to_numpy()
            sizes = {sample: int(np.sum(type_rows & (samples == sample)))
                     for sample in sorted(set(samples))}
            eligible = [sample for sample, count in sizes.items() if count >= 3]
            if not eligible:
                raise ValueError(f"Type {name!r} has no sample with at least three cells on selected genes; counts={sizes}")
            profile = np.mean([np.asarray(selected.X[type_rows & (samples == sample)].mean(0)).ravel()
                               for sample in eligible], axis=0)
            batch_counts[name] = sizes
        profiles.append(profile)
    provenance = {
        "method": "STitch3D-style t-test selection and selected-gene reference normalization",
        "celltype_ref_col": celltype_ref_col, "sample_col": sample_col,
        "celltype_ref": None if celltype_ref is None else list(celltype_ref),
        "n_hvg_group": int(n_hvg_group), "counts_layer": counts_layer,
        "gene_universe_supplied": gene_universe is not None,
        "candidate_gene_names": candidate_names,
        "selection": "log1p raw counts; top ranked genes per type; sorted union; no positive-score filter or total cap",
        "normalization": "selected-gene per-cell fractions; type means; eligible sample means equally weighted when sample_col is set",
        "filters": {"mitochondrial_prefixes": ["MT-", "mt-"], "min_genes_per_cell": 1, "min_cells_per_gene": 1},
        "input_reference_cells": int(adata_sc.n_obs), "input_reference_genes": int(adata_sc.n_vars),
        "cells_before_selected_gene_filter": int(ref.n_obs),
        "cells_after_selected_gene_filter": int(selected.n_obs),
        "sample_cell_counts_by_type": batch_counts,
        "scanpy_version": sc.__version__, "anndata_version": ad.__version__,
    }
    return ReferenceData(xi=np.vstack(profiles), type_names=types, gene_names=genes,
        provenance=provenance,
        counts_per_type={name: int(selected_counts[name]) for name in types})


def prepare_data(
    adata_rna,
    adata_protein,
    reference,
    markers,
    *,
    rna_layer=None,
    protein_layer=None,
    protein_metadata=None,
    rna_spatial_key="spatial",
    protein_spatial_key="spatial",
    coordinate_units="um",
    device=None,
    dtype=None,
    pi_prior_concentration=None,
    **legacy_mapping,
) -> CellWeaverData:
    """Prepare the same RNA and protein inputs for alignment and annotation.

    Both coordinate arrays must use the same physical unit. Their frames may
    differ. Pass the result directly to ``fit(data, mode="alignment")``. For
    registered assays, use ``data = construct_mapping(data, ...)`` before
    annotation. By default both ``cell_spot`` and ``spatial_mapping`` are None.
    Passing mapping options here is deprecated.

    ``markers`` maps reference cell-type names to protein names. Protein values
    are used as supplied (no implicit scaling, log transform, or thresholding).
    Optional ``protein_metadata`` records measurement/transform details in
    provenance; it does not choose a likelihood. The model is selected at fit.
    ``rna_layer`` / ``protein_layer=None`` read ``.X``. RNA must be raw counts.
    All selected reference genes must exist in the RNA data; missing measured
    features are not zero-filled. RNA exposure is the selected-gene count sum.
    Sparse RNA counts remain sparse through selection, exposure calculation,
    and CellWeaverData construction; fitting never requires their dense export.

    Input AnnData objects are never modified.
    ``pi_prior_concentration`` optionally supplies a positive [spots, types]
    Dirichlet alpha matrix, ordered by RNA rows and reference.type_names.
    It changes the prior only; the variational Dirichlet remains unrestricted.
    """
    from collections.abc import Mapping

    if legacy_mapping:
        for key in legacy_mapping:
            if key not in ("bandwidth", "spot_radius", "cell_spot", "spatial_mapping", "coverage"):
                raise TypeError(f"prepare_data() got an unexpected keyword argument {key!r}")
        warnings.warn("Pass mapping options to construct_mapping(data, ...) after prepare_data(...).",
                      DeprecationWarning, stacklevel=2)
        if legacy_mapping.get("spatial_mapping") is not None:
            # The old API always took coverage from the cached mapping.
            legacy_mapping.pop("coverage", None)

    if not isinstance(reference, ReferenceData):
        raise TypeError("reference must come from prepare_reference or ReferenceData.load")
    if protein_metadata is not None and not isinstance(protein_metadata, Mapping):
        raise TypeError("protein_metadata must be a mapping of measurement/transform descriptions")
    for name, obj in (("RNA", adata_rna), ("protein", adata_protein)):
        if obj.n_obs == 0 or obj.n_vars == 0:
            raise ValueError(f"{name} AnnData must be nonempty")
        for axis in ("obs_names", "var_names"):
            names = tuple(str(v) for v in getattr(obj, axis))
            if len(names) != len(set(names)):
                raise ValueError(f"{name} {axis} must be unique")
    missing = sorted(set(reference.gene_names) - set(adata_rna.var_names))
    if missing:
        raise ValueError(f"RNA is missing {len(missing)} reference genes: {missing[:8]}; "
                         "prepare one reference using the shared measured gene universe")
    selected = adata_rna[:, list(reference.gene_names)]
    y = _adata_matrix(selected, rna_layer, "RNA")
    x = _adata_matrix(adata_protein, protein_layer, "protein")
    # A sparse sum materializes only the spot-length library-size vector.
    exposure = np.asarray(y.sum(axis=1)).reshape(-1)
    if not np.isfinite(exposure).all() or (exposure <= 0).any():
        bad = np.flatnonzero(~np.isfinite(exposure) | (exposure <= 0))
        names = adata_rna.obs_names[bad[:8]].tolist()
        raise ValueError(f"RNA selected-gene library size must be positive; invalid spots: {names}")
    if not np.allclose(np.asarray(reference.xi).sum(axis=1), 1.0):
        raise ValueError("reference signatures must use selected-gene normalization (row sum 1)")

    if not isinstance(markers, Mapping):
        raise TypeError("markers must map cell-type names to lists of protein names")
    unknown_types = set(markers) - set(reference.type_names)
    if unknown_types:
        raise ValueError(f"markers contain unknown cell types: {sorted(unknown_types)}")
    protein_names = tuple(str(v) for v in adata_protein.var_names)
    protein_index = {name: i for i, name in enumerate(protein_names)}
    marker_mask = np.zeros((len(reference.type_names), len(protein_names)), dtype=bool)
    marker_record = {}
    for i, name in enumerate(reference.type_names):
        names = markers.get(name, ())
        if isinstance(names, str):
            raise TypeError(f"markers[{name!r}] must be a list, not a single string")
        names = list(names)
        unknown = set(names) - set(protein_index)
        if unknown:
            raise ValueError(f"markers[{name!r}] contains proteins absent from AnnData: {sorted(unknown)}")
        marker_mask[i, [protein_index[p] for p in names]] = True
        marker_record[name] = names

    if rna_spatial_key not in adata_rna.obsm or protein_spatial_key not in adata_protein.obsm:
        raise ValueError("RNA and protein AnnData must contain the specified spatial coordinates")
    spot_xy = np.array(adata_rna.obsm[rna_spatial_key], dtype=np.float64, copy=True)
    cell_xy = np.array(adata_protein.obsm[protein_spatial_key], dtype=np.float64, copy=True)
    spot_names = tuple(str(v) for v in adata_rna.obs_names)
    cell_names = tuple(str(v) for v in adata_protein.obs_names)

    data = CellWeaverData(
        y=y, x=x, xi=reference.xi, marker_mask=marker_mask, exposure=exposure,
        spot_xy=spot_xy, cell_xy=cell_xy,
        type_names=reference.type_names, gene_names=reference.gene_names,
        protein_names=protein_names, spot_names=spot_names, cell_names=cell_names,
        coordinate_units=_units(coordinate_units),
        pi_prior_concentration=pi_prior_concentration,
        device=device, dtype=torch.float32 if dtype is None else dtype,
        provenance={"preprocessing": "STitch3D-selected-gene-reference-v1",
                    "reference": reference.provenance, "rna_layer": rna_layer,
                    "protein_layer": protein_layer, "markers": marker_record,
                    "protein_input": dict(protein_metadata or {}),
                    "rna_spatial_key": rna_spatial_key,
                    "protein_spatial_key": protein_spatial_key,
                    "exposure": "sum of selected RNA gene counts"},
    )
    if data.dtype != torch.float64:
        data._source_xy = {"spot_xy": spot_xy, "cell_xy": cell_xy}
    if legacy_mapping:
        return construct_mapping(data, **legacy_mapping)
    return data


def construct_mapping(
    data: CellWeaverData,
    *,
    bandwidth=None,
    spot_radius=None,
    cell_spot=None,
    coverage=None,
    spatial_mapping=None,
) -> CellWeaverData:
    """Return a copy with fixed cell-to-spot weights for annotation.

    The coordinates must share a frame. Supply a positive ``bandwidth`` and
    either ``spot_radius`` or one zero-based ``cell_spot`` index per cell
    (-1 outside). The Gaussian cutoff encloses ``coverage`` mass (default 0.95).
    Alternatively pass just ``spatial_mapping`` to reuse a saved mapping with
    matching axes, coordinates and units. To inspect unsupported cells before
    constructing a fit-ready mapping, use ``build_spatial_mapping`` directly.

    The original data remain available for alignment or other mappings.
    The returned object shares the prepared measurements and priors.
    """
    if not isinstance(data, CellWeaverData):
        raise TypeError("data must be a CellWeaverData object from prepare_data or the constructor")
    spot_xy = data._mapping_xy("spot_xy")
    cell_xy = data._mapping_xy("cell_xy")
    if spatial_mapping is None:
        if bandwidth is None:
            raise ValueError("bandwidth is required when building a new spatial mapping")
        spatial_mapping = build_spatial_mapping(
            spot_xy, cell_xy, bandwidth=bandwidth,
            spot_radius=as_numpy(spot_radius, passthrough=True),
            cell_spot=as_numpy(cell_spot, passthrough=True),
            coverage=0.95 if coverage is None else coverage,
            spot_names=data.spot_names, cell_names=data.cell_names,
            coordinate_units="um" if data.coordinate_units is None else data.coordinate_units)
    else:
        if not isinstance(spatial_mapping, SpatialMapping):
            raise TypeError("spatial_mapping must be a SpatialMapping")
        if any(value is not None for value in (bandwidth, spot_radius, cell_spot, coverage)):
            raise ValueError("supply a spatial_mapping or new geometry parameters, not both")
        for name, expected in (("spot_xy", spot_xy), ("cell_xy", cell_xy)):
            if not np.array_equal(getattr(spatial_mapping, name), expected):
                raise ValueError(f"spatial_mapping {name} do not match input coordinates")

    # Reuse validation without rescanning the RNA and protein matrices.
    mapped = copy(data)
    mapped.spatial_mapping = spatial_mapping
    mapped.cell_spot = spatial_mapping.cell_spot
    mapped._validate_mapping()
    if not spatial_mapping.supported.all():
        bad = np.flatnonzero(~spatial_mapping.supported)
        names = [mapped.cell_names[i] for i in bad[:8]]
        raise ValueError(f"{len(bad)} cells have no spot within the spatial cutoff: {names}; "
                         "inspect build_spatial_mapping(...).supported, check coordinates, "
                         "or increase bandwidth")
    return mapped


def _adata_matrix(adata, layer, label):
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"{label} AnnData has no layer {layer!r}")
    matrix = adata.X if layer is None else adata.layers[layer]
    if matrix is None:
        raise ValueError(f"{label} expression matrix is missing")
    return matrix.copy()
