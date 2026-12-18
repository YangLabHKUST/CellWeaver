"""Spatial mappings and fixed or differentiable annotation mixture weights."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def gaussian_attention(cells, spots, pi, bandwidth):
    """Full Gaussian mixture on centered coordinates via native CUDA SDPA.

    The omitted query norm is constant across each softmax row. Zero padding
    aligns the feature dimensions without changing the logits or their scale.
    Require the efficient kernel: a dense math fallback may exceed GPU memory.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    x, y = cells / bandwidth, spots / bandwidth
    q = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    k = torch.cat((y, -0.5 * y.square().sum(1, keepdim=True)), dim=1)
    q, k = F.pad(q, (0, 5)), F.pad(k, (0, 5))
    width = pi.shape[1]
    v = F.pad(pi, (0, -width % 8)) if width % 8 else pi.contiguous()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = F.scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None], dropout_p=0., scale=1.)
    return result[0, 0, :, :width]


def gaussian_mixture(pi, spots, cells, bandwidth, neighbors=None):
    """Equation (8): normalize spatial weights, then mix spot compositions."""
    if neighbors is None or neighbors >= len(spots):
        distances = torch.cdist(cells, spots).square()
        weights = torch.softmax(-distances / (2 * bandwidth**2), dim=-1)
        return weights @ pi
    with torch.no_grad():
        indices = torch.cdist(cells, spots).topk(neighbors, largest=False).indices
    distances = (cells[:, None] - spots[indices]).square().sum(-1)
    weights = torch.softmax(-distances / (2 * bandwidth**2), dim=-1)
    return (weights[..., None] * pi[indices]).sum(-2)


class _OutsideBucketMixture(torch.autograd.Function):
    """Weighted neighbor sums for one degree bucket of outside cells.

    The forward pass is the padded gather-and-sum of the subset path. The
    backward pass gives each spot the sum of ``grad[row] * weight`` over the
    bucket's real edges, added one by one in (cell, slot) order. On CUDA,
    PyTorch's sort-based backward of the gather accumulates repeated indices
    in that same order and precision, so d/dpi is unchanged bitwise. Zero-weight
    padding is skipped: it only adds exact zeros to spot 0, but with many
    outside cells those zeros form one long run of a repeated index, which the
    gather's CUDA backward processes serially.
    """

    @staticmethod
    def forward(ctx, pi, columns, weights, edge_rows, edge_weights, edge_counts):
        ctx.save_for_backward(edge_rows, edge_weights, edge_counts)
        return (pi[columns] * weights.to(dtype=pi.dtype)[..., None]).sum(1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        edge_rows, edge_weights, edge_counts = ctx.saved_tensors
        contributions = grad[edge_rows] * edge_weights.to(dtype=grad.dtype)[:, None]
        grad_pi = torch.segment_reduce(contributions, "sum", lengths=edge_counts, unsafe=True)
        return grad_pi, None, None, None, None, None


class AnnotationWeights:
    """Keep observed spot membership; interpolate only cells marked -1.

    Coordinates are already in the same tissue frame. Subtracting one common
    origin improves distance precision; it does not move either tissue.
    """

    def __init__(self, data, bandwidth=None, *, neighbors=None):
        if data.cell_spot is None:
            raise ValueError("annotation requires cell_spot; use -1 for outside cells")
        self.mapping = data.cell_spot
        self.has_outside = bool((self.mapping == -1).any())
        self.bandwidth = bandwidth
        self.neighbors = neighbors
        self.prepared = getattr(data, "spatial_mapping", None)
        # Only these geometries can compute all cell mixtures without a dense
        # cells-by-spots distance matrix. The model may use this opt-in flag.
        self.supports_full_mixture = self.prepared is not None or not self.has_outside
        if self.prepared is not None:
            self._prepare_sparse(data, bandwidth, neighbors)
            return
        if self.has_outside:
            if bandwidth is None or not math.isfinite(bandwidth) or bandwidth <= 0:
                raise ValueError("outside cells require a positive outside_bandwidth")
            if data.spot_xy is None or data.cell_xy is None:
                raise ValueError("outside cells require spot_xy and cell_xy in common units")
            center = data.spot_xy.mean(0)
            self.spots = data.spot_xy - center
            self.cells = data.cell_xy - center

    def _prepare_sparse(self, data, bandwidth, neighbors):
        """Cache exact outside neighborhoods; inside cells need only an index.

        Power-of-two degree buckets pad each outside neighborhood to less than
        twice its own degree. One high-degree cell cannot expand every other
        row to that degree. Zero padding neither drops nor renormalizes edges.
        For full calls each bucket also keeps its real edges sorted by spot,
        which _OutsideBucketMixture uses in the backward pass.
        All indexing structures are prepared once, not rebuilt during fitting.
        """
        prepared = self.prepared
        if bandwidth is not None and not math.isclose(float(bandwidth), prepared.bandwidth):
            raise ValueError("outside_bandwidth differs from the prepared mapping; rebuild the mapping")
        if neighbors is not None:
            raise ValueError("neighbors cannot override a prepared finite-radius mapping")
        if not prepared.supported.all():
            raise ValueError("spatial_mapping contains cells without a spot inside the cutoff; "
                             "check coordinates or rebuild with a larger bandwidth")
        self.bandwidth = prepared.bandwidth
        weights = prepared.weights
        self.shape = weights.shape
        degrees = np.diff(weights.indptr)
        inside_rows = np.flatnonzero(prepared.cell_spot >= 0)
        if len(inside_rows):
            offsets = weights.indptr[inside_rows]
            if (not np.all(degrees[inside_rows] == 1)
                    or not np.array_equal(weights.indices[offsets], prepared.cell_spot[inside_rows])
                    or not np.all(weights.data[offsets] == 1)):
                raise ValueError("prepared inside weights must match one-hot cell_spot membership")
        outside_rows = np.flatnonzero(prepared.cell_spot == -1)
        if len(outside_rows) and np.any(degrees[outside_rows] < 1):
            raise ValueError("spatial_mapping contains outside cells without supported neighbors")
        self._inside_rows = torch.as_tensor(inside_rows, dtype=torch.long, device=data.device)
        self._inside_spots = torch.as_tensor(prepared.cell_spot[inside_rows], dtype=torch.long, device=data.device)
        bucket_ids = np.full(self.shape[0], -1, dtype=np.int64)
        bucket_positions = np.zeros(self.shape[0], dtype=np.int64)
        self._outside_buckets = []
        self._outside_backward = []
        if len(outside_rows):
            powers = (int(degrees[outside_rows].max()) - 1).bit_length() + 1
            capacities = np.array([1 << power for power in range(powers)])
            assigned_buckets = np.searchsorted(capacities, degrees[outside_rows])
            for source_bucket in np.unique(assigned_buckets):
                rows = outside_rows[assigned_buckets == source_bucket]
                degree = degrees[rows]
                capacity = int(capacities[source_bucket])
                columns = np.zeros((len(rows), capacity), dtype=np.int64)
                values = np.zeros((len(rows), capacity), dtype=weights.data.dtype)
                edge_rows = np.repeat(np.arange(len(rows)), degree)
                edge_slots = np.arange(int(degree.sum())) - np.repeat(degree.cumsum() - degree, degree)
                source_edges = np.repeat(weights.indptr[rows], degree) + edge_slots
                columns[edge_rows, edge_slots] = weights.indices[source_edges]
                values[edge_rows, edge_slots] = weights.data[source_edges]
                bucket_ids[rows] = len(self._outside_buckets)
                bucket_positions[rows] = np.arange(len(rows))
                self._outside_buckets.append((
                    torch.as_tensor(rows, dtype=torch.long, device=data.device),
                    torch.as_tensor(columns, dtype=torch.long, device=data.device),
                    torch.as_tensor(values, dtype=data.dtype, device=data.device),
                ))
                # Real edges in (cell, slot) order, stably sorted by spot.
                edge_spots = weights.indices[source_edges]
                order = np.argsort(edge_spots, kind="stable")
                self._outside_backward.append((
                    torch.as_tensor(edge_rows[order], dtype=torch.long, device=data.device),
                    torch.as_tensor(values[edge_rows[order], edge_slots[order]], dtype=data.dtype, device=data.device),
                    torch.as_tensor(np.bincount(edge_spots, minlength=self.shape[1]), dtype=torch.long, device=data.device),
                ))
        self._bucket_ids = torch.as_tensor(bucket_ids, dtype=torch.long, device=data.device)
        self._bucket_positions = torch.as_tensor(bucket_positions, dtype=torch.long, device=data.device)

    def _prepared_indices(self, pi, indices):
        """Normalize the existing prepared-mapping indexing contract."""
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.shape[0])
            # Python permits empty slices whose bounds oppose the step;
            # torch.arange rejects those bounds instead of returning empty.
            row_ids = (torch.arange(start, stop, step, device=pi.device)
                       if len(range(start, stop, step)) else
                       torch.empty(0, dtype=torch.long, device=pi.device))
        else:
            row_ids = torch.as_tensor(indices, device=pi.device)
            if row_ids.ndim != 1:
                raise ValueError("cell indices must be a one-dimensional integer vector or boolean mask")
            if row_ids.dtype == torch.bool:
                if len(row_ids) != self.shape[0]:
                    raise ValueError("boolean cell mask must match the number of cells")
                row_ids = row_ids.nonzero(as_tuple=True)[0]
            elif row_ids.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
                row_ids = row_ids.long()
                if ((row_ids < -self.shape[0]) | (row_ids >= self.shape[0])).any():
                    raise IndexError("cell index out of bounds")
                row_ids = row_ids.remainder(self.shape[0]) if self.shape[0] else row_ids
            else:
                raise TypeError("cell indices must be integers or booleans")
        return row_ids

    def _full_outside_mixture(self, pi):
        """All cells at once; values and d/dpi match the selected-row path bitwise.

        Inside cells use the same lookup ``pi[cell_spot]``, restricted to inside
        rows. The selected-row path also gathers spot 0 as a placeholder for every
        outside row and discards it; those zero gradients form one long run of a
        repeated index in the gather's backward. Outside buckets use
        _OutsideBucketMixture. Creating the inside lookup first and the buckets in
        order keeps the order in which autograd sums the pieces of d/dpi.
        Used for CUDA float32/float64 only. CPU calls use the selected-row path.
        Multithreaded float32 gradients on CPU can vary across runs.
        """
        inside = pi[self._inside_spots]
        positions, values = [], []
        for (cells, columns, weights), backward in zip(self._outside_buckets, self._outside_backward):
            positions.append(cells)
            values.append(_OutsideBucketMixture.apply(pi, columns, weights, *backward))
        mixtures = pi.new_zeros((self.shape[0], pi.shape[1])).index_copy(0, self._inside_rows, inside)
        return mixtures.index_copy(0, torch.cat(positions), torch.cat(values))

    def _prepared_mixture(self, pi, indices):
        if (indices is None and self.has_outside and pi.is_cuda
                and pi.dtype in (torch.float32, torch.float64)):
            return self._full_outside_mixture(pi)
        row_ids = None if indices is None else self._prepared_indices(pi, indices)
        mapping = self.mapping if row_ids is None else self.mapping[row_ids]
        if not self.has_outside:
            return pi[mapping]
        # Selected rows, CPU, or CUDA full calls in other dtypes.
        # Outside rows are replaced below; their placeholder gather contributes
        # no gradient after index_copy. Inside rows keep their exact hard value.
        mixtures = pi[mapping.clamp_min(0)]
        selected_buckets = None if row_ids is None else self._bucket_ids[row_ids]
        positions, values = [], []
        for bucket, (cells, columns, weights) in enumerate(self._outside_buckets):
            if row_ids is None:
                selected_positions = cells
            else:
                selected_positions = (selected_buckets == bucket).nonzero(as_tuple=True)[0]
                if not selected_positions.numel():
                    continue
                table_rows = self._bucket_positions[row_ids[selected_positions]]
                columns = columns[table_rows]
                weights = weights[table_rows]
            positions.append(selected_positions)
            values.append((pi[columns] * weights.to(dtype=pi.dtype)[..., None]).sum(1))
        if positions:
            mixtures = mixtures.index_copy(0, torch.cat(positions), torch.cat(values))
        return mixtures

    def __call__(self, pi, indices=None):
        if self.prepared is not None:
            return self._prepared_mixture(pi, indices)
        mapping = self.mapping if indices is None else self.mapping[indices]
        if not self.has_outside:
            return pi[mapping]
        cells = self.cells if indices is None else self.cells[indices]
        outside = mapping == -1
        mixtures = pi[mapping.clamp_min(0)]
        mixtures[outside] = gaussian_mixture(
            pi, self.spots, cells[outside], self.bandwidth, self.neighbors)
        return mixtures


# Sparse finite-radius mappings; these are priors, not posterior assignments.

def _coordinates(values, name, *, require_rows=False):
    values = np.array(values, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"{name} must have shape [n, 2]")
    if require_rows and not len(values):
        raise ValueError(f"{name} must contain at least one spot")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite coordinates")
    return values


def _axis_names(values, size, name):
    if values is None:
        return tuple(str(i) for i in range(size))
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of axis names")
    values = np.asarray(values, dtype=object)
    if values.shape != (size,) or any(
            value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
            for value in values):
        raise ValueError(f"{name} must contain one name per axis entry")
    names = tuple(str(value) for value in values)
    if len(set(names)) != size or any(not name.strip() for name in names):
        raise ValueError(f"{name} must contain unique, nonempty names")
    return names


def _parameters(bandwidth, coverage):
    bandwidth, coverage = float(bandwidth), float(coverage)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("coverage must lie strictly between zero and one")
    cutoff = bandwidth * np.sqrt(-2.0 * np.log1p(-coverage))
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("bandwidth and coverage must give a finite positive cutoff")
    return bandwidth, coverage, float(cutoff)


def _hard_mapping(values, num_cells, num_spots):
    values = np.asarray(values)
    if values.shape != (num_cells,) or values.dtype.kind not in "iuf":
        raise ValueError("cell_spot must contain one integer index per cell")
    if (not np.isfinite(values).all() or (values != np.floor(values)).any()
            or (values < -1).any() or (values >= num_spots).any()):
        raise ValueError("cell_spot must contain spot indices or -1 for outside")
    return values.astype(np.int64, copy=True)


def _spot_radii(values, num_spots, cutoff):
    radii = np.array(values, dtype=np.float64, copy=True)
    if radii.ndim == 0:
        radii = np.full(num_spots, radii.item())
    if (radii.shape != (num_spots,) or not np.isfinite(radii).all()
            or (radii < 0).any() or (radii > cutoff).any()):
        raise ValueError("spot_radius must be a scalar or one radius per spot, in [0, cutoff]")
    return radii


def _circle_mapping(distances, radii):
    edges = distances.tocoo(copy=False)
    inside = edges.data <= radii[edges.row]
    spot_ids, cell_ids = edges.row[inside], edges.col[inside]
    order = np.lexsort((spot_ids, edges.data[inside], cell_ids))
    cell_ids, spot_ids = cell_ids[order], spot_ids[order]
    first = (np.r_[True, cell_ids[1:] != cell_ids[:-1]] if len(cell_ids)
             else np.zeros(0, dtype=bool))
    mapping = np.full(distances.shape[1], -1, dtype=np.int64)
    mapping[cell_ids[first]] = spot_ids[first]
    return mapping


def _weights_from_distances(distances, cell_spot, bandwidth):
    # CSR transposition retains explicit zero-distance entries. Do not remove
    # zeros from distances: zero denotes a real edge between coincident points.
    by_cell = distances.T.tocsr()
    by_cell.sort_indices()
    rows = np.repeat(np.arange(len(cell_spot)), np.diff(by_cell.indptr))
    assigned = cell_spot[rows]
    is_assigned_edge = (assigned >= 0) & (by_cell.indices == assigned)
    found = np.bincount(rows[is_assigned_edge], minlength=len(cell_spot)) > 0
    missing = np.flatnonzero((cell_spot >= 0) & ~found)
    if len(missing):
        raise ValueError(
            "assigned inside cell-spot pairs exceed the spatial cutoff; "
            f"increase bandwidth (cell indices {missing[:10].tolist()})"
        )
    values = np.exp(-0.5 * (by_cell.data / bandwidth) ** 2)
    hard_rows = assigned >= 0
    values[hard_rows] = is_assigned_edge[hard_rows].astype(np.float64)
    weights = csr_matrix((values, by_cell.indices.copy(), by_cell.indptr.copy()),
                         shape=by_cell.shape)
    weights.eliminate_zeros()  # Only weights, never the distance matrix.
    row_mass = np.asarray(weights.sum(axis=1)).ravel()
    supported = row_mass > 0
    weights.data /= np.repeat(row_mass, np.diff(weights.indptr))
    return weights, supported


@dataclass(frozen=True)
class SpatialMapping:
    """Validated spatial priors with explicit axis order and unsupported cells.

    ``distances`` is spots × cells and includes exact-zero distance edges.
    ``weights`` is cells × spots: inside rows are one-hot, supported outside
    rows sum to one, and unsupported rows are zero (no implicit fallback).
    """

    cell_spot: np.ndarray
    distances: csr_matrix
    weights: csr_matrix
    supported: np.ndarray
    spot_xy: np.ndarray
    cell_xy: np.ndarray
    spot_names: tuple[str, ...]
    cell_names: tuple[str, ...]
    bandwidth: float
    coverage: float
    cutoff_radius: float
    coordinate_units: str
    spot_radius: np.ndarray | None = None

    def metadata(self):
        metadata = {
            "schema_version": 1,
            "bandwidth": self.bandwidth,
            "coverage": self.coverage,
            "cutoff_radius": self.cutoff_radius,
            "coordinate_units": self.coordinate_units,
            "num_spots": len(self.spot_xy),
            "num_cells": len(self.cell_xy),
            "distance_shape": list(self.distances.shape),
            "weight_shape": list(self.weights.shape),
            "distance_edges": int(self.distances.nnz),
            "zero_distance_edges": int(np.count_nonzero(self.distances.data == 0)),
            "inside_cells": int(np.count_nonzero(self.cell_spot >= 0)),
            "supported_cells": int(np.count_nonzero(self.supported)),
            "unsupported_cells": int(np.count_nonzero(~self.supported)),
            "distance_orientation": "spots_by_cells",
            "weight_orientation": "cells_by_spots",
            "weight_semantics": "fixed spatial mixture prior, not spot posterior",
            "unsupported_policy": "zero row; no fallback",
            "coverage_semantics": "enclosed mass of a continuous isotropic 2D Gaussian",
            "membership_source": "circles" if self.spot_radius is not None else "explicit_cell_spot",
        }
        if self.spot_radius is not None:
            if np.all(self.spot_radius == self.spot_radius[0]):
                metadata["uniform_spot_radius"] = float(self.spot_radius[0])
            else:
                metadata["radius_min"] = float(self.spot_radius.min())
                metadata["radius_max"] = float(self.spot_radius.max())
        return metadata

    def save(self, path):
        """Write one NPZ file at the exact path, without object arrays/pickle."""
        path = Path(path)
        arrays = {
            "metadata": np.asarray(json.dumps(self.metadata(), allow_nan=False)),
            "spot_xy": self.spot_xy, "cell_xy": self.cell_xy,
            "spot_names": np.asarray(self.spot_names, dtype=str),
            "cell_names": np.asarray(self.cell_names, dtype=str),
            "cell_spot": self.cell_spot, "supported": self.supported,
            "spot_radius": (self.spot_radius if self.spot_radius is not None
                            else np.empty(0, dtype=np.float64)),
        }
        for name in ("distances", "weights"):
            matrix = getattr(self, name)
            arrays.update({f"{name}_data": matrix.data,
                           f"{name}_indices": matrix.indices,
                           f"{name}_indptr": matrix.indptr,
                           f"{name}_shape": np.asarray(matrix.shape, dtype=np.int64)})
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path):
        """Load and check axes, sparse structure and the saved weight contract."""
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"].item()))
            if meta.get("schema_version") != 1:
                raise ValueError("unsupported SpatialMapping schema_version")
            bandwidth, coverage, cutoff = _parameters(meta["bandwidth"], meta["coverage"])
            if not np.isclose(meta["cutoff_radius"], cutoff, rtol=1e-14, atol=0):
                raise ValueError("saved cutoff is inconsistent with bandwidth/coverage")
            spots = _coordinates(archive["spot_xy"], "spot_xy", require_rows=True)
            cells = _coordinates(archive["cell_xy"], "cell_xy")
            spot_names = _axis_names(archive["spot_names"], len(spots), "spot_names")
            cell_names = _axis_names(archive["cell_names"], len(cells), "cell_names")
            mapping = _hard_mapping(archive["cell_spot"], len(cells), len(spots))
            source, saved_radii = meta["membership_source"], archive["spot_radius"]
            if source == "circles":
                # Saved circle parameters must have exactly one value per spot.
                if saved_radii.shape != (len(spots),):
                    raise ValueError("saved spot_radius shape disagrees with spot axis")
                radii = _spot_radii(saved_radii, len(spots), cutoff)
            elif source == "explicit_cell_spot" and saved_radii.shape == (0,):
                radii = None
            else:
                raise ValueError("saved membership_source disagrees with spot_radius")
            matrices = {}
            for name, shape in (("distances", (len(spots), len(cells))),
                                ("weights", (len(cells), len(spots)))):
                if not np.array_equal(archive[f"{name}_shape"], shape):
                    raise ValueError(f"saved {name} shape disagrees with axes")
                indices, indptr = archive[f"{name}_indices"], archive[f"{name}_indptr"]
                if indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu":
                    raise ValueError(f"saved {name} CSR indices must be integers")
                matrix = csr_matrix((archive[f"{name}_data"], indices, indptr), shape=shape)
                matrix.check_format(full_check=True)
                if (not matrix.has_canonical_format or not np.isfinite(matrix.data).all()
                        or (matrix.data < 0).any()):
                    raise ValueError(f"saved {name} must be canonical, finite and nonnegative")
                matrices[name] = matrix
            if (matrices["distances"].data > cutoff).any():
                raise ValueError("saved distances exceed the spatial cutoff")
            if radii is not None and not np.array_equal(
                    mapping, _circle_mapping(matrices["distances"], radii)):
                raise ValueError("saved cell_spot disagrees with circle membership")
            expected, supported = _weights_from_distances(matrices["distances"], mapping, bandwidth)
            saved = matrices["weights"]
            if (not np.array_equal(saved.indptr, expected.indptr)
                    or not np.array_equal(saved.indices, expected.indices)
                    or not np.allclose(saved.data, expected.data, rtol=1e-12, atol=0)):
                raise ValueError("saved weights disagree with distances and inside assignments")
            if not np.array_equal(archive["supported"], supported):
                raise ValueError("saved supported flags disagree with weights")
            units = _units(meta["coordinate_units"])
        return cls(mapping, matrices["distances"], saved, supported, spots, cells,
                   spot_names, cell_names, bandwidth, coverage, cutoff, units, radii)


def _units(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("coordinate_units must be a nonempty string")
    return value


def build_spatial_mapping(spot_xy, cell_xy, *, bandwidth, spot_radius=None,
                          cell_spot=None, coverage=0.95, spot_names=None,
                          cell_names=None, coordinate_units="um"):
    """Build sparse distance edges and hard-inside/soft-outside spatial priors.

    Coordinates and all lengths use ``coordinate_units``. Provide circles via
    ``spot_radius`` OR explicit ``cell_spot`` (-1 for outside), never both.
    One of these is required; to mark every cell as outside, pass all -1 in
    ``cell_spot``. Overlapping circles choose the closest spot, breaking exact
    distance ties by the smaller spot index.
    """
    spots = _coordinates(spot_xy, "spot_xy", require_rows=True)
    cells = _coordinates(cell_xy, "cell_xy")
    bandwidth, coverage, cutoff = _parameters(bandwidth, coverage)
    units = _units(coordinate_units)
    spot_names = _axis_names(spot_names, len(spots), "spot_names")
    cell_names = _axis_names(cell_names, len(cells), "cell_names")
    if spot_radius is not None and cell_spot is not None:
        raise ValueError("provide either spot_radius or cell_spot, not both")
    if spot_radius is None and cell_spot is None:
        raise ValueError("provide spot_radius or cell_spot to define inside cells; "
                         "use all -1 in cell_spot to explicitly mark all cells outside")
    mapping = (np.full(len(cells), -1, dtype=np.int64) if cell_spot is None
               else _hard_mapping(cell_spot, len(cells), len(spots)))
    radii = (None if spot_radius is None
             else _spot_radii(spot_radius, len(spots), cutoff))
    edges = cKDTree(spots).sparse_distance_matrix(
        cKDTree(cells), max_distance=cutoff, output_type="coo_matrix")
    if radii is not None:
        mapping = _circle_mapping(edges, radii)
    distances = edges.tocsr()
    distances.sort_indices()
    weights, supported = _weights_from_distances(distances, mapping, bandwidth)
    return SpatialMapping(mapping, distances, weights, supported, spots, cells,
                          spot_names, cell_names, bandwidth, coverage, cutoff, units, radii)


# Learnable rigid geometry shared by fitting and posterior prediction.

# Upper bound on one temporary distance matrix in the alignment fallback.
_ALIGNMENT_TILE_BYTES = 64 * 1024**2


class GaussianSpatialWeights(nn.Module):
    """g(u)=R(theta)F(u-u_bar)+v_bar+T and tau=softmax(-d²/2h²) @ pi.

    F optionally flips the centered first coordinate before rotation.
    Reflection is fixed discrete state, never an optimization parameter.

    Translation is optimized in units of ``h_start`` so rotation and translation
    can share an optimizer without expressing a learning rate in micrometers.
    Kernel centering is invariant to the RNA coordinate origin.
    """

    def __init__(self, spot_xy, cell_xy, bandwidth, *, rotation=0.0,
                 translation=(0.0, 0.0), neighbors=None, reflection=False, sdpa=False):
        super().__init__()
        if not isinstance(reflection, bool):
            raise ValueError("reflection must be a bool")
        self.reflection = reflection
        self.register_buffer("spot_xy", spot_xy)
        self.register_buffer("cell_xy", cell_xy)
        self.register_buffer("source_center", spot_xy.mean(0))
        self.register_buffer("target_center", cell_xy.mean(0))
        self.rotation = nn.Parameter(spot_xy.new_tensor(float(rotation)))
        self.translation_scale = float(bandwidth)
        shift = torch.as_tensor(translation, device=spot_xy.device, dtype=spot_xy.dtype).detach().clone()
        self.shift = nn.Parameter(shift / self.translation_scale)
        self.bandwidth = float(bandwidth)
        self.supports_full_mixture = sdpa and neighbors is None
        self.neighbors = neighbors

    @property
    def translation(self):
        return self.shift * self.translation_scale

    def _centered_spots(self):
        spots = self.spot_xy - self.source_center
        return spots * spots.new_tensor([-1., 1.]) if self.reflection else spots

    def transformed_spots(self):
        c, s = self.rotation.cos(), self.rotation.sin()
        rotation = torch.stack((c, -s, s, c)).reshape(2, 2)
        return self._centered_spots() @ rotation.T + self.target_center + self.translation

    def forward(self, pi, cell_indices=None):
        cells = self.cell_xy if cell_indices is None else self.cell_xy[cell_indices]
        # Center before cdist's matrix product to avoid cancellation for large
        # coordinate origins in float32 (e.g. slide-global pixel coordinates).
        cells = cells - self.target_center
        c, s = self.rotation.cos(), self.rotation.sin()
        rotation = torch.stack((c, -s, s, c)).reshape(2, 2)
        spots = self._centered_spots() @ rotation.T + self.translation
        if self.supports_full_mixture:
            return gaussian_attention(cells, spots, pi, self.bandwidth)
        # Bound distance storage independently of the protein minibatch.
        # Checkpoint large fits so backward does not retain every weight tile.
        limit = max(1, _ALIGNMENT_TILE_BYTES // (len(spots) * cells.element_size()))
        if len(self.cell_xy) <= limit:
            return gaussian_mixture(pi, spots, cells, self.bandwidth, self.neighbors)
        from torch.utils.checkpoint import checkpoint

        def block(rows):
            args = (pi, spots, rows, self.bandwidth, self.neighbors)
            if torch.is_grad_enabled() and any(t.requires_grad for t in args[:3]):
                return checkpoint(gaussian_mixture, *args, use_reentrant=False,
                                  preserve_rng_state=False)
            return gaussian_mixture(*args)

        return torch.cat([block(rows) for rows in cells.split(limit)])


def _weights(data, state, spatial_weights, bandwidth):
    state.validate(data)
    if spatial_weights is not None:
        return spatial_weights
    if state.metadata.get("spatial_mode") in ("alignment", "custom"):
        raise ValueError("This state requires spatial_weights; restore CellWeaverResult for aligned prediction")
    saved_data = state.metadata.get("data") or {}
    saved_mapping = saved_data.get("spatial_mapping")
    if saved_mapping is not None:
        current = getattr(data, "spatial_mapping", None)
        if current is None:
            raise ValueError("This state was fitted with a finite spatial_mapping; restore it before reuse")
        if (current.bandwidth != saved_mapping["bandwidth"]
                or current.coverage != saved_mapping["coverage"]):
            raise ValueError("The saved state's spatial kernel differs from spatial_mapping")
    if bandwidth is None:
        bandwidth = state.metadata.get("outside_bandwidth")
    return AnnotationWeights(data, bandwidth=bandwidth)


# Rigid geometry solvers; the caller supplies the frozen-posterior objective.

_MAX_STEP_FRACTION = 0.5

def _geometry_max_evaluations(config):
    """Use the explicit budget or the existing L-BFGS default formula."""
    return (config.geometry_max_eval if config.geometry_max_eval is not None
            else config.geometry_steps * 5 // 4)


def _geometry_optimizer(geometry, config):
    """Configure Adam or per-block L-BFGS with optional physical rotation scaling.

    The radius is measured from the supplied spot cloud about its rotation
    center; it uses neither target correspondences nor reference coordinates.
    The scale uses the fixed translation_scale (h_start). Adam changes its
    rotation LR; L-BFGS scales its coordinates.
    """
    if config.geometry_optimizer == "lbfgs":
        scale, radius = _geometry_rotation_scale(geometry, config)
        return None, {"method": "LBFGS", "auto_scale_rotation": config.geometry_auto_scale_rotation,
            "lr": config.geometry_lr, "rotation_coordinate_scale": scale,
            "spot_rms_radius": radius, "translation_scale": geometry.translation_scale,
            "line_search_fn": "strong_wolfe", "acceptance_line_search": "armijo",
            "max_rms_step_fraction_bandwidth": _MAX_STEP_FRACTION, "history_size": 20,
            "max_iter_per_block": config.geometry_steps,
            "max_eval_per_block": _geometry_max_evaluations(config),
            "tolerance_grad": 1e-7, "tolerance_change": 1e-9,
            "history_reset_each_block": True}
    if not config.geometry_auto_scale_rotation:
        return torch.optim.Adam(geometry.parameters(), lr=config.geometry_lr), None
    with torch.no_grad():
        radius = float(torch.sqrt((geometry.spot_xy - geometry.source_center).square().sum(1).mean()))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Automatic rotation learning rate requires a finite positive spot RMS radius")
    rotation_lr = config.geometry_lr * geometry.translation_scale / radius
    if not math.isfinite(rotation_lr) or rotation_lr <= 0:
        raise ValueError("Automatic rotation learning rate must be finite and positive")
    optimizer = torch.optim.Adam([
        {"params": [geometry.rotation], "lr": rotation_lr},
        {"params": [geometry.shift], "lr": config.geometry_lr},
    ], lr=config.geometry_lr)
    metadata = {"method": "Adam", "auto_scale_rotation": True,
        "rotation_lr": rotation_lr, "translation_shift_lr": config.geometry_lr,
        "spot_rms_radius": radius, "translation_scale": geometry.translation_scale,
        "nominal_displacement_scale": config.geometry_lr * geometry.translation_scale}
    return optimizer, metadata


def _geometry_rotation_scale(geometry, config):
    with torch.no_grad():
        radius = float(torch.sqrt((geometry.spot_xy - geometry.source_center).square().sum(1).mean()))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("L-BFGS requires a finite positive spot RMS radius")
    return (radius / geometry.translation_scale if config.geometry_auto_scale_rotation else 1.0), radius


class _GeometryLossHistory(list):
    """Closure evaluations plus separate solver iteration diagnostics."""
    pass


def _scaled_geometry_parameters(geometry, rotation_scale):
    """Copy rigid parameters into the displacement-scaled solver coordinates."""
    return torch.cat((geometry.rotation.detach().reshape(1) * rotation_scale,
                      geometry.shift.detach().clone()))


def _set_scaled_geometry_parameters(geometry, values, rotation_scale):
    """Apply solver coordinates without adding the copy to the autograd graph."""
    with torch.no_grad():
        geometry.rotation.copy_(values[0] / rotation_scale)
        geometry.shift.copy_(values[1:])


def _lbfgs_geometry_proposal(geometry, config, objective):
    """Joint rigid optimization in displacement-scaled coordinates.

    The three-vector is u=(r*theta/h_start, shift_x, shift_y) when scaling
    is enabled. Its gradient is obtained by the exact chain rule from the
    physical geometry parameters. A fresh optimizer is essential each block:
    q draws, the cell batch, and bandwidth can change between blocks.
    """
    scale, _ = _geometry_rotation_scale(geometry, config)
    u = nn.Parameter(_scaled_geometry_parameters(geometry, scale))
    initial_u = u.detach().clone()
    opt = torch.optim.LBFGS([u], lr=config.geometry_lr, max_iter=config.geometry_steps,
        max_eval=_geometry_max_evaluations(config), history_size=20,
        tolerance_grad=1e-7, tolerance_change=1e-9, line_search_fn="strong_wolfe")
    losses = _GeometryLossHistory()

    def closure():
        opt.zero_grad(set_to_none=True)
        geometry.zero_grad(set_to_none=True)
        _set_scaled_geometry_parameters(geometry, u, scale)
        loss = objective()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite L-BFGS geometry objective")
        loss.backward()
        u.grad = torch.cat((geometry.rotation.grad.detach().reshape(1) / scale,
                            geometry.shift.grad.detach().clone()))
        if not torch.isfinite(u.grad).all():
            raise FloatingPointError("Nonfinite L-BFGS geometry gradient")
        # Do not clip: line search needs the derivative of the returned loss.
        losses.append(float(loss.detach()))
        return loss

    geometry.requires_grad_(True)
    try:
        opt.step(closure)
        # Line-search trial evaluations may leave geometry at a rejected trial.
        # Always synchronize it to the accepted optimizer parameter vector.
        _set_scaled_geometry_parameters(geometry, u, scale)
        solver = opt.state[u]
        with torch.no_grad():
            final_loss = float(objective())
        if not math.isfinite(final_loss):
            raise FloatingPointError("Nonfinite accepted L-BFGS objective")
        losses.diagnostics = {
            "geometry_optimizer": "lbfgs",
            "geometry_steps": int(solver.get("n_iter", 0)),
            "geometry_closure_evaluations": len(losses),
            "geometry_objective_evaluations": len(losses) + 1,
            "geometry_max_iter": config.geometry_steps,
            "geometry_max_eval": _geometry_max_evaluations(config),
            "geometry_initial_objective": losses[0],
            "geometry_final_objective": final_loss,
            "geometry_loss_normalized": True,
            "geometry_scaled_parameter_move": float((u.detach() - initial_u).norm()),
            "geometry_history_reset": True,
        }
    except Exception:
        with torch.no_grad():
            u.copy_(initial_u)
        _set_scaled_geometry_parameters(geometry, u, scale)
        raise
    finally:
        geometry.zero_grad(set_to_none=True)
        geometry.requires_grad_(False)
    return losses


def _lbfgs_geometry_updates(geometry, config, objective):
    """Bound the whole proposal, then backtrack on the same frozen-q objective.

    The arc length r*abs(delta_theta) bounds the RMS rotational chord.
    With centered spots its square adds to squared translation length.
    """
    scale, radius = _geometry_rotation_scale(geometry, config)
    h0 = geometry.translation_scale
    bound = _MAX_STEP_FRACTION * geometry.bandwidth
    armijo_c1 = 1e-4
    max_backtracks = 25
    initial_u = _scaled_geometry_parameters(geometry, scale)
    original_flags = (geometry.rotation.requires_grad, geometry.shift.requires_grad)
    original_rotation = geometry.rotation.detach().clone()
    original_shift = geometry.shift.detach().clone()

    def restore_original():
        with torch.no_grad():
            geometry.rotation.copy_(original_rotation)
            geometry.shift.copy_(original_shift)

    def move_metrics(delta):
        value = delta.detach().double()
        angle = float(value[0]) / scale
        translation_squared = float(value[1:].square().sum()) * h0 * h0
        return {
            'arc_rms_um': math.sqrt((radius * angle) ** 2 + translation_squared),
            'actual_rms_um': math.sqrt((2 * radius * math.sin(angle / 2)) ** 2 + translation_squared),
            'rotation_radians': angle,
            'translation_um': (value[1:] * h0).cpu().tolist(),
        }

    trial_values = []
    try:
        geometry.requires_grad_(True)
        initial_loss = objective()
        if not torch.isfinite(initial_loss):
            raise FloatingPointError('Nonfinite initial bounded geometry objective')
        deriv = torch.autograd.grad(initial_loss, (geometry.rotation, geometry.shift))
        initial_grad = torch.cat((deriv[0].detach().reshape(1) / scale,
                                  deriv[1].detach().clone()))
        if not torch.isfinite(initial_grad).all():
            raise FloatingPointError('Nonfinite initial bounded geometry gradient')
        initial_value = float(initial_loss.detach())
        geometry.zero_grad(set_to_none=True)
        geometry.requires_grad_(False)

        native_losses = _lbfgs_geometry_proposal(geometry, config, objective)
        proposal_u = _scaled_geometry_parameters(geometry, scale)
        if not torch.isfinite(proposal_u).all():
            raise FloatingPointError('Nonfinite native geometry proposal')
        proposal_delta = proposal_u - initial_u
        proposal_move = move_metrics(proposal_delta)
        direction = proposal_delta.clone()
        direction_kind = 'native_proposal'
        if proposal_move['arc_rms_um'] > 0 and float(torch.dot(initial_grad.double(), direction.double())) >= 0:
            direction = -initial_grad
            direction_kind = 'negative_initial_gradient'
        arc = move_metrics(direction)['arc_rms_um']
        if arc > 0 and (arc > bound or direction_kind == 'negative_initial_gradient'):
            direction = direction * (bound / arc)
        slope = float(torch.dot(initial_grad.double(), direction.double()))
        accepted_u = initial_u.clone()
        accepted_value = initial_value
        accepted_alpha = 0.
        accepted = False
        backtracks = 0
        restore_original()
        # A zero gradient/proposal simply leaves the geometry unchanged.
        if slope < 0 and move_metrics(direction)['arc_rms_um'] > 0:
            with torch.no_grad():
                for backtracks in range(max_backtracks + 1):
                    alpha = 0.5 ** backtracks
                    candidate_u = initial_u + alpha * direction
                    _set_scaled_geometry_parameters(geometry, candidate_u, scale)
                    value = float(objective())
                    trial_values.append(value if math.isfinite(value) else None)
                    # Nonfinite trials are rejected and shortened. An
                    # accepted point must lower the same original loss.
                    if math.isfinite(value) and value <= initial_value + armijo_c1 * alpha * slope:
                        accepted_u = candidate_u.detach().clone()
                        accepted_value = value
                        accepted_alpha = alpha
                        accepted = True
                        break
        if accepted:
            _set_scaled_geometry_parameters(geometry, accepted_u, scale)
        else:
            restore_original()
        accepted_delta = accepted_u - initial_u
        accepted_move = move_metrics(accepted_delta)
        # Tiny float32 reconstruction error is allowed in the bound check.
        if accepted_move['arc_rms_um'] > bound * (1 + 2e-5) + 1e-5:
            raise RuntimeError('Accepted geometry exceeds its displacement bound')
        if accepted_value > initial_value:
            raise RuntimeError('Bounded geometry update increased its frozen-q loss')

        history = native_losses
        history.extend(value for value in trial_values if value is not None)
        native_diagnostics = native_losses.diagnostics
        history.diagnostics = {
            **native_diagnostics,
            'geometry_acceptance_line_search': 'armijo',
            'geometry_initial_objective': initial_value,
            'geometry_final_objective': accepted_value,
            'geometry_scaled_parameter_move': float(accepted_delta.norm()),
            'geometry_objective_evaluations': int(native_diagnostics.get(
                'geometry_objective_evaluations', len(native_losses))) + 1 + len(trial_values),
            'geometry_cap_um': bound,
            'geometry_cap_fraction_bandwidth': _MAX_STEP_FRACTION,
            'geometry_bound_applies_to': 'whole geometry block; arc-RMS physical displacement',
            'geometry_bounded_direction_kind': direction_kind,
            'geometry_bounded_accepted': accepted,
            'geometry_bounded_alpha': accepted_alpha,
            'geometry_bounded_backtracks': backtracks,
            'geometry_armijo_c1': armijo_c1,
            'geometry_initial_gradient_u': initial_grad.detach().cpu().tolist(),
            'geometry_bounded_direction_slope': slope,
            'geometry_native_proposal': proposal_move,
            'geometry_native_proposal_objective': native_diagnostics.get('geometry_final_objective'),
            'geometry_accepted_move': accepted_move,
            'geometry_bounded_trial_objectives': trial_values,
            'geometry_reference_used': False,
        }
        return history
    except BaseException:
        restore_original()
        raise
    finally:
        geometry.zero_grad(set_to_none=True)
        geometry.rotation.requires_grad_(original_flags[0])
        geometry.shift.requires_grad_(original_flags[1])
