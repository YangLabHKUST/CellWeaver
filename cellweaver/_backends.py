"""Backend selection and optional CUDA-graph execution.

Pyro model/guide and ELBO construction live in inference. This module checks
CUDA eligibility and manages graph capture/replay. Triton RNA kernels stay
in _cuda_rna and load only when the CUDA backend is selected or initialized.
"""
import pyro
import torch
from torch.distributions import kl_divergence

from .model import protein_log_likelihood


# Select and manage the per-fit backend without loading Triton on CPU.

def _graph_unavailable(data, state, weights, plan, batch_size, chunk_size,
                       rna_chunk_size, num_particles, custom_weights):
    if data.device.type != "cuda" or not torch.version.cuda:
        return "requires an NVIDIA CUDA device"
    if plan is None or not plan["phases"]:
        return "requires the rna_then_joint or protein_only schedule"
    if state.model.protein_likelihood != "hurdle_gamma":
        return "requires the hurdle_gamma protein likelihood"
    if custom_weights or not weights.supports_full_mixture:
        return "requires a fixed annotation mapping (prepare outside weights in advance)"
    if num_particles != 1 or (batch_size is not None and batch_size < data.num_cells):
        return "requires one particle and a full cell batch"
    if rna_chunk_size is not None or (chunk_size is not None and chunk_size < data.num_cells):
        return "requires unchunked RNA and protein likelihoods"
    protein_only = state.model.observation_mode == "protein_only"
    if data.dtype != torch.float32 or (not protein_only and not torch.is_tensor(data.y)):
        return "requires dense float32 observations"
    tensors = (data.x, data.marker_mask) if protein_only else (data.y, data.xi, data.exposure, data.x, data.marker_mask)
    if any(t.requires_grad or t.is_inference() for t in tensors):
        return "requires fixed, versioned input tensors"
    if torch.cuda.get_device_capability(data.device)[0] < 8:
        return "requires NVIDIA compute capability 8.0 or newer"
    if not protein_only:
        try:
            from . import _cuda_rna  # Load the optional Triton CUDA implementation only here.
        except (ImportError, OSError) as exc:
            return f"the Triton CUDA implementation could not be loaded ({exc})"
    return None


def select_training_backend(requested, **settings):
    if requested not in ("auto", "pyro", "eager", "cuda_graph"):
        raise ValueError("training_backend must be 'auto', 'pyro', 'eager' or 'cuda_graph'")
    if requested in ("pyro", "eager"):
        return "pyro"
    reason = _graph_unavailable(**settings)
    if reason and requested == "cuda_graph":
        raise ValueError(f"training_backend='cuda_graph' {reason}")
    return "pyro" if reason else "cuda_graph"


class GraphTraining:
    """Own the current capture and share only fixed RNA data across phases."""
    def __init__(self):
        self.capture = None
        self.rna = None
        self.input_key = None

    def step(self, data, state, weights, optimizer, parameters, phase, grad_clip=10.):
        # Input observations can change between steps.
        # Recapture before replay so cached values and pointers stay current.
        protein_only = state.model.observation_mode == "protein_only"
        tensors = (data.x, data.marker_mask) if protein_only else (data.y, data.xi, data.exposure, data.x, data.marker_mask)
        key = tuple((id(t), t._version, t.data_ptr()) for t in tensors)
        if self.input_key != key:
            self.capture = None
            self.rna = None
            if not protein_only:
                from ._cuda_rna import make_fused_rna
                self.rna = make_fused_rna(data)
            self.input_key = key
        if self.capture is None:
            self.capture = CUDAGraphStep(data, state, weights, optimizer, parameters,
                                         phase, self.rna, grad_clip=grad_clip)
        return self.capture.step()


# Full-batch, single-particle CUDA graph capture and replay.

class CUDAGraphStep:
    """Capture the ELBO and its scaled backward pass; perform Adam on each replay.

    A fit owns one instance per phase. Its inputs, parameters and EB buffers
    have stable storage throughout that phase. The optimizer writes updated
    parameters in place, as does the EB update for its prior buffers.
    """

    def __init__(self, data, state, weights, optimizer, parameters, phase,
                 fused_rna, grad_clip=10.):
        self._grad_clip = grad_clip
        self._data = data
        self._state = state
        self._weights = weights
        self._optimizer = optimizer
        self._parameters = tuple(parameters)
        self._phase = phase
        # The graph input version/identity guard in GraphTraining rebuilds this
        # cache whenever x changes. No trainable quantity or RNG draw is cached.
        self._protein_observations = None
        if phase != "rna":
            from .model import _fixed_protein_observations
            self._protein_observations = _fixed_protein_observations(data.x)
        # Own the fused kernel's fixed input tensors for the lifetime of the graph.
        self._fused_rna = fused_rna
        self._n_observations = data.x.numel() if state.model.observation_mode == "protein_only" else data.y.numel() + data.x.numel()
        with torch.cuda.device(data.device), torch.random.fork_rng(devices=[data.device.index]):
            self._marker_positions = data.marker_mask.flatten().nonzero().flatten()
            # Distribution checks can synchronize the GPU during capture.
            # Replay needs no Python-side changes to validation settings.
            # Pyro also changes Torch's default, which may differ from Pyro's.
            torch_validation = torch.distributions.Distribution._validate_args
            try:
                with pyro.validation_enabled(False):
                    self._capture()
            finally:
                torch.distributions.Distribution.set_default_validate_args(torch_validation)

    def _loss(self):
        model = self._state.model
        guide, priors = model.distributions(), model.priors()
        # Keep the same reparameterized draw order as the Pyro guide, even
        # when some sites have zero weight or are frozen in this phase.
        sample = {name: distribution.rsample() for name, distribution in guide.items()}
        model.expand_hurdle(sample)
        loss = self._data.x.new_zeros((), dtype=torch.float64)
        for name, distribution in guide.items():
            if self._phase != "rna" or name in ("pi", "alpha", "gamma"):
                kl = kl_divergence(distribution, priors[name]).sum(dtype=torch.float64)
                loss = loss + kl
        if self._phase != "protein" and model.observation_mode != "protein_only":
            loss = loss - self._fused_rna(sample)
        if self._phase != "rna":
            # The marker locations are fixed; index_copy has a fixed-shape
            # backward, whereas masked_scatter's backward selects by a mask.
            mask = self._data.marker_mask
            increment = sample["b"].new_zeros(mask.numel()).index_copy(
                0, self._marker_positions, sample["delta"])
            mu = sample["b"].unsqueeze(0) + increment.view_as(mask)
            protein = protein_log_likelihood(self._data, sample, self._weights, mu=mu,
                                              integrate_log_F=True,
                                              observation_constants=self._protein_observations)
            loss = loss - protein
        return loss

    def _capture(self):
        device = self._data.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            # Load kernels and initialize CUDA libraries before capture. No
            # optimizer or EB updates are made during setup.
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._optimizer.zero_grad(set_to_none=True)
                    (self._loss() / self._n_observations).backward()
            stream.synchronize()
            # Starting with grad=None records writes into persistent grad
            # buffers. Replays overwrite these buffers on successive steps.
            self._optimizer.zero_grad(set_to_none=True)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                loss = self._loss()
                (loss / self._n_observations).backward()
            self._recorded_loss = loss.detach()
        except Exception:
            self._optimizer.zero_grad(set_to_none=True)
            raise

    def step(self):
        self._graph.replay()
        loss = self._recorded_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Nonfinite ELBO at update {self._state.steps}; check input scale or reduce lr")
        torch.nn.utils.clip_grad_norm_(self._parameters, max_norm=self._grad_clip, error_if_nonfinite=True)
        self._optimizer.step()
        return float(loss)


def alignment_sdpa(data, config):
    """Select native efficient attention once per fit, before any large allocations."""
    if config.spatial_backend == "torch":
        return False
    required = config.spatial_backend in ("sdpa", "qkv")
    compatible = (config.neighbors is None and data.num_types <= 128
                  and data.device.type == "cuda" and torch.version.cuda
                  and all(t.dtype == torch.float32 for t in
                          (data.cell_xy, data.spot_xy, data.x, data.y)))
    if not compatible:
        if required:
            raise ValueError("sdpa requires full FP32 Gaussian weights on CUDA and at most 128 types")
        return False

    # Test the installed PyTorch build, including backward for unequal Q/V
    # widths. No posterior draws or training RNG are consumed by this probe.
    from ._spatial import gaussian_attention
    try:
        with torch.enable_grad():
            coords = data.cell_xy.new_zeros((4, 2), requires_grad=True)
            values = coords.new_zeros((4, data.num_types), requires_grad=True)
            out = gaussian_attention(coords, coords, values, 1.)
            torch.autograd.grad(out.sum(), (coords, values))
        width = data.num_types * config.evaluation_draws
        if config.coarse_steps == 0 and data.num_types < width <= 128:
            with torch.no_grad():
                gaussian_attention(coords, coords, coords.new_zeros((4, width)), 1.)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError, AttributeError) as exc:
        if required:
            raise RuntimeError("PyTorch efficient SDPA unavailable for alignment") from exc
        return False
    return True
