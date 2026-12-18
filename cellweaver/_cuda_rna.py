"""Dense Poisson likelihood for the optional CUDA Graph training backend.

Import this module only when setting up the fused backend. Regular CellWeaver fits
do not need Triton. Each tile uses FP64 for the forward value and derivatives.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _poisson_tiles(mixture, counts, alpha, gamma, log_exposure,
                   mixture_grad, spot_sums, gene_sums, log_probs,
                   spots: tl.constexpr, genes: tl.constexpr,
                   spot_block: tl.constexpr, gene_block: tl.constexpr):
    n_spot_blocks = tl.cdiv(spots, spot_block)
    n_gene_blocks = tl.cdiv(genes, gene_block)
    tile = tl.program_id(0)
    spot_tile = (tile % n_spot_blocks).to(tl.int64)
    gene_tile = (tile // n_spot_blocks).to(tl.int64)
    row = spot_tile * spot_block + tl.arange(0, spot_block)
    col = gene_tile * gene_block + tl.arange(0, gene_block)
    offset = row[:, None] * genes + col[None, :]
    valid = (row[:, None] < spots) & (col[None, :] < genes)

    m = tl.load(mixture + offset, valid, other=1.0)
    y = tl.load(counts + offset, valid, other=0.0)
    spot_effect = tl.load(alpha + row, row < spots, other=0.0).to(tl.float64)
    gene_effect = tl.load(gamma + col, col < genes, other=0.0).to(tl.float64)
    exposure_effect = tl.load(log_exposure + row, row < spots, other=0.0)
    log_rate = libdevice.log(m) + spot_effect[:, None] + gene_effect[None, :] + exposure_effect[:, None]
    rate = libdevice.exp(log_rate)
    log_prob = tl.where(valid, y * log_rate - rate, 0.0)
    residual = tl.where(valid, y - rate, 0.0)

    # dL/d(log rate) = y - rate. Sum spot/gene gradients with no atomics.
    tl.store(mixture_grad + offset, residual / m, valid)
    tl.store(spot_sums + row * n_gene_blocks + gene_tile, tl.sum(residual, 1), row < spots)
    tl.store(gene_sums + spot_tile * genes + col, tl.sum(residual, 0), col < genes)
    tl.store(log_probs + spot_tile * n_gene_blocks + gene_tile, tl.sum(tl.sum(log_prob, 1), 0))


class _DensePoisson(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pi, alpha, gamma, xi, counts, log_exposure, log_factorial_sum):
        mixture = pi.double() @ xi
        spots, genes = mixture.shape
        spot_block, gene_block = 8, 64
        n_spot_blocks = triton.cdiv(spots, spot_block)
        n_gene_blocks = triton.cdiv(genes, gene_block)
        mixture_grad = torch.empty_like(mixture)
        spot_sums = mixture.new_empty((spots, n_gene_blocks))
        gene_sums = mixture.new_empty((n_spot_blocks, genes))
        log_probs = mixture.new_empty((n_spot_blocks, n_gene_blocks))

        # Triton launches on the current device. This also permits a fit on
        # cuda:1 in a notebook whose current default device is cuda:0.
        with torch.cuda.device(mixture.device):
            _poisson_tiles[(n_spot_blocks * n_gene_blocks,)](
                mixture, counts, alpha.contiguous(), gamma.contiguous(), log_exposure,
                mixture_grad, spot_sums, gene_sums, log_probs,
                spots, genes, spot_block, gene_block, enable_fp_fusion=False)

        ctx.save_for_backward(mixture_grad, xi, spot_sums.sum(1), gene_sums.sum(0))
        ctx.input_dtypes = (pi.dtype, alpha.dtype, gamma.dtype)
        return log_probs.sum() - log_factorial_sum

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        mixture_grad, xi, spot_grad, gene_grad = ctx.saved_tensors
        pi_dtype, alpha_dtype, gamma_dtype = ctx.input_dtypes
        pi_grad = mixture_grad @ xi.T
        return ((pi_grad * grad_output).to(pi_dtype),
                (spot_grad * grad_output).to(alpha_dtype),
                (gene_grad * grad_output).to(gamma_dtype),
                None, None, None, None)


def make_fused_rna(data):
    """Bind fixed dense observations before capturing a phase's training graph."""
    counts, xi, exposure = data.y, data.xi, data.exposure
    if not (torch.is_tensor(counts) and counts.is_cuda and counts.layout == torch.strided):
        raise ValueError("Fused RNA requires dense CUDA counts")
    if any(t.requires_grad for t in (counts, xi, exposure)):
        raise ValueError("Fused RNA requires fixed counts, reference signature and exposure")

    counts64 = counts.double().contiguous()
    xi64 = xi.double()
    log_exposure = exposure.double().log().contiguous()
    log_factorial_sum = torch.lgamma(counts64 + 1).sum()

    def likelihood(sample):
        return _DensePoisson.apply(sample["pi"], sample["alpha"], sample["gamma"],
                                   xi64, counts64, log_exposure, log_factorial_sum)

    return likelihood
