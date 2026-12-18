"""Pose-independent parts of the frozen Hurdle-Gamma alignment objective."""
import torch

from .model import rna_log_likelihood, reconstruct_mu, _sample_hurdle_scores
from .utils import _rng_scope


class FrozenScores:
    @torch.no_grad()
    def __init__(self, data, state, seed, draws, rna_chunk_size):
        state.validate(data)
        if rna_chunk_size is None:
            rna_chunk_size = state.metadata.get("rna_chunk_size")
        self.draws = draws
        self.constant = -state.model.kl().double()
        values, scores = [], []
        with _rng_scope(data.device, seed):
            for _ in range(draws):
                sample = state.model.sample()
                values.append(sample["pi"])
                self.constant += rna_log_likelihood(
                    data, sample, chunk_size=rna_chunk_size) / draws
                mu = reconstruct_mu(sample["b"], sample["delta"], data.marker_mask)
                parts = []
                for x in data.x.split(8192):
                    score, common = _sample_hurdle_scores(
                        x, mu, sample, data.marker_mask, with_common=True, integrate_log_F=True)
                    self.constant += common.sum(dtype=torch.float64) / draws
                    parts.append(score)
                scores.append(torch.cat(parts))
        self.values = torch.cat(values, dim=1)
        self.scores = torch.stack(scores, dim=1)

    @torch.no_grad()
    def score(self, geometry):
        # Only the spatial operator is shared. Each draw retains its own
        # likelihood, including the nonlinear reduction over cell types.
        mixture = geometry(self.values).view_as(self.scores)
        log_mix = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
        total = torch.logsumexp(log_mix + self.scores, dim=2).sum(dtype=torch.float64)
        return float(self.constant + total / self.draws)
