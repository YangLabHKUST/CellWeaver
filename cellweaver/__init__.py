"""CellWeaver public API, organized by the data-to-results workflow."""

from .version import __version__
from .preprocessing import (
    CellWeaverData, ReferenceData, cell_count_pi_prior, construct_mapping,
    prepare_data, prepare_reference,
)
from .inference import (
    AlignmentConfig, FitConfig, GaussianHierarchyConfig, HalfNormalInferenceConfig,
    fit, fit_model,
)
from .results import (AlignmentResult, CellWeaverResult, FitState,
                      evaluate_elbo, predict_cells, summarize_posterior)
from ._spatial import SpatialMapping, build_spatial_mapping
from .model import HurdleGammaState
from ._initialization import fit_ordered_two_gamma, initialize_ordered_two_gamma
from .utils import uncertainty_score

__all__ = [
    "CellWeaverData", "FitConfig", "AlignmentConfig", "CellWeaverResult", "AlignmentResult",
    "fit", "predict_cells", "FitState", "fit_model", "evaluate_elbo", "summarize_posterior",
    "ReferenceData", "prepare_reference", "prepare_data", "construct_mapping",
    "SpatialMapping", "build_spatial_mapping",
    "GaussianHierarchyConfig", "HalfNormalInferenceConfig", "HurdleGammaState",
    "fit_ordered_two_gamma", "initialize_ordered_two_gamma", "cell_count_pi_prior",
    "uncertainty_score",
]
