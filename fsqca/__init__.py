"""A compact, tested implementation of fuzzy-set Qualitative Comparative Analysis (fsQCA)."""

from .calibration import calibrate, calibrate_frame, quantile_anchors
from .minimize import minimize, prime_implicants
from .necessity import necessity_table
from .pipeline import run_pipeline
from .sets import Term, f_and, f_or, negate
from .sufficiency import SufficiencyResult, analyze_sufficiency, solution_metrics
from .truth_table import build_truth_table, suggest_incl_cut

__all__ = [
    "SufficiencyResult",
    "Term",
    "analyze_sufficiency",
    "build_truth_table",
    "calibrate",
    "calibrate_frame",
    "f_and",
    "f_or",
    "minimize",
    "necessity_table",
    "negate",
    "prime_implicants",
    "quantile_anchors",
    "run_pipeline",
    "solution_metrics",
    "suggest_incl_cut",
]
