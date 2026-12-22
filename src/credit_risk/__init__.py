"""Core library for the Home Credit default risk ensemble and validation gate."""

from credit_risk.audit import (
    AlgebraicLeakReport,
    TargetLeakReport,
    audit_dashboard_contracts,
    detect_algebraic_ext_leak,
    detect_target_leak,
)
from credit_risk.blend import (
    SubmissionSummary,
    blend_logits,
    load_weights,
    rank_normalise,
    validate_submission,
    write_submission,
)
from credit_risk.features import (
    add_extended_features,
    add_out_of_fold_person_priors,
    build_base_features,
    build_person_key,
    safe_concat_columns,
)
from credit_risk.gate import (
    DEFAULT_BASELINE_AUC,
    DEFAULT_KEEP_THRESHOLD,
    GateDecision,
    evaluate_candidate,
    evaluate_honest_gate,
    fit_coordinate_weights,
    to_logit,
)

__all__ = [
    "AlgebraicLeakReport",
    "DEFAULT_BASELINE_AUC",
    "DEFAULT_KEEP_THRESHOLD",
    "GateDecision",
    "SubmissionSummary",
    "TargetLeakReport",
    "add_extended_features",
    "add_out_of_fold_person_priors",
    "audit_dashboard_contracts",
    "blend_logits",
    "build_base_features",
    "build_person_key",
    "detect_algebraic_ext_leak",
    "detect_target_leak",
    "evaluate_candidate",
    "evaluate_honest_gate",
    "fit_coordinate_weights",
    "load_weights",
    "rank_normalise",
    "safe_concat_columns",
    "to_logit",
    "validate_submission",
    "write_submission",
]
