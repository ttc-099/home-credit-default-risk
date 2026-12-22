"""Honest 2-fold out-of-fold validation gate for ensemble candidate selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DEFAULT_BASELINE_AUC = 0.77329
DEFAULT_KEEP_THRESHOLD = 0.0002
DEFAULT_STEP_GRID = (0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1)


@dataclass(frozen=True)
class GateDecision:
    """Outcome of judging one candidate column against a fixed baseline matrix."""

    candidate_name: str
    solo_auc: float
    baseline_auc: float
    honest_auc: float
    delta: float
    verdict: str
    candidate_weight: float


def to_logit(probabilities: ArrayLike, eps: float = 1e-6) -> NDArray[np.float64]:
    """Convert probabilities in [0, 1] into clipped log-odds."""
    arr = np.asarray(probabilities, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must contain only finite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("Probabilities must lie within [0, 1] before logit conversion.")
    return np.asarray(logit(np.clip(arr, eps, 1.0 - eps)), dtype=np.float64)


def _ensure_logit_space(values: NDArray[np.float64], name: str) -> None:
    """Reject raw probability vectors accidentally passed into a logit matrix."""
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values.")
    if values.size >= 50 and float(values.min()) >= 0.0 and float(values.max()) <= 1.0:
        raise ValueError(
            f"{name} appears to be in [0, 1] probability space instead of logit space. "
            "Convert predictions with to_logit() before calling the gate."
        )


def fit_coordinate_weights(
    matrix: NDArray[np.float64],
    y_true: NDArray[np.int64],
    *,
    rounds: int = 5,
    step_grid: tuple[float, ...] = DEFAULT_STEP_GRID,
    max_weight_last: float | None = None,
) -> NDArray[np.float64]:
    """Fit non-negative simplex weights maximising ROC-AUC via coordinate search."""
    if matrix.ndim != 2 or matrix.shape[0] != len(y_true):
        raise ValueError("Matrix must be 2D with row count matching y_true.")
    n_members = matrix.shape[1]
    if n_members == 0:
        raise ValueError("Matrix must have at least one member column.")

    weights = np.full(n_members, 1.0 / n_members, dtype=np.float64)
    if max_weight_last is not None and weights[-1] > max_weight_last and n_members > 1:
        weights[-1] = max_weight_last
        weights[:-1] = (1.0 - max_weight_last) / (n_members - 1)

    best_auc = float(roc_auc_score(y_true, matrix @ weights))
    for _ in range(rounds):
        improved = False
        for col in range(n_members):
            for step in step_grid:
                trial = weights.copy()
                trial[col] = max(0.0, trial[col] + step)
                total = float(trial.sum())
                if total <= 0.0:
                    continue
                trial /= total
                if max_weight_last is not None and trial[-1] > max_weight_last:
                    continue
                score = float(roc_auc_score(y_true, matrix @ trial))
                if score > best_auc + 1e-12:
                    best_auc = score
                    weights = trial
                    improved = True
        if not improved:
            break
    return weights


def evaluate_honest_gate(
    matrix: NDArray[np.float64],
    y_true: NDArray[np.int64],
    *,
    random_state: int = 0,
    max_weight_last: float | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Score a logit matrix with 2-fold out-of-fold weight refits."""
    arr = np.asarray(matrix, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != len(targets):
        raise ValueError("Matrix row count must match target length.")

    oof_blend = np.zeros(len(targets), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=random_state)
    for train_idx, valid_idx in splitter.split(arr, targets):
        fold_weights = fit_coordinate_weights(
            arr[train_idx],
            targets[train_idx],
            max_weight_last=max_weight_last,
        )
        oof_blend[valid_idx] = arr[valid_idx] @ fold_weights

    honest_auc = float(roc_auc_score(targets, oof_blend))
    full_weights = fit_coordinate_weights(arr, targets, max_weight_last=max_weight_last)
    return honest_auc, full_weights


def evaluate_candidate(
    baseline_matrix: NDArray[np.float64],
    candidate_logits: ArrayLike,
    y_true: ArrayLike,
    *,
    candidate_name: str,
    expected_baseline_auc: float | None = None,
    baseline_tolerance: float = 1e-4,
    keep_threshold: float = DEFAULT_KEEP_THRESHOLD,
    leak_threshold: float = 0.995,
    max_candidate_weight: float | None = None,
    random_state: int = 0,
) -> GateDecision:
    """Append one logit-space candidate to the baseline matrix and issue a verdict."""
    base = np.asarray(baseline_matrix, dtype=np.float64)
    cand = np.asarray(candidate_logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)

    if base.ndim != 2 or base.shape[0] != len(targets) or cand.shape[0] != len(targets):
        raise ValueError(
            "Baseline matrix, candidate logits and targets must have matching lengths."
        )

    _ensure_logit_space(base, "baseline_matrix")
    _ensure_logit_space(cand, candidate_name)

    baseline_auc, _ = evaluate_honest_gate(base, targets, random_state=random_state)
    if expected_baseline_auc is not None:
        if abs(baseline_auc - expected_baseline_auc) > baseline_tolerance:
            raise AssertionError(
                f"Baseline guard failed with {baseline_auc:.5f} vs expected "
                f"{expected_baseline_auc:.5f} (tolerance {baseline_tolerance:.5f})."
            )

    solo_auc = float(roc_auc_score(targets, cand))
    extended = np.column_stack([base, cand])
    honest_auc, full_weights = evaluate_honest_gate(
        extended,
        targets,
        random_state=random_state,
        max_weight_last=max_candidate_weight,
    )
    delta = honest_auc - baseline_auc

    if solo_auc >= leak_threshold or honest_auc >= leak_threshold:
        verdict = "LEAK"
    elif delta > keep_threshold:
        verdict = "KEEP"
    else:
        verdict = "drop"

    return GateDecision(
        candidate_name=candidate_name,
        solo_auc=solo_auc,
        baseline_auc=baseline_auc,
        honest_auc=honest_auc,
        delta=delta,
        verdict=verdict,
        candidate_weight=float(full_weights[-1]),
    )
