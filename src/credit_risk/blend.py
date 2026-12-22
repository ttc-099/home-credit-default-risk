"""Logit-space ensemble blending, rank normalisation and submission verification."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata

EXPECTED_SUBMISSION_ROWS = 61_500


@dataclass(frozen=True)
class SubmissionSummary:
    """Verification summary for a competition submission CSV."""

    path: Path
    row_count: int
    min_score: float
    max_score: float
    mean_score: float
    unique_ids: int


def load_weights(path: str | Path) -> dict[str, float]:
    """Load and validate a non-negative ensemble weight mapping from JSON."""
    weight_path = Path(path)
    raw = json.loads(weight_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Weights JSON must be a non-empty object mapping member names to floats.")

    weights: dict[str, float] = {}
    for name, value in raw.items():
        num = float(value)
        if not np.isfinite(num) or num < 0.0:
            raise ValueError(f"Weight for {name} must be finite and non-negative.")
        weights[str(name)] = num

    total = sum(weights.values())
    if total <= 0.0:
        raise ValueError("At least one member weight must be strictly positive.")
    return weights


def blend_logits(
    member_logits: dict[str, ArrayLike],
    weights: dict[str, float],
) -> NDArray[np.float64]:
    """Compute the normalised weighted sum across named member logit arrays."""
    active = {name: weight for name, weight in weights.items() if weight > 0.0}
    if not active:
        raise ValueError("No positive weights supplied for blending.")

    missing = [name for name in active if name not in member_logits]
    if missing:
        raise KeyError(f"Missing logit predictions for active members {missing}.")

    first = np.asarray(member_logits[next(iter(active))], dtype=np.float64).reshape(-1)
    blended = np.zeros_like(first, dtype=np.float64)
    weight_sum = sum(active.values())

    for name, weight in active.items():
        vec = np.asarray(member_logits[name], dtype=np.float64).reshape(-1)
        if vec.shape != first.shape:
            raise ValueError(
                f"Member {name} length {vec.shape[0]} does not match {first.shape[0]}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Member {name} contains non-finite values.")
        blended += (weight / weight_sum) * vec

    return blended


def rank_normalise(scores: ArrayLike) -> NDArray[np.float64]:
    """Map scores monotonically into (0, 1] using average-tie percentile ranks."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot rank-normalise an empty array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Scores must contain only finite values.")
    return np.asarray(rankdata(arr, method="average") / arr.size, dtype=np.float64)


def write_submission(
    ids: ArrayLike,
    scores: ArrayLike,
    output_path: str | Path,
    *,
    apply_rank: bool = True,
) -> Path:
    """Write a formatted SK_ID_CURR,TARGET submission CSV."""
    id_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    score_arr = (
        rank_normalise(scores) if apply_rank else np.asarray(scores, dtype=np.float64).reshape(-1)
    )
    if id_arr.shape != score_arr.shape:
        raise ValueError("ID and score arrays must have identical lengths.")
    if np.any((score_arr < 0.0) | (score_arr > 1.0)):
        raise ValueError("Submission scores must lie within [0, 1].")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["SK_ID_CURR", "TARGET"])
        for row_id, score in zip(id_arr, score_arr, strict=True):
            writer.writerow([int(row_id), f"{float(score):.6f}"])
    return out


def validate_submission(
    path: str | Path,
    *,
    expected_rows: int = EXPECTED_SUBMISSION_ROWS,
    expected_ids: ArrayLike | None = None,
) -> SubmissionSummary:
    """Verify header, row count, ID integrity and finite [0, 1] score bounds."""
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{csv_path} is empty.") from exc

        if header != ["SK_ID_CURR", "TARGET"]:
            raise ValueError(f"Unexpected header {header} in {csv_path}.")

        ids: list[int] = []
        scores: list[float] = []
        for line_no, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Malformed row at line {line_no} in {csv_path}.")
            row_id = int(row[0])
            score = float(row[1])
            if not np.isfinite(score) or score < 0.0 or score > 1.0:
                raise ValueError(f"Invalid score {score} at line {line_no} in {csv_path}.")
            ids.append(row_id)
            scores.append(score)

    if len(ids) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows in {csv_path}, found {len(ids)}.")

    unique_ids = len(set(ids))
    if unique_ids != len(ids):
        raise ValueError(f"Duplicate SK_ID_CURR values detected in {csv_path}.")

    if expected_ids is not None:
        exp = [int(v) for v in np.asarray(expected_ids).reshape(-1)]
        if ids != exp:
            raise ValueError(f"SK_ID_CURR ordering in {csv_path} does not match expected IDs.")

    score_arr = np.asarray(scores, dtype=np.float64)
    if float(score_arr.std()) <= 0.0:
        raise ValueError(f"Submission {csv_path} has degenerate constant predictions.")

    return SubmissionSummary(
        path=csv_path,
        row_count=len(ids),
        min_score=float(score_arr.min()),
        max_score=float(score_arr.max()),
        mean_score=float(score_arr.mean()),
        unique_ids=unique_ids,
    )
