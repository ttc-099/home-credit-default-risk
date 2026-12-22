"""Unit and artefact tests for ensemble blending and submission verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from credit_risk.blend import (
    EXPECTED_SUBMISSION_ROWS,
    blend_logits,
    load_weights,
    rank_normalise,
    validate_submission,
    write_submission,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_blend_logits_normalises_active_weights() -> None:
    members = {
        "m1": np.array([1.0, 2.0, 3.0]),
        "m2": np.array([3.0, 2.0, 1.0]),
        "zero_member": np.array([999.0, 999.0, 999.0]),
    }
    weights = {"m1": 0.25, "m2": 0.75, "zero_member": 0.0}
    blended = blend_logits(members, weights)
    np.testing.assert_allclose(blended, [2.5, 2.0, 1.5])


def test_write_and_validate_submission_round_trip(tmp_path: Path) -> None:
    ids = np.array([100001, 100002, 100003, 100004])
    raw_logits = np.array([-3.0, -1.0, 0.5, 2.0])
    out = write_submission(ids, raw_logits, tmp_path / "sub.csv", apply_rank=True)

    summary = validate_submission(out, expected_rows=4, expected_ids=ids)
    assert summary.row_count == 4
    assert summary.unique_ids == 4
    assert summary.min_score == pytest.approx(0.25)
    assert summary.max_score == pytest.approx(1.0)


def test_rank_normalise_preserves_monotonicity() -> None:
    ranks = rank_normalise([-4.0, -1.0, 0.2, 3.5])
    assert np.all(np.diff(ranks) > 0.0)
    assert ranks[0] == pytest.approx(0.25)
    assert ranks[-1] == pytest.approx(1.0)


def test_shipped_v13_weights_and_submissions_pass_verification() -> None:
    weights = load_weights(REPO_ROOT / "v13_weights.json")
    assert len(weights) == 13
    active = [k for k, v in weights.items() if v > 0.0]
    assert len(active) == 7
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)

    locked = validate_submission(
        REPO_ROOT / "ship" / "p27_tri30refit3.csv",
        expected_rows=EXPECTED_SUBMISSION_ROWS,
    )
    baseline = validate_submission(
        REPO_ROOT / "baseline" / "submission_v13.csv",
        expected_rows=EXPECTED_SUBMISSION_ROWS,
    )
    assert locked.unique_ids == EXPECTED_SUBMISSION_ROWS
    assert baseline.unique_ids == EXPECTED_SUBMISSION_ROWS
