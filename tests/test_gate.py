"""Unit tests for the honest 2-fold validation gate."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from credit_risk.gate import (
    evaluate_candidate,
    evaluate_honest_gate,
    fit_coordinate_weights,
    to_logit,
)


def _make_synthetic_pool(
    n_rows: int = 2000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    latent_a = rng.normal(size=n_rows)
    latent_b = rng.normal(size=n_rows)
    probs = expit(-2.2 + 0.9 * latent_a + 0.8 * latent_b)
    y = rng.binomial(1, probs).astype(np.int64)

    # Three correlated baseline models that only see latent_a
    base_cols = [-2.2 + 0.9 * latent_a + rng.normal(scale=0.35, size=n_rows) for _ in range(3)]
    baseline_matrix = np.column_stack(base_cols)
    # Candidate brings independent orthogonal signal latent_b
    strong_candidate = -2.2 + 0.9 * latent_b + rng.normal(scale=0.35, size=n_rows)
    return baseline_matrix, strong_candidate, y


def test_to_logit_clips_and_rejects_out_of_range() -> None:
    logits = to_logit([0.0, 0.5, 1.0])
    assert np.all(np.isfinite(logits))
    assert logits[0] < -10.0
    assert abs(logits[1]) < 1e-12
    assert logits[2] > 10.0

    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        to_logit([-0.1, 0.5])


def test_honest_gate_accepts_independent_signal_and_drops_noise() -> None:
    rng = np.random.default_rng(7)
    base, strong_cand, y = _make_synthetic_pool()

    keep_decision = evaluate_candidate(
        base,
        strong_cand,
        y,
        candidate_name="orthogonal_member",
        keep_threshold=0.0002,
    )
    assert keep_decision.verdict == "KEEP"
    assert keep_decision.delta > 0.01
    assert keep_decision.candidate_weight > 0.1

    noise_cand = rng.normal(loc=-2.2, scale=0.8, size=len(y))
    drop_decision = evaluate_candidate(
        base,
        noise_cand,
        y,
        candidate_name="pure_noise",
        keep_threshold=0.0002,
    )
    assert drop_decision.verdict == "drop"
    assert drop_decision.delta <= 0.0002


def test_honest_gate_rejects_probability_space_mismatch() -> None:
    base, strong_cand, y = _make_synthetic_pool()
    prob_cand = expit(strong_cand)

    with pytest.raises(ValueError, match="probability space"):
        evaluate_candidate(base, prob_cand, y, candidate_name="raw_probs")


def test_honest_gate_quarantines_target_leak() -> None:
    base, _, y = _make_synthetic_pool()
    leaked_logits = np.where(y == 1, 8.0, -8.0)

    decision = evaluate_candidate(base, leaked_logits, y, candidate_name="label_spread")
    assert decision.verdict == "LEAK"
    assert decision.solo_auc == pytest.approx(1.0)


def test_baseline_guard_catches_unexpected_drift() -> None:
    base, strong_cand, y = _make_synthetic_pool()
    true_base, _ = evaluate_honest_gate(base, y)

    # Matching expected baseline passes
    decision = evaluate_candidate(
        base,
        strong_cand,
        y,
        candidate_name="checked",
        expected_baseline_auc=true_base,
    )
    assert decision.baseline_auc == pytest.approx(true_base)

    # Drifted expected baseline fails loudly
    with pytest.raises(AssertionError, match="Baseline guard failed"):
        evaluate_candidate(
            base,
            strong_cand,
            y,
            candidate_name="drifted",
            expected_baseline_auc=true_base + 0.05,
        )


def test_capped_weight_fitting_respects_upper_bound() -> None:
    base, strong_cand, y = _make_synthetic_pool()
    extended = np.column_stack([base, strong_cand])
    weights = fit_coordinate_weights(extended, y, max_weight_last=0.10)
    assert weights[-1] <= 0.10 + 1e-12
    assert weights.sum() == pytest.approx(1.0)
