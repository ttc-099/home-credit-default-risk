"""Unit and repository-contract tests for leakage detectors and dashboard JSON."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.audit import (
    audit_dashboard_contracts,
    detect_algebraic_ext_leak,
    detect_target_leak,
)
from credit_risk.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_detect_target_leak_flags_label_copy_and_passes_normal_feature() -> None:
    rng = np.random.default_rng(123)
    y = rng.binomial(1, 0.08, size=1000)

    leaked = detect_target_leak(y.astype(float), y, feature_name="label_spread")
    assert leaked.flagged is True
    assert leaked.roc_auc == 1.0

    benign = detect_target_leak(rng.normal(size=1000), y, feature_name="normal_feature")
    assert benign.flagged is False
    assert benign.roc_auc < 0.65


def test_detect_algebraic_ext_leak_flags_exact_product_inversion() -> None:
    rng = np.random.default_rng(99)
    e1 = rng.uniform(0.1, 0.9, size=200)
    e2 = rng.uniform(0.1, 0.9, size=200)
    e3 = rng.uniform(0.1, 0.9, size=200)

    leaky_df = pd.DataFrame(
        {
            "EXT_SOURCE_1": e1,
            "EXT_SOURCE_2": e2,
            "EXT_SOURCE_3": e3,
            "ext_prod": e1 * e2 * e3,
        }
    )
    report = detect_algebraic_ext_leak(leaky_df)
    assert report.flagged is True
    assert report.correlation > 0.999999
    assert report.max_abs_error < 1e-12


def test_dashboard_json_contracts_and_cli_verify_repo() -> None:
    audit_dashboard_contracts(REPO_ROOT / "data.json", REPO_ROOT / "assets" / "stats.json")
    assert cli_main(["verify-repo", "--root", str(REPO_ROOT)]) == 0
