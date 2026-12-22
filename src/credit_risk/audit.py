"""Leakage detectors and data-contract validators for dashboard JSON artefacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class TargetLeakReport:
    """Result of scanning a candidate feature or prediction vector for target leakage."""

    feature_name: str
    roc_auc: float
    flagged: bool


@dataclass(frozen=True)
class AlgebraicLeakReport:
    """Result of checking whether a product feature lets one external score be inverted."""

    target_column: str
    product_column: str
    max_abs_error: float
    correlation: float
    flagged: bool


def detect_target_leak(
    values: ArrayLike,
    y_true: ArrayLike,
    *,
    feature_name: str,
    auc_threshold: float = 0.99,
) -> TargetLeakReport:
    """Flag features or predictions whose univariate ROC-AUC signals target leakage."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)
    valid = np.isfinite(arr)
    if valid.sum() < 2 or len(np.unique(targets[valid])) < 2:
        raise ValueError(f"Insufficient valid samples to evaluate {feature_name}.")

    raw_auc = float(roc_auc_score(targets[valid], arr[valid]))
    symmetric_auc = max(raw_auc, 1.0 - raw_auc)
    return TargetLeakReport(
        feature_name=feature_name,
        roc_auc=symmetric_auc,
        flagged=symmetric_auc >= auc_threshold,
    )


def detect_algebraic_ext_leak(
    frame: pd.DataFrame,
    *,
    target_column: str = "EXT_SOURCE_1",
    other_columns: tuple[str, str] = ("EXT_SOURCE_2", "EXT_SOURCE_3"),
    product_column: str = "ext_prod",
    corr_threshold: float = 0.999,
) -> AlgebraicLeakReport:
    """Check whether a product feature allows exact algebraic recovery of target_column."""
    required = [target_column, *other_columns, product_column]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"Missing columns required for algebraic leak check {missing}.")

    sub = frame[required].dropna()
    denom = sub[other_columns[0]] * sub[other_columns[1]]
    nonzero = denom.abs() > 1e-9
    sub = sub.loc[nonzero]
    denom = denom.loc[nonzero]
    if len(sub) < 5:
        raise ValueError("Not enough non-null rows to check algebraic external-score recovery.")

    recovered = sub[product_column] / denom
    actual = sub[target_column]
    max_err = float((recovered - actual).abs().max())
    corr = float(np.corrcoef(recovered.to_numpy(), actual.to_numpy())[0, 1])
    return AlgebraicLeakReport(
        target_column=target_column,
        product_column=product_column,
        max_abs_error=max_err,
        correlation=corr,
        flagged=corr >= corr_threshold,
    )


def audit_dashboard_contracts(data_json_path: str | Path, stats_json_path: str | Path) -> None:
    """Validate structural and numerical invariants shared by data.json and stats.json."""
    data = json.loads(Path(data_json_path).read_text(encoding="utf-8"))
    stats = json.loads(Path(stats_json_path).read_text(encoding="utf-8"))

    if data["headline"]["generated_utc"] != stats["generated_utc"]:
        raise ValueError("Timestamp mismatch between data.json and assets/stats.json.")

    if len(data["experiments"]) != data["n_experiments"]:
        raise ValueError("data.json n_experiments disagrees with experiments list length.")

    keep_count = sum(1 for row in data["experiments"] if row["verdict"] == "KEEP")
    drop_count = sum(1 for row in data["experiments"] if row["verdict"].lower() == "drop")
    if keep_count != data["n_keep"] or drop_count != data["n_drop"]:
        raise ValueError("data.json verdict counts disagree with experiment rows.")

    for wave in data["waves"]:
        rows = [row for row in data["experiments"] if row["wave"] == wave["wave"]]
        if len(rows) != wave["n"]:
            raise ValueError(f"Wave {wave['wave']} count mismatch in data.json.")
        matching_top = [row for row in rows if row["honest"] == wave["best"]]
        if not matching_top or wave["best_name"] not in [row["name"] for row in matching_top]:
            raise ValueError(f"Wave {wave['wave']} best_name does not match its top recorded row.")

    clients = stats["portfolio"]["clients"]
    for seg_key in ("age_band", "income_band", "education", "contract", "family"):
        total = sum(stats["segments"][seg_key]["n"])
        if total != clients:
            raise ValueError(f"Segment {seg_key} counts sum to {total}, expected {clients}.")

    cutoffs = sorted(stats["cutoffs"], key=lambda row: row["approve"])
    for prev, curr in zip(cutoffs, cutoffs[1:], strict=False):
        if curr["default_among_approved"] < prev["default_among_approved"] - 1e-9:
            raise ValueError("Approval cutoff default rates are not monotone.")
