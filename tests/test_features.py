"""Unit tests for feature engineering, person keys and leakage-free priors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    DAYS_EMPLOYED_SENTINEL,
    add_extended_features,
    add_out_of_fold_person_priors,
    build_base_features,
    build_person_key,
    safe_concat_columns,
)


def _sample_raw_applications() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "DAYS_EMPLOYED": [-1200, DAYS_EMPLOYED_SENTINEL, -800, -1500],
            "DAYS_BIRTH": [-12000, -21000, -12000, -16000],
            "DAYS_REGISTRATION": [-4000, -5000, -4000, -3000],
            "DAYS_ID_PUBLISH": [-2000, -3000, -2000, -1000],
            "DAYS_LAST_PHONE_CHANGE": [-500, -600, -500, -200],
            "AMT_INCOME_TOTAL": [180000.0, 90000.0, 180000.0, 240000.0],
            "AMT_CREDIT": [540000.0, 270000.0, 360000.0, 600000.0],
            "AMT_ANNUITY": [27000.0, 15000.0, 18000.0, 30000.0],
            "AMT_GOODS_PRICE": [500000.0, np.nan, 350000.0, 600000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0, 2.0, 3.0],
            "CNT_CHILDREN": [0, 0, 0, 1],
            "REGION_POPULATION_RELATIVE": [0.02, 0.01, 0.02, 0.03],
            "REGION_RATING_CLIENT": [2, 3, 2, 1],
            "EXT_SOURCE_1": [0.6, np.nan, 0.55, 0.8],
            "EXT_SOURCE_2": [0.7, 0.4, 0.65, 0.75],
            "EXT_SOURCE_3": [0.5, 0.3, np.nan, 0.85],
            "OWN_CAR_AGE": [5.0, np.nan, 6.0, np.nan],
            "FLAG_MOBIL": [1, 1, 1, 1],
            "FLAG_EMP_PHONE": [1, 0, 1, 1],
            "FLAG_WORK_PHONE": [0, 0, 0, 1],
            "AMT_REQ_CREDIT_BUREAU_HOUR": [0.0, 0.0, 0.0, 0.0],
            "AMT_REQ_CREDIT_BUREAU_MON": [0.0, 1.0, 0.0, 2.0],
            "AMT_REQ_CREDIT_BUREAU_QRT": [0.0, 0.0, 1.0, 0.0],
            "AMT_REQ_CREDIT_BUREAU_YEAR": [1.0, 2.0, 0.0, 3.0],
            "NAME_CONTRACT_TYPE": ["Cash loans", "Cash loans", "Cash loans", "Revolving loans"],
            "CODE_GENDER": ["F", "M", "F", "M"],
            "NAME_INCOME_TYPE": ["Working", "Pensioner", "Working", "Commercial associate"],
            "NAME_EDUCATION_TYPE": [
                "Higher education",
                "Secondary",
                "Higher education",
                "Higher education",
            ],
            "NAME_FAMILY_STATUS": ["Married", "Single", "Married", "Married"],
            "NAME_HOUSING_TYPE": ["House", "House", "House", "House"],
            "OCCUPATION_TYPE": ["Core staff", "Unknown", "Core staff", "Managers"],
            "ORGANIZATION_TYPE": ["Business", "XNA", "Business", "Tech"],
        }
    )


def test_base_and_extended_features_handle_sentinels_and_missing_values() -> None:
    raw = _sample_raw_applications()
    base = build_base_features(raw)

    assert base.loc[1, "days_employed_flag"] == 1
    assert pd.isna(base.loc[1, "days_employed"])
    assert base.loc[0, "days_employed_flag"] == 0
    assert base.loc[0, "days_employed"] == pytest.approx(1200.0 / 365.0)
    assert base.loc[1, "goods_missing"] == 1
    assert base.loc[0, "ext_count"] == 3
    assert base.loc[1, "ext_count"] == 2

    extended = add_extended_features(raw, base)
    assert extended.loc[0, "term_months"] == pytest.approx(20.0)
    assert extended.loc[1, "ext1_missing"] == 1
    assert extended.loc[2, "ext3_missing"] == 1
    assert len(extended) == len(raw)


def test_phone_person_key_groups_repeat_borrower_applications() -> None:
    raw = _sample_raw_applications()
    pids = build_person_key(raw, include_phone=True)
    # Row 0 and Row 2 share gender and birth-relative ID, registration and phone gaps
    assert pids[0] == pids[2]
    assert pids[0] != pids[1]
    assert pids[0] != pids[3]


def test_out_of_fold_person_priors_exclude_self_label() -> None:
    train_df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    val_df = pd.DataFrame({"x": [4.0, 5.0]})
    # Person 10 appears twice in train (labels 1 and 0) and once in validation
    # Person 20 appears once in train (label 1) and never in validation
    # Person 30 appears only in validation
    train_pid = np.array([10, 10, 20], dtype=np.int64)
    y_train = np.array([1, 0, 1], dtype=np.int64)
    val_pid = np.array([10, 30], dtype=np.int64)

    tr_out, val_out = add_out_of_fold_person_priors(
        train_df, y_train, train_pid, [(val_df, val_pid)]
    )

    # Row 0 (label 1) must only see Row 1's label (0), never its own label
    assert tr_out.loc[0, "pid_prior_n"] == pytest.approx(1.0)
    assert tr_out.loc[0, "pid_prior_rate"] == pytest.approx(0.0)
    # Row 1 (label 0) sees Row 0's label (1)
    assert tr_out.loc[1, "pid_prior_rate"] == pytest.approx(1.0)
    # Row 2 (singleton in train) must have NaN prior rate, never leak its own label 1
    assert tr_out.loc[2, "pid_prior_n"] == pytest.approx(0.0)
    assert pd.isna(tr_out.loc[2, "pid_prior_rate"])
    # Validation row for Person 10 sees mean of both training rows (0.5)
    assert val_out.loc[0, "pid_prior_n"] == pytest.approx(2.0)
    assert val_out.loc[0, "pid_prior_rate"] == pytest.approx(0.5)
    assert val_out.loc[0, "pid_size"] == 3
    # Unseen validation person gets 0 prior count and NaN rate
    assert val_out.loc[1, "pid_prior_n"] == pytest.approx(0.0)
    assert pd.isna(val_out.loc[1, "pid_prior_rate"])


def test_safe_concat_columns_blocks_misaligned_indices() -> None:
    left = pd.DataFrame({"a": [1, 2, 3]}, index=[0, 1, 2])
    right_bad = pd.DataFrame({"b": [4, 5, 6]}, index=[1, 2, 3])
    right_good = pd.DataFrame({"b": [4, 5, 6]}, index=[0, 1, 2])

    with pytest.raises(ValueError, match="Index mismatch"):
        safe_concat_columns(left, right_bad)

    joined = safe_concat_columns(left, right_good)
    assert list(joined.columns) == ["a", "b"]
    assert len(joined) == 3
