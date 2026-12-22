"""Application-table feature builders, person-key grouping and shape-safe concatenation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

DAYS_EMPLOYED_SENTINEL = 365_243
CATEGORICAL_COLUMNS = (
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
)
EXT_COLUMNS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
BUREAU_COLUMNS = (
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
)


def safe_concat_columns(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Horizontally concatenate two frames only when row counts and indices match."""
    if len(left) != len(right):
        raise ValueError(f"Row count mismatch during column concat ({len(left)} vs {len(right)}).")
    if not left.index.equals(right.index):
        raise ValueError(
            "Index mismatch during column concat. Reset or align indices before joining."
        )
    combined = pd.concat([left, right], axis=1)
    if len(combined) != len(left):
        raise AssertionError("Column concat altered row count unexpectedly.")
    return combined


def build_base_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the core v3 application-table features with sentinel and ratio handling."""
    out = pd.DataFrame(index=raw.index)
    sentinel = raw["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL

    out["days_employed"] = raw["DAYS_EMPLOYED"].where(~sentinel) / -365.0
    out["days_employed_flag"] = sentinel.astype(np.int8)
    out["age_years"] = raw["DAYS_BIRTH"] / -365.0
    out["days_registration"] = raw["DAYS_REGISTRATION"] / -365.0
    out["days_id_publish"] = raw["DAYS_ID_PUBLISH"] / -365.0
    out["days_phone_change"] = raw["DAYS_LAST_PHONE_CHANGE"] / -365.0
    out["employed_to_age"] = out["days_employed"] / out["age_years"]
    out["id_publish_to_age"] = out["days_id_publish"] / out["age_years"]

    out["income"] = raw["AMT_INCOME_TOTAL"]
    out["log_income"] = np.log1p(raw["AMT_INCOME_TOTAL"].clip(lower=0.0))
    out["credit"] = raw["AMT_CREDIT"]
    out["annuity"] = raw["AMT_ANNUITY"]
    out["goods_price"] = raw["AMT_GOODS_PRICE"]
    out["credit_income"] = raw["AMT_CREDIT"] / raw["AMT_INCOME_TOTAL"]
    out["annuity_income"] = raw["AMT_ANNUITY"] / raw["AMT_INCOME_TOTAL"]
    out["credit_term"] = raw["AMT_ANNUITY"] / raw["AMT_CREDIT"]
    out["goods_credit"] = raw["AMT_GOODS_PRICE"] / raw["AMT_CREDIT"]
    out["annuity_goods"] = raw["AMT_ANNUITY"] / raw["AMT_GOODS_PRICE"]
    out["income_per_family"] = raw["AMT_INCOME_TOTAL"] / raw["CNT_FAM_MEMBERS"]
    out["credit_per_family"] = raw["AMT_CREDIT"] / raw["CNT_FAM_MEMBERS"]

    out["children"] = raw["CNT_CHILDREN"]
    out["family_members"] = raw["CNT_FAM_MEMBERS"]
    out["children_ratio"] = raw["CNT_CHILDREN"] / raw["CNT_FAM_MEMBERS"]
    out["region_population"] = raw["REGION_POPULATION_RELATIVE"]
    out["region_rating"] = raw["REGION_RATING_CLIENT"]

    ext = raw[list(EXT_COLUMNS)]
    out["ext1"] = raw["EXT_SOURCE_1"]
    out["ext2"] = raw["EXT_SOURCE_2"]
    out["ext3"] = raw["EXT_SOURCE_3"]
    out["ext_mean"] = ext.mean(axis=1)
    out["ext_min"] = ext.min(axis=1)
    out["ext_max"] = ext.max(axis=1)
    out["ext_std"] = ext.std(axis=1)
    out["ext_count"] = ext.notna().sum(axis=1).astype(np.int8)
    out["ext_1_3"] = raw["EXT_SOURCE_1"] * raw["EXT_SOURCE_3"]
    out["ext_1_2"] = raw["EXT_SOURCE_1"] * raw["EXT_SOURCE_2"]
    out["ext_2_3"] = raw["EXT_SOURCE_2"] * raw["EXT_SOURCE_3"]
    out["ext_mean_x_employed"] = out["ext_mean"] * out["days_employed"]

    out["own_car_age"] = raw["OWN_CAR_AGE"]
    out["flag_mobil"] = raw["FLAG_MOBIL"]
    out["flag_emp_phone"] = raw["FLAG_EMP_PHONE"]
    out["flag_work_phone"] = raw["FLAG_WORK_PHONE"]

    bureau = raw[list(BUREAU_COLUMNS)]
    out["bureau_req_sum"] = bureau.sum(axis=1)
    out["bureau_req_year"] = raw["AMT_REQ_CREDIT_BUREAU_YEAR"]
    out["bureau_any"] = (out["bureau_req_sum"] > 0).astype(np.int8)
    out["bureau_per_month"] = raw["AMT_REQ_CREDIT_BUREAU_MON"]

    out["log_credit"] = np.log1p(raw["AMT_CREDIT"].clip(lower=0.0))
    out["log_annuity"] = np.log1p(raw["AMT_ANNUITY"].clip(lower=0.0))
    out["log_goods"] = np.log1p(raw["AMT_GOODS_PRICE"].clip(lower=0.0))
    out["credit_minus_goods"] = raw["AMT_CREDIT"] - raw["AMT_GOODS_PRICE"]
    out["goods_missing"] = raw["AMT_GOODS_PRICE"].isna().astype(np.int8)
    out["own_car_flag"] = raw["OWN_CAR_AGE"].notna().astype(np.int8)
    out["children_zero"] = (raw["CNT_CHILDREN"] == 0).astype(np.int8)

    out["ext_13_mean"] = raw[["EXT_SOURCE_1", "EXT_SOURCE_3"]].mean(axis=1)
    out["ext_1_minus_3"] = raw["EXT_SOURCE_1"] - raw["EXT_SOURCE_3"]
    out["ext_mean_x_age"] = out["ext_mean"] * out["age_years"]
    out["id_publish_minus_registration"] = out["days_id_publish"] - out["days_registration"]
    out["registration_to_age"] = out["days_registration"] / out["age_years"]

    for col in CATEGORICAL_COLUMNS:
        out[col] = raw[col].astype("category")
    return out


def add_extended_features(raw: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Add v4 loan-term, weighted external-score, frequency and peer-group features."""
    if len(raw) != len(base) or not raw.index.equals(base.index):
        raise ValueError("Raw and base DataFrames must share identical indices.")

    out = base.copy()
    out["term_months"] = raw["AMT_CREDIT"] / raw["AMT_ANNUITY"]
    out["goods_term"] = raw["AMT_GOODS_PRICE"] / raw["AMT_ANNUITY"]

    e1 = raw["EXT_SOURCE_1"]
    e2 = raw["EXT_SOURCE_2"]
    e3 = raw["EXT_SOURCE_3"]
    e1_fill = e1.fillna(e2)
    e3_fill = e3.fillna(e2)
    out["ext_weighted"] = (2.0 * e1_fill + e2 + 3.0 * e3_fill) / 6.0
    out["ext_prod"] = e1.fillna(0.5) * e2.fillna(0.5) * e3.fillna(0.5)
    out["ext_harm"] = 3.0 / (
        1.0 / e1_fill.clip(lower=1e-3) + 1.0 / e2.clip(lower=1e-3) + 1.0 / e3_fill.clip(lower=1e-3)
    )
    out["ext_2_minus_3"] = e2 - e3
    out["ext_mean_x_term"] = out["ext_mean"] * out["term_months"]
    out["ext3_missing"] = e3.isna().astype(np.int8)
    out["ext1_missing"] = e1.isna().astype(np.int8)

    freq_cols = (
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "AMT_INCOME_TOTAL",
        "DAYS_BIRTH",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "DAYS_LAST_PHONE_CHANGE",
        "DAYS_EMPLOYED",
        "REGION_POPULATION_RELATIVE",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "ORGANIZATION_TYPE",
    )
    for col in freq_cols:
        counts = raw[col].value_counts(dropna=False)
        out[f"cnt_{col}"] = raw[col].map(counts).astype(np.float32)

    age_bin = (out["age_years"] // 5).fillna(-1).astype(np.int64)
    groups = {
        "org": raw["ORGANIZATION_TYPE"].astype(str),
        "occ": raw["OCCUPATION_TYPE"].astype(str),
        "inc_edu": raw["NAME_INCOME_TYPE"].astype(str)
        + "_"
        + raw["NAME_EDUCATION_TYPE"].astype(str),
        "age_gender": age_bin.astype(str) + "_" + raw["CODE_GENDER"].astype(str),
    }
    for group_name, group_key in groups.items():
        for col in ("ext_mean", "log_income", "term_months", "credit_income", "annuity_income"):
            group_mean = out[col].groupby(group_key).transform("mean")
            out[f"{col}_minus_{group_name}"] = out[col] - group_mean

    region_mean = out["log_income"].groupby(raw["REGION_POPULATION_RELATIVE"]).transform("mean")
    out["income_to_region"] = out["log_income"] - region_mean
    out["phone_to_age"] = out["days_phone_change"] / out["age_years"]
    out["employed_minus_id"] = out["days_employed"] - out["days_id_publish"]
    out["age_at_employment"] = out["age_years"] - out["days_employed"]
    return out


def build_person_key(raw: pd.DataFrame, *, include_phone: bool = True) -> NDArray[np.int64]:
    """Encode repeat borrowers using immutable birth-relative contact timestamps."""
    id_gap = (raw["DAYS_BIRTH"] - raw["DAYS_ID_PUBLISH"]).round().fillna(-1).astype(np.int64)
    reg_gap = (raw["DAYS_BIRTH"] - raw["DAYS_REGISTRATION"]).round().fillna(-1).astype(np.int64)
    key = raw["CODE_GENDER"].astype(str) + "_" + id_gap.astype(str) + "_" + reg_gap.astype(str)
    if include_phone:
        phone_gap = (
            (raw["DAYS_BIRTH"] - raw["DAYS_LAST_PHONE_CHANGE"]).round().fillna(-1).astype(np.int64)
        )
        key = key + "_" + phone_gap.astype(str)
    codes, _ = pd.factorize(key, sort=False)
    return np.asarray(codes, dtype=np.int64)


def add_out_of_fold_person_priors(
    train_frame: pd.DataFrame,
    y_train: ArrayLike,
    train_pid: ArrayLike,
    eval_splits: list[tuple[pd.DataFrame, ArrayLike]],
) -> list[pd.DataFrame]:
    """Attach group size and leave-one-out training-fold prior default rates without leakage."""
    y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    tr_pid = np.asarray(train_pid, dtype=np.int64).reshape(-1)
    if len(train_frame) != len(y_arr) or len(train_frame) != len(tr_pid):
        raise ValueError("train_frame, y_train and train_pid must share identical lengths.")

    eval_pids = [np.asarray(pid, dtype=np.int64).reshape(-1) for _, pid in eval_splits]
    for (frame, _), pid in zip(eval_splits, eval_pids, strict=True):
        if len(frame) != len(pid):
            raise ValueError("Every evaluation frame must match its person-key array length.")

    all_pids = np.concatenate([tr_pid, *eval_pids])
    group_sizes = pd.Series(all_pids).value_counts()
    train_stats = pd.Series(y_arr).groupby(tr_pid).agg(["sum", "count"])

    outputs: list[pd.DataFrame] = []

    tr_out = train_frame.copy()
    tr_lookup = train_stats.reindex(tr_pid)
    other_count = tr_lookup["count"].to_numpy(dtype=np.float64) - 1.0
    other_sum = tr_lookup["sum"].to_numpy(dtype=np.float64) - y_arr
    tr_out["pid_size"] = group_sizes.reindex(tr_pid).to_numpy(dtype=np.int64)
    tr_out["pid_prior_n"] = other_count
    tr_out["pid_prior_rate"] = np.where(
        other_count > 0.0, other_sum / np.maximum(other_count, 1.0), np.nan
    )
    outputs.append(tr_out)

    for (frame, _), pid in zip(eval_splits, eval_pids, strict=True):
        ev_out = frame.copy()
        ev_lookup = train_stats.reindex(pid)
        ev_count = ev_lookup["count"].fillna(0.0).to_numpy(dtype=np.float64)
        ev_sum = ev_lookup["sum"].fillna(0.0).to_numpy(dtype=np.float64)
        ev_out["pid_size"] = group_sizes.reindex(pid).to_numpy(dtype=np.int64)
        ev_out["pid_prior_n"] = ev_count
        ev_out["pid_prior_rate"] = np.where(
            ev_count > 0.0, ev_sum / np.maximum(ev_count, 1.0), np.nan
        )
        outputs.append(ev_out)

    return outputs
