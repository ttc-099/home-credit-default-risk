"""Feature building for v4. build_v3 reproduces the v3 recipe; build_v4 adds the new families."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

COMP = Path(__file__).resolve().parent
CATS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
SEED = 42


def load():
    tr = pd.read_csv(COMP / "input" / "train.csv")
    te = pd.read_csv(COMP / "input" / "test.csv")
    return tr, te


def build_v3(d):
    out = pd.DataFrame(index=d.index)
    sentinel = d["DAYS_EMPLOYED"] == 365243
    out["days_employed"] = d["DAYS_EMPLOYED"].where(~sentinel) / -365.0
    out["days_employed_flag"] = sentinel.astype(np.int8)
    out["age_years"] = d["DAYS_BIRTH"] / -365.0
    out["days_registration"] = d["DAYS_REGISTRATION"] / -365.0
    out["days_id_publish"] = d["DAYS_ID_PUBLISH"] / -365.0
    out["days_phone_change"] = d["DAYS_LAST_PHONE_CHANGE"] / -365.0
    out["employed_to_age"] = out["days_employed"] / out["age_years"]
    out["id_publish_to_age"] = out["days_id_publish"] / out["age_years"]
    out["income"] = d["AMT_INCOME_TOTAL"]
    out["log_income"] = np.log1p(d["AMT_INCOME_TOTAL"])
    out["credit"] = d["AMT_CREDIT"]
    out["annuity"] = d["AMT_ANNUITY"]
    out["goods_price"] = d["AMT_GOODS_PRICE"]
    out["credit_income"] = d["AMT_CREDIT"] / d["AMT_INCOME_TOTAL"]
    out["annuity_income"] = d["AMT_ANNUITY"] / d["AMT_INCOME_TOTAL"]
    out["credit_term"] = d["AMT_ANNUITY"] / d["AMT_CREDIT"]
    out["goods_credit"] = d["AMT_GOODS_PRICE"] / d["AMT_CREDIT"]
    out["annuity_goods"] = d["AMT_ANNUITY"] / d["AMT_GOODS_PRICE"]
    out["income_per_family"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"]
    out["credit_per_family"] = d["AMT_CREDIT"] / d["CNT_FAM_MEMBERS"]
    out["children"] = d["CNT_CHILDREN"]
    out["family_members"] = d["CNT_FAM_MEMBERS"]
    out["children_ratio"] = d["CNT_CHILDREN"] / d["CNT_FAM_MEMBERS"]
    out["region_population"] = d["REGION_POPULATION_RELATIVE"]
    out["region_rating"] = d["REGION_RATING_CLIENT"]
    ext = d[EXT]
    out["ext1"] = d["EXT_SOURCE_1"]
    out["ext2"] = d["EXT_SOURCE_2"]
    out["ext3"] = d["EXT_SOURCE_3"]
    out["ext_mean"] = ext.mean(axis=1)
    out["ext_min"] = ext.min(axis=1)
    out["ext_max"] = ext.max(axis=1)
    out["ext_std"] = ext.std(axis=1)
    out["ext_count"] = ext.notna().sum(axis=1)
    out["ext_1_3"] = d["EXT_SOURCE_1"] * d["EXT_SOURCE_3"]
    out["ext_1_2"] = d["EXT_SOURCE_1"] * d["EXT_SOURCE_2"]
    out["ext_2_3"] = d["EXT_SOURCE_2"] * d["EXT_SOURCE_3"]
    out["ext_mean_x_employed"] = out["ext_mean"] * out["days_employed"]
    out["own_car_age"] = d["OWN_CAR_AGE"]
    out["flag_mobil"] = d["FLAG_MOBIL"]
    out["flag_emp_phone"] = d["FLAG_EMP_PHONE"]
    out["flag_work_phone"] = d["FLAG_WORK_PHONE"]
    bureau = d[["AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_MON",
                "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR"]]
    out["bureau_req_sum"] = bureau.sum(axis=1)
    out["bureau_req_year"] = d["AMT_REQ_CREDIT_BUREAU_YEAR"]
    out["log_credit"] = np.log1p(d["AMT_CREDIT"])
    out["log_annuity"] = np.log1p(d["AMT_ANNUITY"])
    out["log_goods"] = np.log1p(d["AMT_GOODS_PRICE"])
    out["credit_minus_goods"] = d["AMT_CREDIT"] - d["AMT_GOODS_PRICE"]
    out["goods_missing"] = d["AMT_GOODS_PRICE"].isna().astype(np.int8)
    out["own_car_flag"] = d["OWN_CAR_AGE"].notna().astype(np.int8)
    out["children_zero"] = (d["CNT_CHILDREN"] == 0).astype(np.int8)
    out["ext_13_mean"] = d[["EXT_SOURCE_1", "EXT_SOURCE_3"]].mean(axis=1)
    out["ext_1_minus_3"] = d["EXT_SOURCE_1"] - d["EXT_SOURCE_3"]
    out["ext_mean_x_age"] = out["ext_mean"] * out["age_years"]
    out["id_publish_minus_registration"] = out["days_id_publish"] - out["days_registration"]
    out["registration_to_age"] = out["days_registration"] / out["age_years"]
    out["bureau_any"] = (bureau.sum(axis=1) > 0).astype(np.int8)
    out["bureau_per_month"] = d["AMT_REQ_CREDIT_BUREAU_MON"]
    for c in CATS:
        out[c] = d[c]
    return out


def add_v4(all_df, X):
    """New families. all_df is train+test raw stacked, X is build_v3 of the same rows."""
    d = all_df
    # 1. loan term in months: credit / annuity. the strongest single non-EXT feature in Home Credit
    X["term_months"] = d["AMT_CREDIT"] / d["AMT_ANNUITY"]
    X["goods_term"] = d["AMT_GOODS_PRICE"] / d["AMT_ANNUITY"]
    # 2. weighted EXT combinations (weights reflect each score's individual strength)
    e1, e2, e3 = d["EXT_SOURCE_1"], d["EXT_SOURCE_2"], d["EXT_SOURCE_3"]
    X["ext_weighted"] = (2 * e1.fillna(e2) + e2 + 3 * e3.fillna(e2)) / 6
    X["ext_prod"] = e1.fillna(0.5) * e2.fillna(0.5) * e3.fillna(0.5)
    X["ext_harm"] = 3 / (1 / e1.fillna(e2).clip(1e-3) + 1 / e2.clip(1e-3) + 1 / e3.fillna(e2).clip(1e-3))
    X["ext_2_minus_3"] = e2 - e3
    X["ext_mean_x_term"] = X["ext_mean"] * X["term_months"]
    X["ext3_missing"] = e3.isna().astype(np.int8)
    X["ext1_missing"] = e1.isna().astype(np.int8)
    # 3. frequency (count) encodings over train+test: how common is this exact value
    for c in ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL", "DAYS_BIRTH",
              "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE", "DAYS_EMPLOYED",
              "REGION_POPULATION_RELATIVE", "EXT_SOURCE_2", "EXT_SOURCE_3", "ORGANIZATION_TYPE"]:
        X["cnt_" + c] = d[c].map(d[c].value_counts(dropna=False)).astype(np.float32)
    # 4. relative-to-peer-group features
    age_bin = (X["age_years"] // 5).astype(int)
    groups = {
        "org": d["ORGANIZATION_TYPE"],
        "occ": d["OCCUPATION_TYPE"],
        "inc_edu": d["NAME_INCOME_TYPE"].astype(str) + "_" + d["NAME_EDUCATION_TYPE"].astype(str),
        "age_gender": age_bin.astype(str) + "_" + d["CODE_GENDER"].astype(str),
    }
    for gname, g in groups.items():
        for col in ["ext_mean", "log_income", "term_months", "credit_income", "annuity_income"]:
            m = X[col].groupby(g).transform("mean")
            X[f"{col}_minus_{gname}"] = X[col] - m
    X["income_to_region"] = X["log_income"] - X["log_income"].groupby(d["REGION_POPULATION_RELATIVE"]).transform("mean")
    # 5. dates relative to each other (age at registration, age at id publish)
    X["phone_to_age"] = X["days_phone_change"] / X["age_years"]
    X["employed_minus_id"] = X["days_employed"] - X["days_id_publish"]
    X["age_at_employment"] = X["age_years"] - X["days_employed"]
    return X


def knn_target_feature(Z_tr, y, Z_te, k=500, n_splits=5):
    """Out-of-fold mean target of the k nearest training neighbours (1st place Home Credit idea)."""
    oof = np.zeros(len(Z_tr))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    for a, b in skf.split(Z_tr, y):
        nn = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(Z_tr[a])
        idx = nn.kneighbors(Z_tr[b], return_distance=False)
        oof[b] = y[a][idx].mean(axis=1)
    nn = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(Z_tr)
    idx = nn.kneighbors(Z_te, return_distance=False)
    te = y[idx].mean(axis=1)
    return oof, te


def knn_space(X):
    cols = ["ext1", "ext2", "ext3", "term_months"]
    Z = X[cols].copy()
    Z["ext1"] = Z["ext1"].fillna(Z["ext2"])
    Z["ext3"] = Z["ext3"].fillna(Z["ext2"])
    Z = Z.fillna(Z.median())
    Z["term_months"] = Z["term_months"] / Z["term_months"].std() * 0.1
    return Z.values.astype(np.float32)


def get_data(version="v4"):
    cache = COMP / "v4_work" / f"cache_{version}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    tr, te = load()
    n = len(tr)
    all_df = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
    X = build_v3(all_df)
    if version == "v4":
        X = add_v4(all_df, X)
    for c in CATS:
        X[c] = X[c].astype("category")
    y = tr["TARGET"].values
    Xtr, Xte = X.iloc[:n].reset_index(drop=True), X.iloc[n:].reset_index(drop=True)
    res = (Xtr, Xte, y, te["SK_ID_CURR"].values)
    pd.to_pickle(res, cache)
    return res


def person_key(all_df):
    """Same applicant across applications: birth-to-ID-issue and birth-to-registration gaps don't move."""
    k = (all_df["CODE_GENDER"].astype(str) + "_" + (all_df["DAYS_BIRTH"] - all_df["DAYS_ID_PUBLISH"]).astype(str)
         + "_" + (all_df["DAYS_BIRTH"] - all_df["DAYS_REGISTRATION"]).round().astype(int).astype(str))
    return k


def get_pid():
    tr, te = load()
    all_df = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
    codes = pd.factorize(person_key(all_df))[0]
    return codes[:len(tr)], codes[len(tr):]
