"""v9 candidate features on top of the v8 feature set (basic + rate + product + C + P + S).
A single parent | B recent life changes | C2 bureau never checked | D product x customer type"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
import cv
from exp_e import block_P, block_S, XA, block_C, N, y, pid, al
from exp2 import lgb_maker
from exp_final import LGB_FINAL

def block_A():
    sp = (al.CNT_FAM_MEMBERS - al.CNT_CHILDREN == 1) & (al.CNT_CHILDREN > 0)
    return pd.DataFrame({"single_parent": sp.astype(int).values,
                         "adults_in_family": (al.CNT_FAM_MEMBERS - al.CNT_CHILDREN).values})

def block_B():
    emp = -al.DAYS_EMPLOYED.where(al.DAYS_EMPLOYED < 0)
    new_job = (emp < 90).astype(int)
    moved = (-al.DAYS_REGISTRATION < 30).astype(int)
    new_id = (-al.DAYS_ID_PUBLISH < 30).astype(int)
    new_phone = (-al.DAYS_LAST_PHONE_CHANGE <= 0).astype(int)
    F = pd.DataFrame({"new_job_90d": new_job.values, "moved_30d": moved.values, "new_id_30d": new_id.values})
    F["recent_changes"] = (new_job + moved + new_id + new_phone).values
    F["days_since_any_change"] = np.nanmin(np.vstack([emp.values, -al.DAYS_REGISTRATION.values,
                                                      -al.DAYS_ID_PUBLISH.values, -al.DAYS_LAST_PHONE_CHANGE.values]), axis=0)
    return F

def block_C2():
    return pd.DataFrame({"bureau_never_checked": al.AMT_REQ_CREDIT_BUREAU_YEAR.isna().astype(int).values})

def block_D():
    prod = XA["product"].astype(str)
    return pd.DataFrame({"product_x_income": pd.Categorical(prod + "_" + al.NAME_INCOME_TYPE.astype(str)),
                         "product_x_ext3": pd.Categorical(prod + "_" + al.EXT_SOURCE_3.notna().astype(int).astype(str))})

def block_E():
    """household money: income per adult (children don't earn), payment per adult"""
    adults = (al.CNT_FAM_MEMBERS - al.CNT_CHILDREN).clip(lower=1)
    return pd.DataFrame({"income_per_adult": (al.AMT_INCOME_TOTAL / adults).values,
                         "annuity_per_adult_income": (al.AMT_ANNUITY / (al.AMT_INCOME_TOTAL / adults)).values})

def block_F():
    """children relative to age: many children young is a different life than few children late"""
    age = -al.DAYS_BIRTH / 365.25
    return pd.DataFrame({"children_per_decade_adult": (al.CNT_CHILDREN / ((age - 18).clip(lower=1) / 10)).values})

def block_G():
    """car: how old the owner was when the car was new, and car age vs years employed"""
    age = -al.DAYS_BIRTH / 365.25
    emp = -al.DAYS_EMPLOYED.where(al.DAYS_EMPLOYED < 0) / 365.25
    return pd.DataFrame({"age_when_car_new": (age - al.OWN_CAR_AGE).values,
                         "car_age_vs_job": (al.OWN_CAR_AGE - emp).values})

def block_H():
    """affordability after living costs: what is left once the repayment and a per-person living cost are paid"""
    inc, ann, fam = al.AMT_INCOME_TOTAL, al.AMT_ANNUITY, al.CNT_FAM_MEMBERS.fillna(1).clip(lower=1)
    per_head = al.AMT_INCOME_TOTAL.median() / 2.5           # living cost per person, scaled to this data's units
    F = pd.DataFrame(index=al.index)
    for k in (0.5, 1.0):
        left = inc - ann - k * per_head * fam
        F[f"left_over_{k}"] = left.values
        F[f"left_over_per_head_{k}"] = (left / fam).values
    pti = ann / inc
    F["pti_band"] = np.select([pti < 0.2, pti < 0.3, pti < 0.4, pti < 0.5], [0, 1, 2, 3], 4)
    F["over_50pct"] = (pti >= 0.5).astype(int).values
    return F

def block_I():
    """credit hunger: lots of bureau checks recently compared with the whole year"""
    h, m, q, yr = (al[f"AMT_REQ_CREDIT_BUREAU_{p}"] for p in ("HOUR", "MON", "QRT", "YEAR"))
    recent = h.fillna(0) + m.fillna(0) + q.fillna(0)
    return pd.DataFrame({"req_recent_3m": recent.where(yr.notna()).values,
                         "req_month_share_of_qtr": (m / (m + q).replace(0, np.nan)).values,
                         "req_recent_share_of_year": (recent / (recent + yr).replace(0, np.nan)).values,
                         "req_any_recent": ((recent > 0) & yr.notna()).astype(int).values})

def block_J():
    """contradictions inside the application"""
    age = -al.DAYS_BIRTH / 365.25
    not_working = al.DAYS_EMPLOYED == 365243
    emp_years = -al.DAYS_EMPLOYED.where(~not_working) / 365.25
    flags = pd.DataFrame({
        "work_phone_no_job": (not_working & (al.FLAG_EMP_PHONE == 1)),
        "working_but_placeholder": (not_working & al.NAME_INCOME_TYPE.isin(["Working", "Commercial associate", "State servant"])),
        "job_longer_than_adult_life": (emp_years > age - 14),
        "children_exceed_family": (al.CNT_CHILDREN > al.CNT_FAM_MEMBERS - 1),
        "car_older_than_adulthood": (al.OWN_CAR_AGE > age - 16),
        "married_family_of_one": (al.NAME_FAMILY_STATUS.isin(["Married", "Civil marriage"]) & (al.CNT_FAM_MEMBERS - al.CNT_CHILDREN < 2)),
    }).astype(int)
    flags["contradictions"] = flags.sum(axis=1)
    return flags.reset_index(drop=True)

import lightgbm as _lgb
from sklearn.model_selection import KFold as _KF

def _oof_regress(Z, t, mask, seed=42):
    """label-free helper: predict t from Z. rows where t is known get out-of-fold predictions,
    rows where it's blank get the average of the 5 fold models. TARGET is never used."""
    pred = np.zeros(len(Z)); known = np.where(mask)[0]; unknown = np.where(~mask)[0]
    for a, b in _KF(5, shuffle=True, random_state=seed).split(known):
        m = _lgb.LGBMRegressor(n_estimators=700, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                               colsample_bytree=0.6, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=12, random_state=seed)
        m.fit(Z.iloc[known[a]], t[known[a]])
        pred[known[b]] = m.predict(Z.iloc[known[b]])
        if len(unknown): pred[unknown] += m.predict(Z.iloc[unknown]) / 5
    return pred

LOAN_COLS = ["credit", "annuity", "goods_price", "credit_income", "annuity_income", "credit_term", "goods_credit",
             "annuity_goods", "credit_per_family", "log_credit", "log_annuity", "log_goods", "credit_minus_goods",
             "goods_missing", "term_ratio", "ratio_is_20", "ratio_cnt", "min_term", "goods_ratio", "product",
             "product_mass", "off_peak"] + [c for c in XA.columns if c.startswith("rate_")]

def block_K():
    """lender generosity: how much bigger is this loan / payment than the lender usually gives this profile"""
    prof = [c for c in XA.columns if c not in LOAN_COLS]
    Z = XA[prof]
    F = pd.DataFrame(index=XA.index)
    for name, col in [("credit", al.AMT_CREDIT), ("annuity", al.AMT_ANNUITY)]:
        t = np.log(col.values); ok = np.isfinite(t)
        p = _oof_regress(Z, np.where(ok, t, 0), ok)
        F[f"{name}_vs_expected"] = t - p
    F["credit_vs_expected_x_contract"] = F["credit_vs_expected"] * (al.NAME_CONTRACT_TYPE == "Cash loans").values
    return F

EXT_DERIVED = ["ext1", "ext2", "ext3", "ext_mean", "ext_min", "ext_max", "ext_std", "ext_count", "ext_1_3", "ext_1_2",
               "ext_2_3", "ext_mean_x_employed", "ext_13_mean", "ext_1_minus_3", "ext_mean_x_age"]

def block_L():
    """rebuild the hidden bureau scores EXT_SOURCE_1 / 3 from everything else (no TARGET)"""
    base = XA.drop(columns=[c for c in EXT_DERIVED if c in XA.columns])
    F = pd.DataFrame(index=XA.index)
    filled = {}
    for k, col in [("1", al.EXT_SOURCE_1), ("3", al.EXT_SOURCE_3)]:
        Z = base.assign(ext2=al.EXT_SOURCE_2.values, other=(al.EXT_SOURCE_3 if k == "1" else al.EXT_SOURCE_1).values)
        ok = col.notna().values
        p = _oof_regress(Z, col.fillna(0).values, ok)
        F[f"ext{k}_pred"] = p
        F[f"ext{k}_resid"] = np.where(ok, col.values - p, np.nan)
        filled[k] = np.where(ok, col.values, p)
    F["ext_mean_filled"] = np.nanmean(np.vstack([filled["1"], al.EXT_SOURCE_2.values, filled["3"]]), axis=0)
    F["ext_min_filled"] = np.nanmin(np.vstack([filled["1"], al.EXT_SOURCE_2.values, filled["3"]]), axis=0)
    F["ext_prod_filled"] = filled["1"] * al.EXT_SOURCE_2.fillna(0.5).values * filled["3"]
    return F

BL = {"K": block_K, "L": block_L, "A": block_A, "B": block_B, "C": block_C2, "D": block_D, "E": block_E, "F": block_F, "G": block_G,
      "H": block_H, "I": block_I, "J": block_J}

def v9_frame(keys):
    full = pd.concat([XA, block_C(), block_P(), block_S()] + [BL[k]() for k in keys], axis=1)
    return full.iloc[:N].reset_index(drop=True), full.iloc[N:].reset_index(drop=True)

if __name__ == "__main__":
    seed = int(sys.argv[1])
    for spec in sys.argv[2:]:
        X, Xt = v9_frame(list(spec))
        cv.run2(lgb_maker(random_state=seed, **LGB_FINAL), X, y, Xt, pid=pid, name=f"lgb_v9_{spec}_s{seed}", seed=seed)
