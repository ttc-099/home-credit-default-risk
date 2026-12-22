"""Block E: paperwork behaviour. P = passport renewal promptness, R = region as a categorical."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
import cv
from exp3 import y, pid, al
from exp2 import lgb_maker
from exp_final import LGB_FINAL
from exp_t1 import XA, block_C, N

def block_P():
    age = -al.DAYS_BIRTH / 365.25
    age_issue = (al.DAYS_ID_PUBLISH - al.DAYS_BIRTH) / 365.25
    need = np.where(age >= 45, 45, np.where(age >= 20, 20, 14))
    lag = age_issue - need                          # how long after the mandatory renewal age the ID was issued
    F = pd.DataFrame({"age_at_id_issue": age_issue.values, "renewal_lag": lag.values})
    F["renewed_on_time"] = (lag.between(0, 0.1)).astype(int).values
    F["id_reissued_off_cycle"] = (lag > 1).astype(int).values   # new ID not tied to 20/45, e.g. lost or name change
    F["years_to_next_renewal"] = np.where(age < 45, 45 - age, np.nan)
    return F

def block_R():
    reg = al.REGION_POPULATION_RELATIVE.round(6).astype(str)
    return pd.DataFrame({"region_cat": pd.Categorical(reg),
                         "region_x_rating": pd.Categorical(reg + "_" + al.REGION_RATING_CLIENT.astype(str))})

def block_S():
    """life-stage: retirement age (F 55 / M 60) vs income type, and phone-change timing"""
    age = -al.DAYS_BIRTH / 365.25
    ret = np.where(al.CODE_GENDER == "F", 55, 60)
    pens = al.NAME_INCOME_TYPE == "Pensioner"
    F = pd.DataFrame({"years_to_retirement": (ret - age).values})
    F["early_pensioner"] = (pens & (age < ret)).astype(int).values
    F["working_past_retirement"] = (~pens & (age >= ret)).astype(int).values
    ph = -al.DAYS_LAST_PHONE_CHANGE
    F["phone_same_day"] = (ph <= 0).astype(int).values
    F["phone_recent_6m"] = ph.between(30, 180).astype(int).values
    F["phone_vs_id"] = (ph - (-al.DAYS_ID_PUBLISH)).values        # changed phone before or after the new ID
    return F

def roundness(v):
    """largest of 1k/5k/10k/50k/100k that divides the amount exactly (0 if none)"""
    out = np.zeros(len(v))
    for d in [1000, 5000, 10000, 50000, 100000]:
        out = np.where((v % d == 0) & v.notna(), d, out)
    return out

def block_M():
    """how the amounts were chosen: round = customer picked a cash figure, precise = real purchase price"""
    F = pd.DataFrame({"goods_round": roundness(al.AMT_GOODS_PRICE), "credit_round": roundness(al.AMT_CREDIT),
                      "income_round": roundness(al.AMT_INCOME_TOTAL), "annuity_round": roundness(al.AMT_ANNUITY)})
    F["no_insurance"] = ((al.AMT_CREDIT - al.AMT_GOODS_PRICE).abs() < 1).astype(int).values
    F["single_parent"] = ((al.CNT_FAM_MEMBERS - al.CNT_CHILDREN == 1) & (al.CNT_CHILDREN > 0)).astype(int).values
    F["bureau_all_missing"] = al.AMT_REQ_CREDIT_BUREAU_YEAR.isna().astype(int).values
    return F

BL = {"P": block_P, "R": block_R, "S": block_S, "M": block_M}
for spec in (sys.argv[1:] if __name__ == "__main__" else []):
    full = pd.concat([XA, block_C()] + [BL[k]() for k in spec], axis=1)
    Xa, Xb = full.iloc[:N].reset_index(drop=True), full.iloc[N:].reset_index(drop=True)
    cv.run2(lgb_maker(**LGB_FINAL), Xa, y, Xb, pid=pid, name=f"lgb_E_{spec}")
