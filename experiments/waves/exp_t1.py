"""Tier 1 'think like the lender' features, each switchable so it can be measured alone.
A: pricing residual   B: customer vs product peers   C: repeat-applicant history   D: insurance / fee"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
import feats, cv
from exp3 import y, pid, al
from exp_final import X3, Xt3, LGB_FINAL, STEP
from exp2 import lgb_maker

N = len(X3)
XA = pd.concat([X3, Xt3], ignore_index=True)          # all rows, label-free feature work only
ratio = (al.AMT_CREDIT / al.AMT_ANNUITY).values


def block_A():
    """what credit/annuity ratio would a typical lender offer this profile? residual = actual - expected.
    fitted out-of-fold over train+test rows; TARGET is never used."""
    prof = ["ext1", "ext2", "ext3", "ext_mean", "age_years", "days_employed", "log_income", "children",
            "family_members", "region_population", "region_rating", "own_car_age", "days_registration",
            "days_id_publish", "days_phone_change", "bureau_req_year", "goods_price"] + feats.CATS
    Z = XA[prof]
    t = np.log(ratio)
    pred = np.zeros(len(Z))
    for a, b in KFold(5, shuffle=True, random_state=42).split(Z):
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                              colsample_bytree=0.6, verbose=-1, n_jobs=12, random_state=42)
        m.fit(Z.iloc[a], t[a]); pred[b] = m.predict(Z.iloc[b])
    F = pd.DataFrame({"ratio_expected": np.exp(pred), "ratio_resid": t - pred})
    return F


def block_B():
    """how this customer compares with everyone else on the same product"""
    prod = XA[f"product"].astype(str)
    F = pd.DataFrame(index=XA.index)
    for c in ["ext_mean", "ext2", "ext3", "log_income", "age_years", "days_employed", "credit_income", "log_credit"]:
        g = XA[c].groupby(prod)
        F[f"{c}_vs_prod"] = XA[c] - g.transform("mean")
        F[f"{c}_rank_in_prod"] = g.rank(pct=True)
    return F


def block_C():
    """repeat-applicant history. DAYS_BIRTH counts back from each application date, so within one person
    a more negative DAYS_BIRTH means a later application; the difference is the time between them."""
    p = np.concatenate(pid)
    db = al.DAYS_BIRTH.values
    df = pd.DataFrame({"p": p, "t": -db, "credit": al.AMT_CREDIT.values, "inc": al.AMT_INCOME_TOTAL.values,
                       "ratio": ratio, "ext2": al.EXT_SOURCE_2.values})
    df = df.reset_index().sort_values(["p", "t"])
    g = df.groupby("p")
    F = pd.DataFrame(index=df["index"])
    F["app_order"] = g.cumcount().values
    F["apps_total"] = g["t"].transform("size").values
    F["apps_after"] = F["apps_total"] - F["app_order"] - 1
    F["days_since_prev_app"] = (df["t"] - g["t"].shift(1)).values
    F["days_to_next_app"] = (g["t"].shift(-1) - df["t"]).values
    F["credit_vs_prev"] = (df["credit"] / g["credit"].shift(1)).values
    F["income_vs_prev"] = (df["inc"] / g["inc"].shift(1)).values
    F["ratio_vs_prev"] = (df["ratio"] - g["ratio"].shift(1)).values
    F["ext2_vs_prev"] = (df["ext2"] - g["ext2"].shift(1)).values
    return F.sort_index().reset_index(drop=True)


def block_D():
    """credit minus goods is usually financed insurance or fees, priced as a % of goods"""
    fee = (al.AMT_CREDIT - al.AMT_GOODS_PRICE) / al.AMT_GOODS_PRICE
    F = pd.DataFrame({"fee_pct": fee.values, "fee_pct_r": fee.round(3).values,
                      "has_fee": (fee > 0.001).astype(float).values})
    F["fee_pct_cnt"] = F["fee_pct_r"].map(F["fee_pct_r"].value_counts()).values
    goods_round = (al.AMT_GOODS_PRICE % 1000 == 0) | (al.AMT_GOODS_PRICE % 4500 == 0)
    F["goods_round"] = goods_round.astype(float).values
    return F


BLOCKS = {"A": block_A, "B": block_B, "C": block_C, "D": block_D}


def with_blocks(keys):
    Fs = [BLOCKS[k]() for k in keys]
    full = pd.concat([XA] + Fs, axis=1)
    return full.iloc[:N].reset_index(drop=True), full.iloc[N:].reset_index(drop=True)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        Xa, Xb = with_blocks(list(spec))
        cv.run2(lgb_maker(**LGB_FINAL), Xa, y, Xb, pid=pid, name=f"lgb_t1_{spec}")
