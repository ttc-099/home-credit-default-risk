"""Loan product id: the credit/annuity ratio clusters into sharp peaks, one per (term, rate) product."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
import feats, cv
from exp3 import X2, Xt2, y, pid, al
from exp2 import lgb_maker

def product_feats(step):
    ratio = al.AMT_CREDIT / al.AMT_ANNUITY
    key = al.NAME_CONTRACT_TYPE.str[0] + (ratio / step).round().astype(int).astype(str)
    vc = key.value_counts()
    key = key.where(key.map(vc) >= 30, "rare")       # tiny buckets carry no stable signal
    F = pd.DataFrame({"product": key.astype("category")})
    F["product_mass"] = key.map(key.value_counts()).values
    # how far the row sits from its bucket's typical ratio (off-peak = non-standard pricing)
    F["off_peak"] = ratio - ratio.groupby(key).transform("median")
    return F

if __name__ == "__main__":
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    F = product_feats(step); n = len(X2)
    Xa = pd.concat([X2, F.iloc[:n].reset_index(drop=True)], axis=1)
    Xb = pd.concat([Xt2, F.iloc[n:].reset_index(drop=True)], axis=1)
    print("product levels", F["product"].nunique())
    cv.run2(lgb_maker(cat_smooth=50, min_data_per_group=100), Xa, y, Xb, pid=pid, name=f"lgb_prod{step}")
