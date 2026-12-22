import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, feats, cv
from exp2 import lgb_maker

def rate(P, A, n):
    lo, hi = np.full(len(P), 1e-7), np.full(len(P), 0.3)
    for _ in range(50):
        m = (lo + hi) / 2; a = P * m / (1 - (1 + m) ** -n)
        hi = np.where(a > A, m, hi); lo = np.where(a > A, lo, m)
    r = (lo + hi) / 2
    return np.where(A * n > P, r, np.nan)

X, Xt, y, ids = feats.get_data("v3")
pid = feats.get_pid()
tr, te = feats.load()
al = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
P, A = al.AMT_CREDIT.values, al.AMT_ANNUITY.values
F = pd.DataFrame(index=al.index)
ratio = P / A
F["term_ratio"] = ratio
F["ratio_is_20"] = (np.abs(ratio - 20) < 1e-6).astype(np.int8)
F["ratio_cnt"] = pd.Series(np.round(ratio, 4)).map(pd.Series(np.round(ratio, 4)).value_counts()).values
for n in [10, 12, 18, 24, 30, 36, 48, 60]:
    F[f"rate_{n}"] = rate(P, A, n)
# smallest standard term that gives a positive rate = lower bound on term
terms = np.array([6, 10, 12, 18, 24, 30, 36, 42, 48, 54, 60])
F["min_term"] = terms[np.argmax((A[:, None] * terms[None, :]) > P[:, None], axis=1)]
F["goods_ratio"] = al.AMT_GOODS_PRICE.values / A
n = len(tr)
X2 = pd.concat([X, F.iloc[:n].reset_index(drop=True)], axis=1)
Xt2 = pd.concat([Xt, F.iloc[n:].reset_index(drop=True)], axis=1)
if __name__ == "__main__":
    import sys
    from exp2 import cat_fp, xgb_fp
    which = sys.argv[1:]
    if "lgb" in which: cv.run2(lgb_maker(), X2, y, Xt2, pid=pid, name="lgb_rate_pid")
    if "cat" in which: cv.run2(cat_fp, X2, y, Xt2, pid=pid, name="cat_rate_pid")
    if "xgb" in which: cv.run2(xgb_fp, X2, y, Xt2, pid=pid, name="xgb_rate_pid")
