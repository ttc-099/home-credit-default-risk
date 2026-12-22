"""v11 candidates. M: stronger, two-pass rebuild of EXT_SOURCE_1/3 using every feature. N: 'surprise' for EXT_SOURCE_2.
No TARGET is used anywhere here. Results are cached to disk because they take a few minutes."""
import os, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
import exp_v9 as v9
from exp_v9 import XA, al, block_B, block_C, block_P, block_S, EXT_DERIVED

def _regress(Z, t, known, seed=42, strong=True):
    pred = np.zeros(len(Z)); k = np.where(known)[0]; u = np.where(~known)[0]
    P = dict(n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=40, colsample_bytree=0.5) if strong \
        else dict(n_estimators=700, learning_rate=0.05, num_leaves=63, min_child_samples=50, colsample_bytree=0.6)
    for a, b in KFold(5, shuffle=True, random_state=seed).split(k):
        m = lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=12, random_state=seed, **P)
        m.fit(Z.iloc[k[a]], t[k[a]])
        pred[k[b]] = m.predict(Z.iloc[k[b]])
        if len(u): pred[u] += m.predict(Z.iloc[u]) / 5
    return pred

def _base():
    full = pd.concat([XA, block_C(), block_P(), block_S(), block_B()], axis=1)
    drop = [c for c in EXT_DERIVED + ["ext2_vs_prev"] if c in full.columns]
    return full.drop(columns=drop)

def _cached(name, fn):
    f = f"cache_{name}.pkl"
    if os.path.exists(f): return pd.read_pickle(f)
    out = fn(); out.to_pickle(f); return out

def block_M():
    def build():
        base = _base()
        e1, e2, e3 = al.EXT_SOURCE_1, al.EXT_SOURCE_2, al.EXT_SOURCE_3
        k1, k3 = e1.notna().values, e3.notna().values
        # pass 1: each score from everything else plus the other score as given (may be blank)
        p1 = _regress(base.assign(ext2=e2.values, other=e3.values), e1.fillna(0).values, k1)
        p3 = _regress(base.assign(ext2=e2.values, other=e1.values), e3.fillna(0).values, k3)
        f1, f3 = np.where(k1, e1.values, p1), np.where(k3, e3.values, p3)
        # pass 2: each score again, now seeing the other's filled-in value
        p1 = _regress(base.assign(ext2=e2.values, other=f3), e1.fillna(0).values, k1)
        p3 = _regress(base.assign(ext2=e2.values, other=f1), e3.fillna(0).values, k3)
        f1, f3 = np.where(k1, e1.values, p1), np.where(k3, e3.values, p3)
        F = pd.DataFrame({"ext1_pred": p1, "ext1_resid": np.where(k1, e1.values - p1, np.nan),
                          "ext3_pred": p3, "ext3_resid": np.where(k3, e3.values - p3, np.nan)})
        trio = np.vstack([f1, e2.values, f3])
        F["ext_mean_filled"] = np.nanmean(trio, axis=0)
        F["ext_min_filled"] = np.nanmin(trio, axis=0)
        F["ext_prod_filled"] = f1 * e2.fillna(0.5).values * f3
        print("M rebuild corr: ext1 %.3f ext3 %.3f" % (np.corrcoef(p1[k1], e1.values[k1])[0, 1],
                                                       np.corrcoef(p3[k3], e3.values[k3])[0, 1]), flush=True)
        return F
    return _cached("block_M", build)

def block_N():
    def build():
        base = _base()
        e1, e2, e3 = al.EXT_SOURCE_1, al.EXT_SOURCE_2, al.EXT_SOURCE_3
        k2 = e2.notna().values
        p2 = _regress(base.assign(e1=e1.values, e3=e3.values), e2.fillna(0).values, k2)
        print("N rebuild corr: ext2 %.3f" % np.corrcoef(p2[k2], e2.values[k2])[0, 1], flush=True)
        return pd.DataFrame({"ext2_pred": p2, "ext2_resid": np.where(k2, e2.values - p2, np.nan)})
    return _cached("block_N", build)

def block_O():
    """customer vs others on the same loan product, using the filled-in credit scores (no TARGET)"""
    L = v9.block_L()
    prod = XA["product"].astype(str)
    F = pd.DataFrame(index=XA.index)
    for c in ["ext_mean_filled", "ext_min_filled"]:
        g = L[c].groupby(prod)
        F[f"{c}_vs_product"] = L[c] - g.transform("mean")
        F[f"{c}_rank_in_product"] = g.rank(pct=True)
    F["product_mean_score"] = L["ext_mean_filled"].groupby(prod).transform("mean")
    return F

def _keyed(raw, fallback, min_n=30):
    vc = raw.value_counts()
    return raw.where(raw.map(vc) >= min_n, fallback)

def _bucket_key():
    r = al.AMT_CREDIT / al.AMT_ANNUITY
    return al.NAME_CONTRACT_TYPE.str[0] + (r / 0.15).round().astype(int).astype(str)

def block_Q():
    """product keyed by the exact payment factor (annuity / credit to 5 dp): one key per rate-table entry"""
    exact = al.NAME_CONTRACT_TYPE.str[0] + "f" + (al.AMT_ANNUITY / al.AMT_CREDIT).round(5).astype(str)
    key = _keyed(exact, "b" + _bucket_key())
    return pd.DataFrame({"product_exact": pd.Categorical(key), "product_exact_mass": key.map(key.value_counts()).values})

def block_R():
    """insurance / fee package: credit / goods price takes ~120 exact values"""
    fee = (al.AMT_CREDIT / al.AMT_GOODS_PRICE).round(4).astype(str)
    key = _keyed(fee, "rare")
    return pd.DataFrame({"fee_package": pd.Categorical(key), "fee_package_mass": key.map(key.value_counts()).values})

def block_QR():
    """joint: exact payment factor x fee package"""
    exact = (al.AMT_ANNUITY / al.AMT_CREDIT).round(5).astype(str) + "|" + (al.AMT_CREDIT / al.AMT_GOODS_PRICE).round(4).astype(str)
    key = _keyed(al.NAME_CONTRACT_TYPE.str[0] + exact, "b" + _bucket_key())
    return pd.DataFrame({"product_joint": pd.Categorical(key), "product_joint_mass": key.map(key.value_counts()).values})

def block_G2():
    """rate-table position as numbers (not categories, which overfit):
    how common the exact payment factor is, and where it sits among the factors in its 0.15 bucket"""
    fac = (al.AMT_ANNUITY / al.AMT_CREDIT).round(5)
    b = _bucket_key()
    F = pd.DataFrame({"factor_exact_count": fac.map(fac.value_counts()).values})
    F["factor_rank_in_bucket"] = fac.groupby(b).rank(pct=True, method="average").values
    top = fac.groupby(b).agg(lambda v: v.value_counts().index[0])          # most common factor in the bucket
    F["factor_vs_bucket_mode"] = (fac - b.map(top)).values
    F["factor_is_bucket_mode"] = (F["factor_vs_bucket_mode"].abs() < 1e-9).astype(int)
    return F

v9.BL["O"] = block_O
v9.BL["G"] = block_G2
v9.BL["Q"] = block_Q
v9.BL["R"] = block_R
v9.BL["J"] = block_QR
v9.BL["M"] = block_M
v9.BL["N"] = block_N

if __name__ == "__main__":
    import sys, cv
    from exp2 import lgb_maker
    from exp_final import LGB_FINAL
    seed = int(sys.argv[1])
    for spec in sys.argv[2:]:
        X, Xt = v9.v9_frame(list(spec))
        cv.run2(lgb_maker(random_state=seed, **LGB_FINAL), X, v9.y, Xt, pid=v9.pid, name=f"lgb_v11_{spec}_s{seed}", seed=seed)
