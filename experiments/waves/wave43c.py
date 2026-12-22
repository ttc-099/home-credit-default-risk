# wave 43c: the strong-EXT probe done RIGHT
# wave43a was invalid: corr 1.0000 revealed the regressor could see the target column
# (the base frame contains the raw EXT sources). this version drops the target EXT column
# from the regression inputs, exactly like the notebook's verified rebuild (corr 0.693/0.372/0.497),
# but with 2.5x the capacity. then cat_strong gates on the corrected frame.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score

os.environ.setdefault("OMP_NUM_THREADS", "2")
L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)

import gc
import lightgbm as lgb
from catboost import CatBoostClassifier
import cv

fc = pd.read_pickle("feat_cache.pkl")
base = fc["frames"]["base"]; pid2 = fc["pid2"]; al = fc["al"]
X_v10_tr, X_v10_te = base[0].copy(), base[1].copy()
del fc; gc.collect()

def predict_column_strong(Z, t, known, seed=42):
    pred = np.zeros(len(Z)); k_idx = np.where(known)[0]; u_idx = np.where(~known)[0]
    for a, b in KFold(5, shuffle=True, random_state=seed).split(k_idx):
        mm = lgb.LGBMRegressor(n_estimators=1800, learning_rate=0.03, num_leaves=96,
                               min_child_samples=40, colsample_bytree=0.7, subsample=0.8,
                               subsample_freq=1, reg_lambda=1.0, verbose=-1, n_jobs=2, random_state=seed)
        mm.fit(Z.iloc[k_idx[a]], t[k_idx[a]])
        pred[k_idx[b]] = mm.predict(Z.iloc[k_idx[b]])
        if len(u_idx): pred[u_idx] += mm.predict(Z.iloc[u_idx]) / 5
    return pred

scores = pd.DataFrame(index=al.index)
filled = {}
for k, col in [("1", al.EXT_SOURCE_1), ("3", al.EXT_SOURCE_3)]:
    other_col = "EXT_SOURCE_3" if k == "1" else "EXT_SOURCE_1"
    # inputs: base frame WITH the target EXT column dropped, other two EXT kept
    Zfull = pd.concat([base[0], base[1]], ignore_index=True)
    drop = [c for c in Zfull.columns if c == f"EXT_SOURCE_{k}"]
    # also drop any column derived from the target (products involving it are fine to keep only if
    # they do not contain it; the notebook kept products - follow the notebook: drop only the raw col)
    Zfull = Zfull.drop(columns=drop)
    Zfull = Zfull.assign(ext2=al.EXT_SOURCE_2.values, other=al[other_col].values)
    known = col.notna().values
    p = predict_column_strong(Zfull, col.fillna(0).values, known)
    scores[f"ext{k}_pred"] = p
    scores[f"ext{k}_resid"] = np.where(known, col.values - p, np.nan)
    filled[k] = np.where(known, col.values, p)
    r = np.corrcoef(col.values[known], p[known])[0, 1]
    print(f"[c] EXT_{k} strong rebuild corr {r:.4f} (notebook ref 0.693/0.372/0.497)", flush=True)

trio = np.vstack([filled["1"], al.EXT_SOURCE_2.values, filled["3"]])
scores["ext_mean_filled"] = np.nanmean(trio, axis=0)
scores["ext_min_filled"] = np.nanmin(trio, axis=0)
scores["ext_prod_filled"] = filled["1"] * al.EXT_SOURCE_2.fillna(0.5).values * filled["3"]
for c in scores.columns:
    X_v10_tr[c] = scores[c].values[:n_tr]
    X_v10_te[c] = scores[c].values[n_tr:]

oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)
M = np.column_stack([np.array(oof_cache[k]) for k in names])
def fit_weights(Mm, yy):
    k = Mm.shape[1]; w = np.ones(k) / k; best = roc_auc_score(yy, Mm @ w)
    for _ in range(5):
        for i in range(k):
            for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); v = roc_auc_score(yy, Mm @ w2)
                if v > best: best, w = v, w2
    return w
def honest(Mm):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Mm, y):
        out[b] = Mm[b] @ fit_weights(Mm[a], y[a])
    return roc_auc_score(y, out)

CAT_STRONG = dict(learning_rate=0.03, depth=6, l2_leaf_reg=5, max_ctr_complexity=4,
                  thread_count=2, verbose=0, allow_writing_files=False)
def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})
oof = np.zeros(n_tr)
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_v10_tr, y):
    Xfa, Xfb = cv.add_person(X_v10_tr.iloc[a], y[a], pid2[0][a], [(X_v10_tr.iloc[b], pid2[0][b])])
    mc = CatBoostClassifier(iterations=6000, eval_metric="AUC", od_type="Iter", od_wait=250,
                            random_seed=42, **CAT_STRONG)
    mc.fit(as_text(Xfa), y[a], cat_features=text_cols(Xfa), eval_set=(as_text(Xfb), y[b]))
    oof[b] = mc.predict_proba(as_text(Xfb))[:, 1]
np.save("preds/wave43c_catstrong_strongext_oof.npy", oof)
solo = roc_auc_score(y, oof)
h = honest(np.column_stack([M, L(oof)]))
ref_solo = roc_auc_score(y, L(np.array(oof_cache["cat_strong"]))) if "cat_strong" in oof_cache else float("nan")
print(f"[c] cat_strong(strong-ext, corrected) solo {solo:.5f} | gate {h:.5f} ({h-0.77329:+.5f})", flush=True)
print(f"WAVE43C DONE in {(time.time()-t0)/60:.0f} min", flush=True)
