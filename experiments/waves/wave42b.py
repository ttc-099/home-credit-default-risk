# wave 42b: rerun section B only (annuity residual), with the dtype fix
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

os.environ.setdefault("OMP_NUM_THREADS", "2")
import lightgbm as lgb
import cv
from scipy.special import logit
L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))

BASELINE = 0.77329
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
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

fc = pd.read_pickle("feat_cache.pkl")
al = fc["al"]
base_cols = [c for c in al.columns if c not in ("TARGET", "SK_ID_CURR", "AMT_ANNUITY")]
Z = al[base_cols].copy()
for c in Z.columns:
    if Z[c].dtype == object or str(Z[c].dtype) in ("string", "str"):
        Z[c] = Z[c].astype("category")
tgt = np.log1p(al.AMT_ANNUITY.fillna(al.AMT_ANNUITY.median()).values)
known = al.AMT_ANNUITY.notna().values
bins = pd.qcut(tgt, 50, labels=False, duplicates="drop")
pred = np.zeros(len(Z))
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(Z)), bins):
    mr = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=2)
    Za = Z.iloc[a].copy(); Za = Za[known[a]]
    mr.fit(Za, tgt[a][known[a]])
    pred[b] = mr.predict(Z.iloc[b])
resid = np.where(known, tgt - pred, np.nan)
print(f"[B] annuity pred corr {np.corrcoef(tgt[known], pred[known])[0,1]:.4f}", flush=True)

cache = pd.read_pickle("bag22_cache.pkl")
Xb, Xt = cache["Xtr"], cache["Xte"]; ptr, pte = cache["pid_tr"], cache["pid_te"]
del cache
Xb = Xb.copy(); Xt = Xt.copy()
Xb["ann_resid"] = resid[:n_tr]; Xt["ann_resid"] = resid[n_tr:]
Xb["ann_pred"] = pred[:n_tr]; Xt["ann_pred"] = pred[n_tr:]
PHONE_LGB = dict(objective="binary", learning_rate=0.015, num_leaves=24, min_child_samples=200,
                 colsample_bytree=0.25, subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0,
                 min_split_gain=0.0, max_bin=63, cat_smooth=100.0, min_data_per_group=50,
                 verbose=-1, n_jobs=2)
oof = np.zeros(n_tr)
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xb, y):
    Xa, Xb_ = cv.add_person(Xb.iloc[a], y[a], ptr[a], [(Xb.iloc[b], ptr[b])])
    m = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **PHONE_LGB)
    m.fit(Xa, y[a], eval_set=[(Xb_, y[b])], eval_metric="auc",
          callbacks=[lgb.early_stopping(250, verbose=False)])
    oof[b] = m.predict_proba(Xb_)[:, 1]
np.save("preds/wave42b_annresid_phone_oof.npy", oof)
solo_new = roc_auc_score(y, oof)
solo_ref = roc_auc_score(y, L(np.array(oof_cache["phone_lgb"])))
h = honest(np.column_stack([M, L(oof)]))
print(f"[B] phone solo with ann-resid {solo_new:.5f} vs ref {solo_ref:.5f} | gate {h:.5f} "
      f"({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
print(f"WAVE42B DONE in {(time.time()-t0)/60:.0f} min", flush=True)
