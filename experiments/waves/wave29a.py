# wave 29a: fixed re-run of the two crashed ranking-objective sections (A1 qid, A2 category dtype)
# runs beside the wave29 survivor (B, fold10 seeds). same guards, fresh log.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
KEEP_BAR = 0.0002
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])

def fit_weights(M, yy):
    k = M.shape[1]; w = np.ones(k) / k; best = roc_auc_score(yy, M @ w)
    for _ in range(5):
        for i in range(k):
            for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); v = roc_auc_score(yy, M @ w2)
                if v > best: best, w = v, w2
    return w

def honest(M):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = honest(M13)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

def gate(name, oof):
    assert oof.shape == (n_tr,)
    np.save(f"preds/wave29_{name}_oof.npy", oof)
    h = honest(np.column_stack([M13, L(oof)]))
    verdict = "KEEP" if h > BASELINE + KEEP_BAR else "drop"
    print(f"[{name}] solo {roc_auc_score(y, oof):.5f} | gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {verdict}", flush=True)

import gc
cache = pd.read_pickle("bag22_cache.pkl")
X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
del cache; gc.collect()
import cv
import xgboost as xgb
import lightgbm as lgb

rng = np.random.default_rng(29)

def qid_for(n, size=200, r=np.random.default_rng(42)):
    """query id per row: random chunks of ~size rows so each pairwise pool has both classes"""
    perm = r.permutation(n)
    n_g = n // size + (1 if n % size else 0)
    qid = np.empty(n, dtype=np.int64)
    for g, ix in enumerate(np.array_split(perm, n_g)):
        qid[ix] = g
    return qid, perm

# ---------- A1. xgboost rank:pairwise member (fixed: qid) ----------
try:
    oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln_tr, y):
        Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
        qa, pa = qid_for(len(a)); qb, pb = qid_for(len(b), r=np.random.default_rng(43))
        m = xgb.XGBRanker(objective="rank:pairwise", learning_rate=0.02, max_depth=4,
                          min_child_weight=5.0, subsample=0.8, colsample_bytree=0.3,
                          reg_lambda=10.0, n_estimators=1200, tree_method="hist",
                          n_jobs=2, random_state=42)
        m.fit(Xa.iloc[pa], y[a][pa], qid=qa[pa], eval_set=[(Xb.iloc[pb], y[b][pb])],
              eval_qid=[qb[pb]], verbose=False)
        oof[b] = m.predict(Xb)
    gate("xgb_rankpair", oof)
except Exception:
    print("[A1] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- A2. lightgbm lambdarank member (fixed: keep category dtype) ----------
try:
    oof = np.zeros(n_tr)
    cats = [c for c in X_bln_tr.columns if str(X_bln_tr[c].dtype) == "category"]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln_tr, y):
        Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
        qa, pa = qid_for(len(a), r=np.random.default_rng(44)); qb, pb = qid_for(len(b), r=np.random.default_rng(45))
        sizes_a = np.bincount(qa)[np.unique(qa)]
        dtr = lgb.Dataset(Xa.iloc[pa], label=y[a][pa], group=np.bincount(qa), categorical_feature=cats, free_raw_data=False)
        dv = lgb.Dataset(Xb.iloc[pb], label=y[b][pb], group=np.bincount(qb), categorical_feature=cats, free_raw_data=False)
        m = lgb.train(dict(objective="lambdarank", learning_rate=0.02, num_leaves=24,
                           min_data_in_leaf=200, feature_fraction=0.3, bagging_fraction=0.8,
                           bagging_freq=1, lambda_l2=10.0, max_bin=63, verbosity=-1,
                           label_gain=list(range(2))),
                      dtr, num_boost_round=1500, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict(Xb, num_iteration=m.best_iteration or 1500)
    gate("lgb_lambdarank", oof)
except Exception:
    print("[A2] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE29A DONE in {(time.time()-t0)/60:.0f} min", flush=True)
