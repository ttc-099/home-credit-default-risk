# wave 29 fresh member families for the 0.777 push after the 5x2 audit
# A) ranking-objective members, the one never-judged model axis (xgb rank:pairwise, lgb lambdarank)
# B) extra seeds of the fold10 member (best solo of any quick member, decorrelated lineage)
# C) 5x2-robust refit of the v13 member weights (pure numpy, runs first, minutes)
# guards: baseline re-assert, per-section try/except, shape asserts, fresh log, lean cache
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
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
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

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

def honest(M, w_full=None):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        w = w_full if w_full is not None else fit_weights(M[a], y[a])
        out[b] = M[b] @ w
    return roc_auc_score(y, out), w

def gate(name, oof):
    assert oof.shape == (n_tr,)
    np.save(f"preds/wave29_{name}_oof.npy", oof)
    h, _ = honest(np.column_stack([M13, L(oof)]))
    verdict = "KEEP" if h > BASELINE + KEEP_BAR else "drop"
    print(f"[{name}] solo {roc_auc_score(y, oof):.5f} | gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {verdict}", flush=True)
    return h, verdict

b0, _ = honest(M13)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

# ---------- C. 5x2-robust member-weight refit (fast, numpy only) ----------
try:
    halves = []
    for s in range(5):
        for a, b in StratifiedKFold(2, shuffle=True, random_state=s).split(M13, y):
            halves.append((a, b))
    def score_5x2(w):
        vals = [roc_auc_score(y[ix], M13[ix] @ w) for a, b in halves for ix in (a, b)]
        return float(np.mean(vals))
    w0 = np.array([W[k] for k in names13]); w0 = w0 / w0.sum()
    best = score_5x2(w0); w = w0.copy()
    for _ in range(6):
        for i in range(len(w)):
            for step in [0.05, 0.02, 0.01, -0.01, -0.02, -0.05]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); v = score_5x2(w2)
                if v > best: best, w = v, w2
    print(f"[C] 5x2 score: current weights {score_5x2(w0):.5f} -> refit {best:.5f} ({best-score_5x2(w0):+.5f})", flush=True)
    print("[C] refit nonzero:", {names13[i]: round(float(x), 4) for i, x in enumerate(w) if x > 0.001}, flush=True)
    # full-oof check of the refit weights
    print(f"[C] full-oof auc: current {roc_auc_score(y, M13 @ w0):.5f} refit {roc_auc_score(y, M13 @ w):.5f}", flush=True)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- lean cache load for the training sections ----------
import gc
try:
    cache = pd.read_pickle("bag22_cache.pkl")   # bln pair + pid2, prepped 31 Oct
    X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
    pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
except Exception:
    cache = pd.read_pickle("feat_cache.pkl")
    FR = cache["frames"]; pid2 = cache["pid2"]
    FR.pop("base", None)
    for _k in FR:
        for _df in FR[_k]:
            for _c in _df.columns:
                if str(_df[_c].dtype) == "float64":
                    _df[_c] = _df[_c].astype(np.float32)
    X_bln_tr, X_bln_te = FR["bln"][0], FR["bln"][1]
    pid2_tr, pid2_te = pid2[0], pid2[1]
    pd.to_pickle({"X_tr": X_bln_tr, "X_te": X_bln_te, "pid_tr": pid2_tr, "pid_te": pid2_te}, "bag22_cache.pkl")
del cache; gc.collect()
print(f"[cache] bln {X_bln_tr.shape} + test {X_bln_te.shape} | {time.time()-t0:.0f}s", flush=True)

import cv
import xgboost as xgb
import lightgbm as lgb

# ---------- A1. xgboost rank:pairwise member ----------
try:
    oof = np.zeros(n_tr)
    rng = np.random.default_rng(29)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln_tr, y):
        Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
        # random query groups of ~200 rows so the pairwise loss sees a slice of both classes
        perm = rng.permutation(len(a))
        groups_a = np.full(len(a), 200); groups_a[-1] = len(a) - 200 * (len(a) // 200)
        perm_b = rng.permutation(len(b))
        groups_b = np.full(len(b), 200); groups_b[-1] = len(b) - 200 * (len(b) // 200)
        m = xgb.XGBRanker(objective="rank:pairwise", learning_rate=0.02, max_depth=4,
                          min_child_weight=5.0, subsample=0.8, colsample_bytree=0.3,
                          reg_lambda=10.0, n_estimators=1200, tree_method="hist",
                          n_jobs=2, random_state=42)
        m.fit(Xa.iloc[perm], y[a][perm], group=groups_a, eval_set=[(Xb.iloc[perm_b], y[b][perm_b])],
              eval_group=[groups_b], verbose=False)
        oof[b] = m.predict(Xb)
    gate("xgb_rankpair", oof)
except Exception:
    print("[A1] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- A2. lightgbm lambdarank member ----------
try:
    oof = np.zeros(n_tr)
    cats = [c for c in X_bln_tr.columns if str(X_bln_tr[c].dtype) == "category"]
    Xn = X_bln_tr.copy(); Xn[cats] = Xn[cats].astype(str)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xn, y):
        Xa, Xb = cv.add_person(Xn.iloc[a], y[a], pid2_tr[a], [(Xn.iloc[b], pid2_tr[b])])
        perm = rng.permutation(len(a)); perm_b = rng.permutation(len(b))
        ga = np.full(len(a), 200); ga[-1] = len(a) - 200 * (len(a) // 200)
        gb = np.full(len(b), 200); gb[-1] = len(b) - 200 * (len(b) // 200)
        dtr = lgb.Dataset(Xa.iloc[perm], label=y[a][perm], group=ga, categorical_feature=cats)
        dv = lgb.Dataset(Xb.iloc[perm_b], label=y[b][perm_b], group=gb, categorical_feature=cats)
        m = lgb.train(dict(objective="lambdarank", learning_rate=0.02, num_leaves=24,
                           min_data_in_leaf=200, feature_fraction=0.3, bagging_fraction=0.8,
                           bagging_freq=1, lambda_l2=10.0, max_bin=63, verbosity=-1),
                      dtr, num_boost_round=1500, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict(Xb, num_iteration=m.best_iteration or 1500)
    gate("lgb_lambdarank", oof)
except Exception:
    print("[A2] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. fold10 member, two more seeds ----------
try:
    QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
                 subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
                 max_bin=63, objective="binary", cat_smooth=50, min_data_per_group=100,
                 verbose=-1, n_jobs=2)
    for sd in (2026, 2027):
        oof = np.zeros(n_tr)
        for a, b in StratifiedKFold(10, shuffle=True, random_state=sd).split(X_bln_tr, y):
            Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=sd, **QUICK)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]
        gate(f"fold10_s{sd}", oof)
    # family mean of all three fold10 seeds judged together
    fam = np.mean([L(np.load("preds/wave15_fold10_member_oof.npy")),
                   L(np.load("preds/wave29_fold10_s2026_oof.npy")),
                   L(np.load("preds/wave29_fold10_s2027_oof.npy"))], 0)
    gate("fold10_fam3", fam)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE29 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
