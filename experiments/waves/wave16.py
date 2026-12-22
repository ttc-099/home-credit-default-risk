# wave 16: TabPFN foundation-model member (2025 DrivenData winner pattern)
# 5-fold honest OOF: per fold, TabPFN trained on a 10k stratified subsample of the training part,
# scores the full held fold. Top-40 features by gain. CPU. Gated as a candidate member.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave16_results.csv"
t0 = time.time()

y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)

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

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate()
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

def log_result(name, solo, honest, verdict, note=""):
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5) if solo else None,
                             honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict=verdict, note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    pd.concat([df, row], ignore_index=True).to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]
import gc
FR.pop("base", None)
del cache; gc.collect()
X_bln = FR["bln"][0]
n_tr = len(y)

import lightgbm as lgb
from exp_final import LGB_FINAL
# top-40 numeric features by gain
m40 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                         objective="binary", n_jobs=2, verbose=-1, random_state=3, **LGB_FINAL).fit(X_bln, y)
num_cols = list(X_bln.select_dtypes(include=[np.number]).columns)
imp = pd.Series(m40.feature_importances_, index=X_bln.columns)
TOP = [c for c in imp.sort_values(ascending=False).index if c in num_cols][:40]
X40 = X_bln[TOP].copy()
for c in X40.columns:
    X40[c] = X40[c].fillna(X40[c].median()).values
print(f"[feat] top-40 selected, shape {X40.shape}", flush=True)

try:
    from tabpfn import TabPFNClassifier
    oof = np.zeros(n_tr)
    rng = np.random.default_rng(0)
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X40, y)):
        # 10k stratified subsample of the training part
        pos_idx = a[y[a] == 1]; neg_idx = a[y[a] == 0]
        n_pos = min(len(pos_idx), 850); n_neg = 10000 - n_pos
        sub = np.concatenate([rng.choice(pos_idx, n_pos, replace=False),
                              rng.choice(neg_idx, n_neg, replace=False)])
        clf = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True, n_estimators=4)
        clf.fit(X40.iloc[sub].values, y[sub])
        oof[b] = clf.predict_proba(X40.iloc[b].values)[:, 1]
        print(f"[tabpfn] fold {f}: sub {len(sub)}, val auc {roc_auc_score(y[b], oof[b]):.5f} ({(time.time()-t0)/60:.0f}m)", flush=True)
    solo = roc_auc_score(y, oof)
    h = gate(oof)
    np.save("preds/wave16_tabpfn_oof.npy", oof)
    log_result("tabpfn_member", solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", "TabPFN v2 subsample-trained, top-40 feats")
except Exception:
    print("[tabpfn] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE16 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
