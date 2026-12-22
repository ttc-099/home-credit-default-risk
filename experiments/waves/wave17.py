# wave 17: FLAML auto-ML member (time-boxed auto-search, honest outer 5-fold OOF, gated)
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
assert abs(b0 - BASELINE) < 0.0003

def log_result(name, solo, honest, note=""):
    verdict = "KEEP" if honest > BASELINE + 0.0002 else "drop"
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5), honest=round(honest, 5),
                             delta=round(honest - BASELINE, 5), verdict=verdict, note=note,
                             mins=round((time.time() - t0) / 60, 1))])
    RES = "wave17_results.csv"
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    pd.concat([df, row], ignore_index=True).to_csv(RES, index=False)
    print(f"[{name}] solo {solo:.5f} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]
import gc
FR.pop("base", None)
del cache; gc.collect()
X_bln = FR["bln"][0]
n_tr = len(y)

import cv

try:
    from flaml import AutoML
    oof = np.zeros(n_tr)
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X_bln, y)):
        Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
        am = AutoML()
        am.fit(Xa, y[a], task="classification", metric="roc_auc", time_budget=420,
               estimator_list=["lgbm", "xgboost"], eval_method="holdout", n_jobs=2, verbose=0,
               early_stop=True, seed=42 + f)
        oof[b] = am.predict_proba(Xb)[:, 1]
        print(f"[flaml] fold {f}: best {am.best_estimator} val-config auc ~{am.best_loss*-1:.5f} ({(time.time()-t0)/60:.0f}m)", flush=True)
    solo = roc_auc_score(y, oof)
    np.save("preds/wave17_flaml_oof.npy", oof)
    log_result("flaml_member", solo, gate(oof), "FLAML 420s/fold lgbm+xgb, outer 5-fold honest")
except Exception:
    print("[flaml] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE17 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
