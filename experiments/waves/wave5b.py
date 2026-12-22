# wave 5b: the two untested items from the data-scientist skill
# 1) class-imbalance handling: scale_pos_weight variants (never in any tuning axis before)
# 2) unsupervised cluster features: kmeans cluster id + distance on the numeric space
# guards: baseline re-assert, try/except per section, int casts, shape asserts
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback, subprocess
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# wait for wave5 (max 16 h)
def alive(pat):
    return subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True).stdout.strip() != ""
waited = 0
while alive("u wave5.py") and waited < 16 * 3600:
    time.sleep(120); waited += 120
print(f"wave5 released cpu after {waited/60:.0f} min", flush=True)

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave5b_results.csv"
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
    assert M.shape[0] == len(y)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate()
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT - verdicts from this run are void"

def log_result(name, solo, honest, verdict, note=""):
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5) if solo else None,
                             honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict=verdict, note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

done = set(pd.read_csv(RES)["name"].tolist()) if os.path.exists(RES) else set()

import lightgbm as lgb
import cv
from exp_final import LGB_FINAL

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
import gc
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache; gc.collect()

X_bln, Xt_bln = FR["bln"]
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, my_pid, seed=42, params=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y), f"{name}: oof length {len(oof)} != {len(y)}"
    np.save(f"preds/wave5b_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- 1. scale_pos_weight variants (class-imbalance row of the DS skill) ----------
try:
    pos = float(y.mean())
    for name, spw in [("spw3", 3.0), ("spw5", 5.0), ("spw_inv", (1 - pos) / pos)]:
        if name in done: continue
        p = dict(QUICK); p["scale_pos_weight"] = spw
        oof = quick_oof(X_bln, pid2, params=p)
        run(name, oof, roc_auc_score(y, oof), f"scale_pos_weight {spw:.2f}")
except Exception:
    print("[spw] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- 2. kmeans cluster features (unsupervised grouping row of the DS skill) ----------
try:
    if "kmeans_feat" not in done:
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.preprocessing import StandardScaler
        full = pd.concat([X_bln, Xt_bln], ignore_index=True)
        num_cols = [c for c in full.columns if str(full[c].dtype) != "category"]
        Z = StandardScaler().fit_transform(full[num_cols].fillna(full[num_cols].median()))
        assert Z.shape[0] == len(full) and np.isfinite(Z).all()
        for k in (12, 30):
            km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=4096, n_init=3)
            cl_all = km.fit_predict(Z).astype(np.int64)          # int64: cluster ids feed trees directly
            d_all = km.transform(Z).min(axis=1)
            F = pd.DataFrame({"km_cluster": cl_all, "km_dist": d_all.astype(np.float32)})
            X2 = pd.concat([X_bln.reset_index(drop=True), F.iloc[:len(y)].reset_index(drop=True)], axis=1)
            assert X2.shape[0] == len(y) and X2.shape[1] == X_bln.shape[1] + 2, f"kmeans concat {X2.shape}"
            oof = quick_oof(X2, pid2)
            run(f"kmeans{k}_feat", oof, roc_auc_score(y, oof), f"kmeans k={k} cluster id + dist")
except Exception:
    print("[kmeans] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE5B DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
