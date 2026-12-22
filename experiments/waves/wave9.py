# wave 9: exhaust the twin/score-space front
# A) denoise refinements: bridge-rate sweep, prob-space mean, looser graphs (base+kids), kNN smoothing
# B) twin feature augmentation member (xentropy soft labels on averaged twin rows)
# C) twin feature denoise member (average twin-pair feature vectors)
# guards: baseline re-assert, try/except per section, shape asserts, int casts
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
BEST = 0.77447          # wave8 denoise_members_base - the number to beat
RES = "wave9_results.csv"
t0 = time.time()

y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)
Mraw = np.column_stack([np.array(oof_cache[k]) for k in names])
assert Mraw.shape[0] == len(y)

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

def gate_M(M):
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate_M(Mraw)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

def log_result(name, honest, note=""):
    row = pd.DataFrame([dict(name=name, honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             vs_best=round(honest - BEST, 5),
                             verdict="KEEP" if honest > BEST + 0.0002 else "drop",
                             note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] honest {honest:.5f} ({honest-BASELINE:+.5f}, vs best {honest-BEST:+.5f}) | {note}", flush=True)

cache_pk = pd.read_pickle("feat_cache.pkl"); al = cache_pk["al"]
pid2 = cache_pk["pid2"]; FR = cache_pk["frames"]
import gc
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache_pk; gc.collect()
X_bln = FR["bln"][0]
n_tr = len(y)

K_BASE = ((al["CODE_GENDER"].astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values[:n_tr])
K_KIDS = K_BASE + "_" + al["CNT_CHILDREN"].astype(int).astype(str).values[:n_tr]
pid_b = pd.factorize(pd.Series(K_BASE))[0]
pid_k = pd.factorize(pd.Series(K_KIDS))[0]

def denoise_rate(v, pid, r):
    """value = (1-r)*own + r*mean(other group members)"""
    df = pd.DataFrame({"pid": pid, "v": v})
    gsum = df.groupby("pid")["v"].transform("sum")
    gcnt = df["pid"].map(df["pid"].value_counts()).values.astype(float)
    own = df["v"].values
    other_mean = (gsum.values - own) / np.maximum(gcnt - 1, 1)
    out = np.where(gcnt > 1, (1 - r) * own + r * other_mean, own)
    assert out.shape == v.shape
    return out

try:
    # A1: bridge-rate sweep on member denoise (base key)
    for r in (0.35, 0.5, 0.65, 0.8):
        Md = Mraw.copy()
        for j in range(Mraw.shape[1]):
            Md[:, j] = denoise_rate(Md[:, j], pid_b, r)
        log_result(f"denoise_r{r}", gate_M(Md), f"member denoise base key r={r}")
    # A2: prob-space mean (r=0.5 equivalent) instead of logit-space
    Md = Mraw.copy()
    for j in range(Mraw.shape[1]):
        p = expit(Md[:, j])
        Md[:, j] = L(denoise_rate(p, pid_b, 0.5))
    log_result("denoise_probspace", gate_M(Md), "prob-space mean r=0.5")
    # A3: looser graph base+kids
    Md = Mraw.copy()
    for j in range(Mraw.shape[1]):
        Md[:, j] = denoise_rate(Md[:, j], pid_k, 0.5)
    log_result("denoise_base_kids", gate_M(Md), "base+kids graph r=0.5")
    # A4: combined graphs sequential base then kids
    Md = Mraw.copy()
    for j in range(Mraw.shape[1]):
        Md[:, j] = denoise_rate(denoise_rate(Md[:, j], pid_b, 0.5), pid_k, 0.3)
    log_result("denoise_seq_bk", gate_M(Md), "base r=.5 then kids r=.3")
except Exception:
    print("[A] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

try:
    # A5: kNN score smoothing (label-free), small strengths
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    Z = al[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].values[:n_tr]
    Z = StandardScaler().fit_transform(np.nan_to_num(Z, nan=0.0))
    nn = NearestNeighbors(n_neighbors=16, n_jobs=2).fit(Z)
    _, idx = nn.kneighbors(Z)
    own = idx[:, 0] == np.arange(n_tr)
    assert own.all(), "self must be first neighbor"
    bl = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Mraw, y):
        bl[b] = Mraw[b] @ fit_weights(Mraw[a], y[a])
    for k in (5, 15):
        nb_mean = bl[idx[:, 1:k + 1]].mean(axis=1)
        for s in (0.15, 0.3):
            out = (1 - s) * bl + s * nb_mean
            log_result(f"knnsmooth_k{k}_s{s}", roc_auc_score(y, out), f"score smoothing k={k} strength={s}")
except Exception:
    print("[A5] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

import lightgbm as lgb
import cv
from exp_final import LGB_FINAL
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)
def quick_oof(X, seed=42, params=None, labels=None, weights=None):
    yy = y if labels is None else labels
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yy):
        Xa, Xb = cv.add_person(X.iloc[a], yy[a], pid2[0][a], [(X.iloc[b], pid2[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, yy[a], sample_weight=weights[a] if weights is not None else None,
              eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def gate_oof(oof):
    M = np.column_stack([np.array(oof_cache[k]) for k in names] + [L(np.asarray(oof))])
    return gate_M(M)

# twin pair index on train
dfp = pd.DataFrame({"pid": pid_b})
dfp["row"] = np.arange(n_tr)
groups = [g["row"].values for _, g in dfp.groupby("pid") if len(g) > 1]

try:
    # B: twin feature augmentation (xentropy soft labels on averaged twin rows)
    pairs = [g[:2] for g in groups if len(g) == 2]     # use clean pairs only
    i1 = np.array([p[0] for p in pairs]); i2 = np.array([p[1] for p in pairs])
    num_cols = [c for c in X_bln.columns if str(X_bln[c].dtype) != "category" and str(X_bln[c].dtype) != "object"]
    Xavg = X_bln.iloc[i1].reset_index(drop=True).copy()
    Xavg[num_cols] = ((X_bln.iloc[i1][num_cols].values + X_bln.iloc[i2][num_cols].values) / 2)
    Xaug = pd.concat([X_bln, Xavg], ignore_index=True)
    ysoft = np.concatenate([y, (y[i1] + y[i2]) / 2.0])
    w = np.concatenate([np.ones(n_tr), np.full(len(i1), 0.5)])
    assert Xaug.shape[0] == len(ysoft) == len(w)
    p = dict(QUICK); p.update(objective="xentropy")
    oof = quick_oof(Xaug, params=p, labels=ysoft, weights=w)
    h = gate_oof(oof)
    log_result("twin_augment", h, f"{len(i1)} averaged twin rows, soft labels, w=0.5")
except Exception:
    print("[B] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

try:
    # C: twin feature denoise (average twin-pair feature vectors)
    Xd = X_bln.copy()
    for g in groups:
        if len(g) != 2: continue
        m = (Xd.iloc[g[0]][num_cols].values + Xd.iloc[g[1]][num_cols].values) / 2
        Xd.iloc[g[0], Xd.columns.get_indexer(num_cols)] = m
        Xd.iloc[g[1], Xd.columns.get_indexer(num_cols)] = m
    oof = quick_oof(Xd)
    h = gate_oof(oof)
    log_result("twin_feat_denoise", h, "twin-pair feature vectors averaged")
except Exception:
    print("[C] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE9 DONE in %.1f min" % ((time.time() - t0) / 60), flush=True)
