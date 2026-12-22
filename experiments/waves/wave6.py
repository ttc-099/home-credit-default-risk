# wave 6: exhaustive pairwise crossings of the top-20 features (products + ratios)
# steps: train once for gain importances -> top-20 numeric cols -> 190 pairs x {prod, ratio, inv-ratio}
#        -> drop near-duplicates of existing cols -> rank by univariate AUC -> gate top-K blobs
# guards: baseline re-assert, try/except per section, shape asserts, float32, ratio eps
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
RES = "wave6_results.csv"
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
FR = cache["frames"]; pid2 = cache["pid2"]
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

def quick_oof(X, seed=42, params=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], pid2[0][a], [(X.iloc[b], pid2[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y), f"{name}: oof length {len(oof)} != {len(y)}"
    np.save(f"preds/wave6_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- 1. top-20 numeric features by gain importance ----------
imp_src, imp = None, None
try:
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=7).split(X_bln, y))[0]
    Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
    m = lgb.LGBMClassifier(n_estimators=6000, random_state=7, **QUICK)
    m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
          callbacks=[lgb.early_stopping(250, verbose=False)])
    imp = pd.Series(m.feature_importances_, index=Xa.columns).sort_values(ascending=False)
    num_cols = list(X_bln.select_dtypes(include=[np.number]).columns)
    top = [c for c in imp.index if c in num_cols][:20]
    print("[imp] top-20 numeric:", top, flush=True)
except Exception:
    print("[imp] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- 2. build all crossings, dedupe, rank, gate blobs ----------
if imp is not None:
    try:
        EPS = 1e-9
        base = X_bln[top].copy()
        feats = {}
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a_, b_ = top[i], top[j]
                va, vb = base[a_].values.astype(np.float64), base[b_].values.astype(np.float64)
                feats[f"{a_}__x__{b_}"] = (va * vb).astype(np.float32)
                feats[f"{a_}__r__{b_}"] = (va / (np.abs(vb) + EPS)).astype(np.float32)
                feats[f"{b_}__r__{a_}"] = (vb / (np.abs(va) + EPS)).astype(np.float32)
        C = pd.DataFrame(feats)
        assert C.shape[0] == len(y) and C.shape[1] == 190 * 3
        # dedupe vs existing columns (|corr| > 0.999 on a 20k sample)
        rng = np.random.default_rng(0); smp = rng.choice(len(y), 20000, replace=False)
        keep = []
        existing = X_bln.iloc[smp].select_dtypes(include=[np.number])
        for c in C.columns:
            cs = C[c].iloc[smp]
            cs = cs.fillna(cs.median())
            r = existing.corrwith(cs).abs().max()
            if not np.isfinite(r) or r < 0.999:
                keep.append(c)
        print(f"[cross] built {C.shape[1]}, kept after dedupe {len(keep)}", flush=True)
        # rank by univariate AUC distance from 0.5
        scores = {}
        for c in keep:
            v = C[c].fillna(C[c].median()).values
            scores[c] = abs(roc_auc_score(y, v) - 0.5)
        rank = sorted(scores, key=scores.get, reverse=True)
        print("[cross] top crossings:", [(c, round(scores[c], 4)) for c in rank[:10]], flush=True)

        variants = [("cross_top50", rank[:50]),
                    ("cross_top100", rank[:100]),
                    ("cross_prod50", [c for c in rank if "__x__" in c][:50])]
        for name, cols in variants:
            if name in done: continue
            assert 0 < len(cols) <= 150
            X2 = pd.concat([X_bln.reset_index(drop=True), C[cols].reset_index(drop=True)], axis=1)
            assert X2.shape[0] == len(y) and X2.shape[1] == X_bln.shape[1] + len(cols)
            oof = quick_oof(X2)
            run(name, oof, roc_auc_score(y, oof), f"{len(cols)} crossings, best uni-auc {scores[cols[0]]:.4f}")
    except Exception:
        print("[cross] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE6 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
