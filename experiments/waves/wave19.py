# wave 19: the loop continues - FLAML harvest (fixed) + TabPFN ensemble-of-2
# A) FLAML config harvest: 25-min search on a big split incl. catboost, then full-quality members
# B) TabPFN ensemble member: n_estimators=2 with the lean ckpt (better-averaged foundation preds)
# guards: baseline re-assert, per-section try/except, shape asserts, pruner-proof paths
_WS = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import pandas as pd

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave19_results.csv"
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
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache; gc.collect()
X_bln = FR["bln"][0]
n_tr = len(y)

import lightgbm as lgb
import cv
from exp_final import LGB_FINAL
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
    assert len(oof) == n_tr
    return oof

# ---------- A. FLAML harvest + full-quality members ----------
try:
    from flaml import AutoML
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_bln, y))[0]
    Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
    am = AutoML()
    am.fit(Xa, y[a], task="classification", metric="roc_auc", time_budget=1500,
           estimator_list=["lgbm", "xgboost", "catboost"], eval_method="holdout", n_jobs=2, verbose=0, seed=99)
    print("[flaml] best:", am.best_estimator, str(am.best_config)[:200], flush=True)
    best_all = am.best_config_per_estimator or {}
    for est, cfg in best_all.items():
        if not cfg: continue
        keep = {}
        for k, v in cfg.items():
            if k in ("n_estimators", "num_leaves", "max_leaves", "learning_rate", "min_child_samples",
                     "colsample_bytree", "subsample", "reg_lambda", "reg_alpha", "max_depth",
                     "min_child_weight", "max_bin"):
                keep[k] = int(v) if k in ("n_estimators", "num_leaves", "max_leaves", "min_child_samples", "max_depth", "min_child_weight", "max_bin") else float(v)
        if est == "lgbm":
            params = dict(QUICK); keep.pop("n_estimators", None); params.update(keep)
            if "max_leaves" in keep: params["num_leaves"] = max(2, keep["max_leaves"])
            oof = quick_oof(X_bln, seed=99, params=params)
        elif est == "xgboost":
            import xgboost as xgb
            oof = np.zeros(n_tr)
            for aa, bb in StratifiedKFold(5, shuffle=True, random_state=99).split(X_bln, y):
                XA, XB = cv.add_person(X_bln.iloc[aa], y[aa], pid2[0][aa], [(X_bln.iloc[bb], pid2[0][bb])])
                mx = xgb.XGBClassifier(n_estimators=6000, tree_method="hist", enable_categorical=True,
                                       eval_metric="auc", early_stopping_rounds=250, n_jobs=2,
                                       random_state=99, **{k: v for k, v in keep.items() if k != "n_estimators"})
                mx.fit(XA, y[aa], eval_set=[(XB, y[bb])], verbose=False)
                oof[bb] = mx.predict_proba(XB)[:, 1]
        else:
            from catboost import CatBoostClassifier
            cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]
            oof = np.zeros(n_tr)
            for aa, bb in StratifiedKFold(5, shuffle=True, random_state=99).split(X_bln, y):
                XA, XB = cv.add_person(X_bln.iloc[aa], y[aa], pid2[0][aa], [(X_bln.iloc[bb], pid2[0][bb])])
                mc = CatBoostClassifier(iterations=keep.get("n_estimators", 4000),
                                        learning_rate=keep.get("learning_rate", 0.03),
                                        depth=keep.get("max_depth", 6), eval_metric="AUC",
                                        early_stopping_rounds=250, verbose=False, random_seed=99)
                XA2 = XA.copy(); XB2 = XB.copy()
                for c in cats:
                    XA2[c] = XA2[c].astype(str); XB2[c] = XB2[c].astype(str)
                mc.fit(XA2, y[aa], cat_features=cats, eval_set=(XB2, y[bb]))
                oof[bb] = mc.predict_proba(XB2)[:, 1]
        np.save(f"preds/wave19_flamlcfg_{est}_oof.npy", oof)
        log_result(f"flamlcfg_{est}", roc_auc_score(y, oof), gate(oof), f"full member from FLAML {est} config")
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. TabPFN ensemble-of-2 member ----------
try:
    if not os.path.exists("preds/wave19_tabpfn2_oof.npy"):
        from tabpfn import TabPFNClassifier
        X40 = np.load("preds/wave16_X40.npy")
        splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X40, y))
        oof = np.zeros(n_tr)
        done = set()
        if os.path.exists("preds/wave19_tabpfn2_part.npy"):
            part = np.load("preds/wave19_tabpfn2_part.npy")
            for f, (a, b) in enumerate(splits):
                if (part[b] >= 0).all():
                    oof[b] = part[b]; done.add(f)
        print(f"[tabpfn2] resume folds: {sorted(done)}", flush=True)
        rng = np.random.default_rng(0)
        for f, (a, b) in enumerate(splits):
            if f in done: continue
            pos_idx = a[y[a] == 1]; neg_idx = a[y[a] == 0]
            n_pos = min(len(pos_idx), 420); n_neg = 5000 - n_pos
            sub = np.concatenate([rng.choice(pos_idx, n_pos, replace=False),
                                  rng.choice(neg_idx, n_neg, replace=False)])
            clf = TabPFNClassifier(model_path=f"{_WS}/tabpfn_models/hf/hub/models--Prior-Labs--TabPFN-v2-clf/snapshots/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier-v2_default.ckpt",
                                   device="cpu", ignore_pretraining_limits=True, n_estimators=2,
                                   memory_saving_mode=True, n_jobs=1, n_preprocessing_jobs=1,
                                   keep_cache_on_device=False)
            clf.fit(X40[sub], y[sub])
            for start in range(0, len(b), 4000):
                chunk = b[start:start + 4000]
                oof[chunk] = clf.predict_proba(X40[chunk])[:, 1]
                gc.collect()
            del clf; gc.collect()
            part = oof.copy()
            for g, (aa, bb) in enumerate(splits):
                if g > f: part[bb] = -1
            np.save("preds/wave19_tabpfn2_part.npy", part)
            print(f"[tabpfn2] fold {f} done, val auc {roc_auc_score(y[b], oof[b]):.5f} ({(time.time()-t0)/60:.0f}m)", flush=True)
        np.save("preds/wave19_tabpfn2_oof.npy", oof)
    tp2o = np.load("preds/wave19_tabpfn2_oof.npy")
    log_result("tabpfn2_member", roc_auc_score(y, tp2o), gate(tp2o), "TabPFN ensemble-of-2, lean ckpt")
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE19 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
