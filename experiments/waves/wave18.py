# wave 18: the integration wave - exploit every learning of the campaign
# A) gate the TabPFN member (its OOF should be complete when this starts)
# B) TabPFN-as-FEATURE member: feed TabPFN OOF probs into LightGBM (DrivenData 2025 winner pattern)
# C) FLAML config harvest: re-run FLAML once on a single split, capture its best configs,
#    build full-quality members with them (FLAML was +0.00012 with junk configs; tuned = more)
# D) mega-pool: 13 cache members + every new-family member -> multi-start honest gate
# guards: baseline re-assert, per-section try/except, shape asserts, wait on artifact file
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave18_results.csv"
t0 = time.time()

# wait for TabPFN OOF artifact (max 3 h)
while not os.path.exists("preds/wave16_tabpfn_oof.npy") and (time.time() - t0) < 6 * 3600:
    time.sleep(120)
print(f"[wait] tabpfn oof present: {os.path.exists('preds/wave16_tabpfn_oof.npy')}", flush=True)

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

def gate_M(M):
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    return gate_M(np.column_stack(cols))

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

new_members = {}

# ---------- A. gate the TabPFN member ----------
try:
    tp = np.load("preds/wave16_tabpfn_oof.npy")
    assert tp.shape == (n_tr,) and np.isfinite(tp).all()
    solo = roc_auc_score(y, tp)
    np.save("preds/wave18_tabpfn_member_oof.npy", tp)
    log_result("tabpfn_member", solo, gate(tp), "foundation model as blend member")
    new_members["tabpfn"] = L(tp)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. TabPFN as FEATURE (winner pattern) ----------
try:
    X2 = pd.concat([X_bln.reset_index(drop=True),
                    pd.DataFrame({"tabpfn_prob": tp.astype(np.float32)})], axis=1)
    assert X2.shape[0] == n_tr and X2.shape[1] == X_bln.shape[1] + 1
    oof = quick_oof(X2)
    np.save("preds/wave18_tabpfn_feat_oof.npy", oof)
    log_result("tabpfn_feat", roc_auc_score(y, oof), gate(oof), "TabPFN OOF probs as LGBM feature")
    new_members["tabpfn_feat"] = L(oof)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. FLAML config harvest + full-quality members ----------
try:
    from flaml import AutoML
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_bln, y))[0]
    Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
    am = AutoML()
    am.fit(Xa, y[a], task="classification", metric="roc_auc", time_budget=1500,
           estimator_list=["lgbm", "xgboost"], eval_method="holdout", n_jobs=2, verbose=0, seed=99)
    best_cfg = {est: am.best_config_for_estimator(est) for est in ["lgbm", "xgboost"] if am.best_config_for_estimator(est)}
    print("[flaml] harvested:", json.dumps({k: {kk: str(vv) for kk, vv in v.items()} for k, v in best_cfg.items()})[:400], flush=True)
    for est, cfg in best_cfg.items():
        keep = {}
        for k, v in cfg.items():
            if k in ("n_estimators", "num_leaves", "max_leaves", "learning_rate", "min_child_samples",
                     "colsample_bytree", "subsample", "reg_lambda", "reg_alpha", "max_depth", "min_child_weight"):
                keep[k] = int(v) if k in ("n_estimators", "num_leaves", "max_leaves", "min_child_samples", "max_depth", "min_child_weight") else float(v)
        if est == "lgbm":
            params = dict(QUICK); params.update(keep)
            if "max_leaves" in keep: params["num_leaves"] = max(2, keep["max_leaves"])
            oof = quick_oof(X_bln, seed=99, params=params)
        else:
            import xgboost as xgb
            oof = np.zeros(n_tr)
            for aa, bb in StratifiedKFold(5, shuffle=True, random_state=99).split(X_bln, y):
                XA, XB = cv.add_person(X_bln.iloc[aa], y[aa], pid2[0][aa], [(X_bln.iloc[bb], pid2[0][bb])])
                mx = xgb.XGBClassifier(n_estimators=6000, tree_method="hist", enable_categorical=True,
                                       eval_metric="auc", early_stopping_rounds=250, n_jobs=2,
                                       random_state=99, **{k: v for k, v in keep.items() if k != "n_estimators"})
                mx.fit(XA, y[aa], eval_set=[(XB, y[bb])], verbose=False)
                oof[bb] = mx.predict_proba(XB)[:, 1]
        np.save(f"preds/wave18_flamlcfg_{est}_oof.npy", oof)
        log_result(f"flamlcfg_{est}", roc_auc_score(y, oof), gate(oof), f"full-quality member from FLAML {est} config")
        new_members[f"flamlcfg_{est}"] = L(oof)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- D. mega-pool multi-start ----------
try:
    pool = {k: np.array(oof_cache[k]) for k in names}
    pool.update(new_members)
    Mp = np.column_stack([pool[k] for k in pool])
    # multi-start honest 5-fold
    def multistart(M, yy, restarts=12, seed=1):
        rng = np.random.default_rng(seed)
        def climb(w0, rounds=4):
            k = M.shape[1]; w = w0.copy(); best = roc_auc_score(yy, M @ w)
            for _ in range(rounds):
                for i in range(k):
                    for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                        w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                        if w2.sum() == 0: continue
                        w2 /= w2.sum(); v = roc_auc_score(yy, M @ w2)
                        if v > best: best, w = v, w2
            return w, best
        best_w, best = climb(np.ones(M.shape[1]) / M.shape[1])
        for r in range(restarts):
            w0 = rng.dirichlet(np.ones(M.shape[1]))
            zero = rng.random(M.shape[1]) < 0.5
            w0[zero] = 0.0
            if w0.sum() == 0: continue
            w0 /= w0.sum()
            w, v = climb(w0, 3)
            if v > best: best_w, best = w, v
        return best_w
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Mp, y):
        out[b] = Mp[b] @ multistart(Mp[a], y[a])
    h = roc_auc_score(y, out)
    log_result("megapool", None, h, f"13 cache + {len(new_members)} new-family members, multistart 5-fold")
except Exception:
    print("[D] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE18 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
