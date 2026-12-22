# wave 15: winner-pattern fronts
# A) raw-feature restacking (1st-place L3 pattern: meta predictions + raw columns into a shallow regularized model)
# B) fold-diversity member (10-fold CV, fresh seed lineage - decorrelates fold noise from the seed-42 5-fold family)
# guards: baseline re-assert, try/except per section, shape asserts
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
RES = "wave15_results.csv"
t0 = time.time()

y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names])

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

def run(name, oof, solo, note=""):
    assert len(oof) == len(y)
    np.save(f"preds/wave15_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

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
X_bln = FR["bln"][0]
n_tr = len(y)
A = al.iloc[:n_tr].reset_index(drop=True)

import lightgbm as lgb
import cv
from exp_final import LGB_FINAL
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

# ---------- A. raw-feature restacking (1st-place L3 pattern) ----------
try:
    if "raw_restack" not in set(pd.read_csv(RES)["name"]) if os.path.exists(RES) else True:
        raw = pd.DataFrame({
            "r_inc_log": np.log1p(A["AMT_INCOME_TOTAL"].values.astype(np.float64)),
            "r_credit_log": np.log1p(A["AMT_CREDIT"].values.astype(np.float64)),
            "r_annuity_log": np.log1p(A["AMT_ANNUITY"].fillna(0).values.astype(np.float64)),
            "r_age": (-A["DAYS_BIRTH"] / 365.25).values,
            "r_ext1": A["EXT_SOURCE_1"].values, "r_ext2": A["EXT_SOURCE_2"].values, "r_ext3": A["EXT_SOURCE_3"].values,
            "r_credit_annuity": (A["AMT_CREDIT"] / A["AMT_ANNUITY"].clip(lower=1)).values,
        }).astype(np.float32)
        META = np.column_stack([M13, raw.values])
        assert META.shape[0] == n_tr and META.shape[1] == 13 + raw.shape[1]
        oof = np.zeros(n_tr)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=99).split(META, y):
            st = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=1000,
                                    reg_lambda=20.0, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                                    objective="binary", n_jobs=2, verbose=-1, random_state=99, **LGB_FINAL)
            st.fit(META[a], y[a])
            oof[b] = st.predict_proba(META[b])[:, 1]
        run("raw_restack", oof, roc_auc_score(y, oof), "shallow LGBM on 13 member OOFs + 8 raw cols")
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. fold-diversity member (10-fold, fresh seed lineage) ----------
try:
    if True:
        oof = np.zeros(n_tr)
        for a, b in StratifiedKFold(10, shuffle=True, random_state=2025).split(X_bln, y):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=2025, **QUICK)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]
        run("fold10_member", oof, roc_auc_score(y, oof), "QUICK config, 10-fold seed-2025 lineage")
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE15 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
