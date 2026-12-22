# wave 11: evidence-driven treatments from the wave10 diagnosis
# 1) segment-targeted interaction features (housing/occupation weak segments)
# 2) specialist member trained only on weak-segment rows
# 3) twin-agreement sample weighting (downweight disagreeing twin labels)
# 4) ledger closure: goss (subsample removed) and extra_trees
# guards: baseline re-assert, try/except per section, shape asserts, int casts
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
RES = "wave11_results.csv"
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
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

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
n_tr = len(y)
A = al.iloc[:n_tr]

QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, seed=42, params=None, weights=None, train_mask=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        if train_mask is not None:
            a = a[train_mask[a]]
        Xa, Xb = cv.add_person(X.iloc[a], y[a], pid2[0][a], [(X.iloc[b], pid2[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], sample_weight=weights[a] if weights is not None else None,
              eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y)
    np.save(f"preds/wave11_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# weak-segment masks from wave10 (stable deficits)
HOUSING = A["NAME_HOUSING_TYPE"].fillna("NA")
OCC = A["OCCUPATION_TYPE"].fillna("NA")
weak_housing = HOUSING.isin(["Office apartment", "Rented apartment"]).values
weak_occ = OCC.isin(["Low-skill Laborers", "Drivers", "Core staff", "Laborers"]).values
weak_org = al.iloc[:n_tr]["ORGANIZATION_TYPE"].isin(["Transport: type 4", "Construction"]).values if "ORGANIZATION_TYPE" in A.columns else np.zeros(n_tr, bool)
weak_any = weak_housing | weak_occ | weak_org
print(f"[seg] weak housing {weak_housing.sum()} | weak occ {weak_occ.sum()} | weak org {weak_org.sum()} | any {weak_any.sum()}", flush=True)

try:
    # 1. segment-targeted interactions
    if "seg_interact" not in done:
        inc = A["AMT_INCOME_TOTAL"].values
        credit = A["AMT_CREDIT"].values
        age = (-A["DAYS_BIRTH"] / 365.25).values
        extm = A[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1).values
        F = pd.DataFrame({
            "weak_housing": weak_housing.astype(np.int8),
            "weak_occ": weak_occ.astype(np.int8),
            "wh_x_age": weak_housing * age,
            "wh_x_credit_ratio": weak_housing * (credit / np.maximum(inc, 1)),
            "wo_x_inc_log": weak_occ * np.log1p(inc.clip(0)),
            "wo_x_extm": weak_occ * np.nan_to_num(extm),
            "occ3_x_extm": OCC.str[:3].factorize()[0] * 0 + np.nan_to_num(extm),   # placeholder replaced below
        })
        F = F.drop(columns=["occ3_x_extm"])
        F["housing_x_extm"] = HOUSING.factorize()[0].astype(np.float32) * np.nan_to_num(extm).astype(np.float32)
        X2 = pd.concat([X_bln.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
        assert X2.shape[0] == n_tr and X2.shape[1] == X_bln.shape[1] + F.shape[1]
        oof = quick_oof(X2)
        run("seg_interact", oof, roc_auc_score(y, oof), "weak-segment flags + interactions")
except Exception:
    print("[1] FAILED:\n" + traceback.format_exc(), flush=True)

try:
    # 2. specialist member trained only on weak-segment rows
    if "seg_specialist" not in done:
        oof = quick_oof(X_bln, train_mask=weak_any)
        run("seg_specialist", oof, roc_auc_score(y, oof), f"trained on {int(weak_any.sum())} weak rows only")
except Exception:
    print("[2] FAILED:\n" + traceback.format_exc(), flush=True)

try:
    # 3. twin-agreement sample weighting
    if "twin_weight" not in done:
        K_BASE = ((al["CODE_GENDER"].astype(str) + "_"
                   + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
                   + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values[:n_tr])
        pid_b = pd.factorize(pd.Series(K_BASE))[0]
        df = pd.DataFrame({"pid": pid_b, "y": y})
        gsum = df.groupby("pid")["y"].transform("sum")
        gcnt = df["pid"].map(df["pid"].value_counts()).values.astype(float)
        disagree = (gcnt > 1) & ((gsum.values == 0) | (gsum.values == gcnt))
        w = np.where(disagree, 0.5, 1.0)
        print(f"[twinw] disagreeing-twin rows {int(disagree.sum())} (downweighted 0.5)", flush=True)
        oof = quick_oof(X_bln, weights=w)
        run("twin_weight", oof, roc_auc_score(y, oof), "twin-disagree rows downweighted 0.5")
except Exception:
    print("[3] FAILED:\n" + traceback.format_exc(), flush=True)

try:
    # 4. ledger closure: goss and extra_trees
    if "goss_member" not in done:
        p = {k: v for k, v in QUICK.items() if k not in ("subsample", "subsample_freq")}
        p.update(boosting="goss")
        oof = quick_oof(X_bln, params=p)
        run("goss_member", oof, roc_auc_score(y, oof), "goss (subsample removed)")
    if "extratrees_member" not in done:
        p = dict(QUICK); p.update(extra_trees=True)
        oof = quick_oof(X_bln, params=p)
        run("extratrees_member", oof, roc_auc_score(y, oof), "extra_trees splits")
except Exception:
    print("[4] FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE11 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
