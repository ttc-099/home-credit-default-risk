# wave 12: domain-driven features (real lending behavior, not blind search)
# theme 1 CREDIT HUNGER: recency-weighted bureau inquiries (desperate shopping for credit)
# theme 2 BORROWING BEYOND THE PURCHASE: credit vs goods price (zero-downpayment / debt rollover behavior)
# theme 3 INCOME PLAUSIBILITY + SCORE TRAJECTORY: income vs occupation-norm (exaggeration), EXT disagreement direction
# theme 4 BURDEN MARGINS: disposable income per family head, stress ratios
# guards: baseline re-assert, try/except per theme, shape asserts, float32, int casts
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
RES = "wave12_results.csv"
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
X_bln = FR["bln"][0]
n_tr = len(y)
A = al.iloc[:n_tr].reset_index(drop=True)

QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, seed=42):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], pid2[0][a], [(X.iloc[b], pid2[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **QUICK)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, F, note=""):
    X2 = pd.concat([X_bln.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    assert X2.shape[0] == n_tr and X2.shape[1] == X_bln.shape[1] + F.shape[1]
    oof = quick_oof(X2)
    np.save(f"preds/wave12_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, roc_auc_score(y, oof), h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- theme 1: credit hunger (recency-weighted bureau inquiries) ----------
try:
    if "hunger" not in done:
        rq = {c: A[c].fillna(0).values.astype(np.float32) for c in
              ["AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR"]}
        inc = A["AMT_INCOME_TOTAL"].values.astype(np.float64)
        F = pd.DataFrame({
            "rq_recency": rq["AMT_REQ_CREDIT_BUREAU_HOUR"] * 50 + rq["AMT_REQ_CREDIT_BUREAU_MON"] * 12
                          + rq["AMT_REQ_CREDIT_BUREAU_QRT"] * 4 + rq["AMT_REQ_CREDIT_BUREAU_YEAR"],
            "rq_recent_any": ((rq["AMT_REQ_CREDIT_BUREAU_HOUR"] + rq["AMT_REQ_CREDIT_BUREAU_MON"]) > 0).astype(np.int8),
            "rq_mon": rq["AMT_REQ_CREDIT_BUREAU_MON"],
            "rq_per_income": (rq["AMT_REQ_CREDIT_BUREAU_YEAR"] + rq["AMT_REQ_CREDIT_BUREAU_QRT"] * 2) / np.maximum(inc, 1),
        })
        run("hunger", F.astype(np.float32), "recency-weighted bureau inquiries")
except Exception:
    print("[hunger] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- theme 2: borrowing beyond the purchase ----------
try:
    if "overborrow" not in done:
        goods = A["AMT_GOODS_PRICE"].values.astype(np.float64)
        credit = A["AMT_CREDIT"].values.astype(np.float64)
        F = pd.DataFrame({
            "dom_credit_over_goods": credit / np.maximum(goods, 1),
            "dom_credit_minus_goods": (credit - goods) / 1e6,
            "dom_goods_missing": np.isnan(goods).astype(np.int8),
            "dom_zero_downpayment": (credit >= goods * 0.99).astype(np.int8),
        })
        run("overborrow", F.astype(np.float32), "credit vs goods price behavior")
except Exception:
    print("[overborrow] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- theme 3: income plausibility + score trajectory ----------
try:
    if "plausibility" not in done:
        inc = A["AMT_INCOME_TOTAL"].values.astype(np.float64)
        grp = (A["OCCUPATION_TYPE"].fillna("NA").astype(str) + "|" + A["NAME_EDUCATION_TYPE"].astype(str)).values
        g = pd.DataFrame({"g": grp, "inc": inc, "y": y})
        stats = g.groupby("g")["inc"].agg(["mean", "std", "count"])
        m = pd.Series(grp).map(stats["mean"]).values
        s = pd.Series(grp).map(stats["std"]).values
        c = pd.Series(grp).map(stats["count"]).values
        # shrink toward global mean for small groups; OOF-discipline: group stats from full train only
        gm = inc.mean()
        z = (inc - m) / np.maximum(s, 1)
        z = np.where(c >= 50, z, z * 0.5)
        e1 = A["EXT_SOURCE_1"].values.astype(np.float64); e2 = A["EXT_SOURCE_2"].values.astype(np.float64); e3 = A["EXT_SOURCE_3"].values.astype(np.float64)
        def zs(v):
            mu, sd = np.nanmean(v), np.nanstd(v)
            return (v - mu) / sd
        F = pd.DataFrame({
            "income_z_occ_edu": np.clip(z, -5, 5),
            "ext2_minus_ext1": zs(e2) - zs(e1),
            "ext3_minus_ext1": zs(e3) - zs(e1),
            "ext2_minus_ext3": zs(e2) - zs(e3),
        })
        run("plausibility", F.astype(np.float32), "income vs occ-edu norm + EXT disagreement")
except Exception:
    print("[plausibility] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- theme 4: burden margins ----------
try:
    if "burden" not in done:
        inc = A["AMT_INCOME_TOTAL"].values.astype(np.float64)
        ann = A["AMT_ANNUITY"].fillna(0).values.astype(np.float64)
        fam = A["CNT_FAM_MEMBERS"].fillna(1).values.astype(np.float64)
        living = inc.min() / 2.5   # same convention as feats affordability
        disposable = inc - ann - living * fam
        F = pd.DataFrame({
            "disposable_per_head": disposable / fam,
            "annuity_share_of_disposable": ann / np.maximum(np.abs(disposable), 1),
            "neg_disposable": (disposable < 0).astype(np.int8),
            "income_per_head": inc / fam,
        })
        run("burden", F.astype(np.float32), "disposable per head + stress ratios")
except Exception:
    print("[burden] FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE12 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
