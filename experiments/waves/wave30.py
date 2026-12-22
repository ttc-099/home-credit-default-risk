# wave 30 calendar, quantization, and off-grid feature blocks judged on the fold10 reference
# A) calendar mod-7 residue block (the one genuinely new axis: weekday structure the trees cannot reach)
# Q1) loan-amount quantization residuals (term residual, continuous fractional parts)
# Q2) off-grid flags alone (pre-registered to separate new signal from the dead credit/goods ratio)
# skipped shift-invariant person key because it matches the existing phone person key (4701 groups)
#   (gender + birth-id gap + birth-registration gap, 4701 repeat groups in both) and the per-person
#   history features are already in every model. re-deriving it buys nothing.
# reference: fold10 member (QUICK config, 10-fold rs2025) solo OOF on plain bln = 0.77102
# pre-registered rule: a block is interesting if the member's solo OOF rises >= +0.0002;
#   anything in (0, +0.0002) is treated as noise and not gated further.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
REF_SOLO = 0.77102          # fold10 member on plain bln
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])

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

def honest(M):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = honest(M13)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

import gc
cache = pd.read_pickle("bag22_cache.pkl")
X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
del cache; gc.collect()

train = pd.read_csv("input/train.csv")
test = pd.read_csv("input/test.csv")
al = pd.concat([train.drop(columns="TARGET"), test], ignore_index=True)
assert len(al) == n_tr + len(test)

# ---------- build the blocks ----------
# A: mod-7 residues (weekday structure of the application process)
A = pd.DataFrame(index=al.index)
for c in ["DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"]:
    A[f"R7_{c}"] = ((-al[c]) % 7).astype(int).astype("category")
A["R7_ID_REG"] = ((al.DAYS_ID_PUBLISH - al.DAYS_REGISTRATION) % 7).astype(int).astype("category")
A_tr, A_te = A.iloc[:n_tr].reset_index(drop=True), A.iloc[n_tr:].reset_index(drop=True)

# Q1: quantization residuals (continuous)
Q1 = pd.DataFrame(index=al.index)
term = al.AMT_CREDIT / al.AMT_ANNUITY
Q1["TERM_NEAREST"] = (term / 6).round() * 6
Q1["TERM_RESID"] = term - Q1["TERM_NEAREST"]
Q1["CRED_MOD4500"] = (al.AMT_CREDIT % 4500) / 4500.0
Q1["CRED_MOD45000"] = (al.AMT_CREDIT % 45000) / 45000.0
Q1["RATE_AT_STD"] = (al.AMT_ANNUITY * Q1["TERM_NEAREST"] - al.AMT_CREDIT) / al.AMT_CREDIT
Q1_tr, Q1_te = Q1.iloc[:n_tr].reset_index(drop=True), Q1.iloc[n_tr:].reset_index(drop=True)

# Q2: off-grid flags only
Q2 = pd.DataFrame(index=al.index)
for m in (4500, 45000):
    Q2[f"CRED_OFFG{m}"] = ((al.AMT_CREDIT % m) != 0).astype(np.int8)
    Q2[f"GOODS_OFFG{m}"] = ((al.AMT_GOODS_PRICE % m) != 0).astype(np.int8)
Q2_tr, Q2_te = Q2.iloc[:n_tr].reset_index(drop=True), Q2.iloc[n_tr:].reset_index(drop=True)

# sanity print for calendar residue distributions
r = ((-al.DAYS_ID_PUBLISH) % 7).value_counts(normalize=True).sort_index().round(3).tolist()
rb = ((al.DAYS_ID_PUBLISH - al.DAYS_BIRTH) % 7).value_counts(normalize=True).sort_index().round(3).tolist()
print(f"[check] R7_ID_PUBLISH dist {r} | ID-BIRTH null {rb}", flush=True)
print(f"[check] off-grid credit 4500: {Q2['CRED_OFFG4500'].mean():.3f} | solo-ish default split "
      f"{train.TARGET[Q2['CRED_OFFG4500'].iloc[:n_tr] == 1].mean():.4f} vs {train.TARGET[Q2['CRED_OFFG4500'].iloc[:n_tr] == 0].mean():.4f}", flush=True)

import cv
import lightgbm as lgb
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", cat_smooth=50, min_data_per_group=100,
             verbose=-1, n_jobs=2)

def solo_with(block_tr, block_te, name):
    """10-fold rs2025 OOF of the QUICK member on bln + block, the fold10 reference config."""
    X = pd.concat([X_bln_tr, block_tr], axis=1)
    Xt = pd.concat([X_bln_te, block_te], axis=1)
    assert X.shape[0] == n_tr
    ptr, pte = pid2_tr, pid2_te
    oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(10, shuffle=True, random_state=2025).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], ptr[a], [(X.iloc[b], ptr[b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=2025, **QUICK)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    s = roc_auc_score(y, oof)
    np.save(f"preds/wave30_{name}_oof.npy", oof)
    verdict = "INTERESTING" if s >= REF_SOLO + 0.0002 else ("noise" if s > REF_SOLO else "negative")
    print(f"[{name}] solo {s:.5f} vs ref {REF_SOLO:.5f} ({s-REF_SOLO:+.5f}) -> {verdict} | {time.time()-t0:.0f}s", flush=True)
    if s >= REF_SOLO + 0.0002:
        h = honest(np.column_stack([M13, L(oof)]))
        print(f"[{name}] member gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
    return s

for nm, btr, bte in [("A_res", A_tr, A_te), ("Q1_resid", Q1_tr, Q1_te), ("Q2_flags", Q2_tr, Q2_te)]:
    try:
        solo_with(btr, bte, nm)
    except Exception:
        print(f"[{nm}] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE30 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
