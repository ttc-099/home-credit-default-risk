# judge v14 candidates (6-seed dominants plus tuned catboost) on the honest gate vs v13 0.77329
# then two extended pools: + leftover tuned trials (t14/t16/dae), + caruana greedy over everything
import warnings; warnings.filterwarnings("ignore")
import os, json
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))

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
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

P = lambda n: f"preds/{n}"
def member(names_files):
    oofs = [n for n in names_files if n.endswith(".npz") and os.path.exists(P(n))]
    if not oofs: return None
    return np.mean([L(np.load(P(n))["oof"]) for n in oofs], 0)

S = [42, 7, 2024]; S6 = S + [13, 99, 777]

# v13 baseline members (from cache, identical numbers)
MEM = {k: np.array(v) for k, v in oof_cache.items()}

# v14 upgrades: replace 3-seed members with 6-seed, add tuned_cat
v14 = dict(MEM)
for label, base, extra in [
    ("tuned_xgb", [f"tuned_xgb_t9_s{s}.npz" for s in S], [f"tunedxgb_v14_s{s}.npz" for s in (13, 99, 777)]),
    ("tuned_lgb", [f"tuned_lgb_t20_s{s}.npz" for s in S], [f"tunedlgb_v14_s{s}.npz" for s in (13, 99, 777)]),
    ("phone_lgb", [f"lgb_v13_phone_s{s}.npz" for s in S], [f"phonelgb_v14_s{s}.npz" for s in (13, 99, 777)]),
]:
    m = member(base + extra)
    if m is not None:
        v14[label] = m
        print(f"{label} 6-seed OOF {roc_auc_score(y, m):.5f}")
tc = member([f"cat_v14_tuned_s{s}.npz" for s in S])
if tc is not None:
    v14["tuned_cat"] = tc
    print(f"tuned_cat OOF {roc_auc_score(y, tc):.5f}")

n13 = list(MEM); M13 = np.column_stack([MEM[k] for k in n13])
print(f"v13 honest {honest(M13):.5f} (expect 0.77329)")
n14 = list(v14); M14 = np.column_stack([v14[k] for k in n14])
h14 = honest(M14)
w14 = fit_weights(M14, y)
print(f"v14 honest {h14:.5f} | fitted {roc_auc_score(y, M14 @ w14):.5f}")
print("v14 weights:", {k: round(float(v), 3) for k, v in zip(n14, w14) if v > 0})

# extended: add the leftover tuned trials as extra members
ext = dict(v14)
for label, files in [
    ("xgb_t14", [f"tuned_xgb_t14_s{s}.npz" for s in S]),
    ("lgb_t16", [f"tuned_lgb_t16_s{s}.npz" for s in S]),
    ("lgb_dae", ["tuned_lgb_dae_s42.npz"]),
]:
    m = member(files)
    if m is not None:
        ext[label] = m
        print(f"{label} OOF {roc_auc_score(y, m):.5f}")
ne = list(ext); Me = np.column_stack([ext[k] for k in ne])
print(f"v14+trials honest {honest(Me):.5f} | fitted {roc_auc_score(y, Me @ fit_weights(Me, y)):.5f}")

# caruana greedy over every OOF in the pool (v13 + v14 members + trials + sweep finds)
pool = dict(ext)
for f in sorted(os.listdir("preds")):
    if f.startswith("sweep_") and f.endswith("_oof.npy"):
        pool[f[6:-8]] = L(np.load(P(f)))
keys = [k for k in pool if pool[k] is not None]
Pm = np.column_stack([pool[k] for k in keys])
out = np.zeros(len(y))
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Pm, y):
    idx = np.zeros(Pm.shape[1]); cur = np.zeros(len(a)); best = 0
    for it in range(60):
        cands = (cur[:, None] * it + Pm[a]) / (it + 1)
        aucs = np.array([roc_auc_score(y[a], c) for c in cands.T])
        j = int(np.argmax(aucs))
        if it > 5 and aucs[j] <= best: break
        best = aucs[j]; cur = (cur * it + Pm[a, j]) / (it + 1); idx[j] += 1
    out[b] = Pm[b] @ (idx / max(idx.sum(), 1))
print(f"caruana honest {roc_auc_score(y, out):.5f} | pool {len(keys)} members")
