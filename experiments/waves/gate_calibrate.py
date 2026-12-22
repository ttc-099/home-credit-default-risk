# baseline calibration for rebuilding the v13 blend gate from cached OOF predictions
# must reproduce fitted 0.77337 / honest 0.77329 from the laptop before any sweep result is trusted
import warnings; warnings.filterwarnings("ignore")
import os, json
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
S = [42, 7, 2024]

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

MEM = {
    "v10_lgb": [f"v10_lgb_s{s}" for s in S], "v10_cat": [f"v10_cat_s{s}" for s in S],
    "v10_xgb": [f"v10_xgb_s{s}" for s in S], "v8_cat": [f"v8_cat_s{s}" for s in S],
    "v8_xgb": [f"v8_xgb_s{s}" for s in S], "BLN_lgb": [f"lgb_v11_BLN_s{s}" for s in S],
    "cat_strong": [m for m in [f"cat_strong_c4_lr0.03_s{s}" for s in S] if os.path.exists(f"preds/{m}.npz")],
    "knn_lgb": [f"lgb_v11_knn_s{s}" for s in S], "noscore": [f"lgb_noscore_s{s}" for s in S],
    "nolender": [f"lgb_nolender_s{s}" for s in S], "tuned_xgb": [f"tuned_xgb_t9_s{s}" for s in S],
    "tuned_lgb": [f"tuned_lgb_t20_s{s}" for s in S], "phone_lgb": [f"lgb_v13_phone_s{s}" for s in S],
}

y = pd.read_csv("input/train.csv")["TARGET"].values
O = {}
for name, oofs in MEM.items():
    oofs = [m for m in oofs if os.path.exists(f"preds/{m}.npz")]
    O[name] = np.mean([L(np.load(f"preds/{m}.npz")["oof"]) for m in oofs], 0)
    print(f"{name:11s} {len(oofs)} seeds | OOF {roc_auc_score(y, O[name]):.5f}")

names = list(MEM)
M = np.column_stack([O[k] for k in names])
w = fit_weights(M, y)
print(f"fitted {roc_auc_score(y, M @ w):.5f} (expect 0.77337)")
out = np.zeros(len(y))
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
    out[b] = M[b] @ fit_weights(M[a], y[a])
print(f"honest {roc_auc_score(y, out):.5f} (expect 0.77329)")
json.dump({k: O[k].tolist() for k in names}, open("oof_cache.json", "w"))
np.save("y_gate.npy", y)
print("cache written: oof_cache.json + y_gate.npy")
