# wave21b: 3-component anchor mixes (v13 x two families), pre-registered 0.1-step grid
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import pandas as pd

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
S = [42, 7, 2024]
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache); W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values; n_te = len(sub_ids)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
wsum = sum(v for v in W.values())
oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum

def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
T7 = {
    "v8_cat": mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "knn_lgb": mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore": mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender": mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb": mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
}
T7["cat_strong"] = L(np.load("preds/cat_strong_c4_lr0.03_s42.npz")["test"])
T7["phone_lgb"] = np.mean([L(np.load(f"preds/lgb_v13_phone_s{s}.npz")["test"]) for s in S], 0)
test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)

V14o = []; V14t = []
for grp, seeds in [("tunedxgb_v14", (13, 777, 99)), ("phonelgb_v14", (13, 777, 99)),
                   ("tunedlgb_v14", (13, 777, 99)), ("cat_v14_tuned", S)]:
    V14o.append(np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["oof"]) for s in seeds], 0))
    V14t.append(np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["test"]) for s in seeds], 0))
O7 = [np.array(oof_cache[k]) for k in T7]
eq11_o = np.column_stack(O7 + V14o).mean(1); eq11_t = np.column_stack(list(T7.values()) + V14t).mean(1)
v14l_o = np.column_stack(V14o).mean(1);      v14l_t = np.column_stack(V14t).mean(1)
f10_o = L(np.load("preds/wave15_fold10_member_oof.npy")); f10_t = L(np.load("preds/wave20_fold10_refit_test.npy"))

FAM = {"eq11": (eq11_o, eq11_t), "v14l": (v14l_o, v14l_t), "f10": (f10_o, f10_t)}
best = None
fams = list(FAM)
for i in range(len(fams)):
    for j in range(i + 1, len(fams)):
        a, b = fams[i], fams[j]
        for wa in (0.1, 0.2, 0.3):
            for wb in (0.1, 0.2, 0.3):
                if wa + wb > 0.45: continue
                mix = (1 - wa - wb) * oof_v13 + wa * FAM[a][0] + wb * FAM[b][0]
                h = roc_auc_score(y, mix)
                if best is None or h > best[0]:
                    best = (h, a, wa, b, wb)
h, a, wa, b, wb = best
print(f"[3mix] best: {1-wa-wb:.1f} v13 + {wa} {a} + {wb} {b} -> honest {h:.5f}", flush=True)
if h > 0.77338 + 0.00003:
    t = (1 - wa - wb) * test_v13 + wa * FAM[a][1] + wb * FAM[b][1]
    r = rankdata(t) / n_te
    with open("ship/p17_tri3.csv", "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv("ship/p17_tri3.csv")
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, pd.read_csv("baseline/submission_v13.csv").TARGET.values).statistic
    print(f"[ticket] p17_tri3 honest {h:.5f} sp_v13 {sp:.6f} SHIPPED", flush=True)
else:
    print("[3mix] below bar (need > 0.77341); no ticket", flush=True)
