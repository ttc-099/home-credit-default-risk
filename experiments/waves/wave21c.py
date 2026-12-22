# wave21c: more draw tickets - jackknife + top-k family equal blends (pure numpy)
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
V14o = {}; V14t = {}
for grp, seeds in [("tunedxgb_v14", (13, 777, 99)), ("phonelgb_v14", (13, 777, 99)),
                   ("tunedlgb_v14", (13, 777, 99)), ("cat_v14_tuned", S)]:
    V14o[grp] = np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["oof"]) for s in seeds], 0)
    V14t[grp] = np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["test"]) for s in seeds], 0)
O7 = {k: np.array(oof_cache[k]) for k in T7}
f10_o = L(np.load("preds/wave15_fold10_member_oof.npy")); f10_t = L(np.load("preds/wave20_fold10_refit_test.npy"))

ALL = dict(O7); ALL.update(V14o); ALL["fold10"] = f10_o
ALLT = dict(T7); ALLT.update(V14t); ALLT["fold10"] = f10_t
keys = list(ALL)
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values

def ship(name, sel):
    O = np.column_stack([ALL[k] for k in sel]); T = np.column_stack([ALLT[k] for k in sel])
    h = roc_auc_score(y, O.mean(1))
    if h < 0.77330:
        print(f"[skip] {name} honest {h:.5f} < 0.77330", flush=True); return
    r = rankdata(T.mean(1)) / n_te
    with open(f"ship/{name}.csv", "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(f"ship/{name}.csv")
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, v13_ship).statistic
    print(f"[ticket] {name} honest {h:.5f} sp_v13 {sp:.6f} members={len(sel)}", flush=True)

# jackknife: drop one family from the 12 (7 + 4 v14 + fold10)
for i, k in enumerate(keys):
    ship(f"p2x_jk{i:02d}_{k[:8]}", [x for x in keys if x != k])
# top-k by v13 weight + strong v14 groups
ship("p2x_top8", ["tuned_xgb", "phone_lgb", "v8_cat", "cat_strong", "nolender", "noscore", "phonelgb_v14", "cat_v14_tuned"])
ship("p2x_top6", ["tuned_xgb", "phone_lgb", "v8_cat", "cat_strong", "phonelgb_v14", "nolender"])
ship("p2x_no_v10dom", keys)  # full 12 equal
print("WAVE21C DONE", flush=True)
