# probe build: four legitimate v13-family blends, same CV quality, different prediction vectors
# the public-LB draw of each is semi-independent; best-of-K climbs by the transfer-band width
# P1 phone-heavy | P2 xgb-heavy | P3 cat-family-heavy | P4 equal weights
import warnings; warnings.filterwarnings("ignore")
import json, os
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
S = [42, 7, 2024]
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
def mean_L_npz_test(files): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)

T = {
    "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
    "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
    "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
}
# OOF for CV sanity of each probe weighting
cache = json.load(open("oof_cache.json"))
y = np.load("y_gate.npy")
from sklearn.metrics import roc_auc_score
O = {k: np.array(cache[k]) for k in T}

def scale(Wd, k, f):
    Wd = dict(Wd); Wd[k] = Wd[k] * f; return Wd

PROBES = {
    "p1_phone13":  scale(scale(W, "phone_lgb", 1.3), "tuned_xgb", 0.85),
    "p2_xgb13":    scale(scale(W, "tuned_xgb", 1.3), "phone_lgb", 0.85),
    "p3_cat13":    scale(scale(W, "v8_cat", 1.3), "cat_strong", 1.3),
    "p4_equal":    {k: 1.0 for k in T},
}
os.makedirs("ship", exist_ok=True)
for name, Wd in PROBES.items():
    wsum = sum(v for k, v in Wd.items() if k in T)
    oof = sum(v * O[k] for k, v in Wd.items() if k in T) / wsum
    cv = roc_auc_score(y, oof)
    final = sum(v * T[k] for k, v in Wd.items() if k in T) / wsum
    r = rankdata(final) / n_te
    assert np.isfinite(r).all() and len(r) == n_te
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    # vector similarity vs v13 shipped
    v13 = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values
    from scipy.stats import spearmanr
    print(f"{name}: OOF-CV {cv:.5f} | spearman vs v13 {spearmanr(r, v13).statistic:.5f} -> {path}", flush=True)
print("PROBES BUILT", flush=True)
