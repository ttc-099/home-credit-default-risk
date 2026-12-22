# probe build 2: maximally-different CV-strong blends
# p5 v14-lean (v14 expansion members, CV 0.77332, different seeds/families)
# p6 v10-era family (CV gate-checked, only ships if >= 0.7732)
# p7 = rank-average of v13 and v14-lean test vectors
import warnings; warnings.filterwarnings("ignore")
import json, os
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
S = [42, 7, 2024]
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)
y = np.load("y_gate.npy")

def load_group(names):
    """returns dict name -> (oof_logit, test_logit) seed-averaged"""
    out = {}
    for nm, files in names.items():
        oofs, tests = [], []
        for f in files:
            z = np.load(f"preds/{f}.npz")
            assert "test" in z.files, f
            oofs.append(L(z["oof"])); tests.append(L(z["test"]))
        out[nm] = (np.mean(oofs, 0), np.mean(tests, 0))
    return out

V14 = load_group({
    "tunedxgb_v14": [f"tunedxgb_v14_s{s}" for s in (13, 777, 99)],
    "phonelgb_v14": [f"phonelgb_v14_s{s}" for s in (13, 777, 99)],
    "tunedlgb_v14": [f"tunedlgb_v14_s{s}" for s in (13, 777, 99)],
    "cat_v14":      [f"cat_v14_tuned_s{s}" for s in S],
})
V10 = load_group({
    "v10_lgb": [f"v10_lgb_s{s}" for s in S],
    "v10_cat": [f"v10_cat_s{s}" for s in S],
    "v10_xgb": [f"v10_xgb_s{s}" for s in S],
    "tuned_lgb_t20": [f"tuned_lgb_t20_s{s}" for s in S],
    "BLN": [f"lgb_v11_BLN_s{s}" for s in S],
})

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

def equal_blend(G):
    O = np.column_stack([v[0] for v in G.values()])
    Tm = np.column_stack([v[1] for v in G.values()])
    return O.mean(1), Tm.mean(1)

def write_probe(name, test_logits):
    r = rankdata(test_logits) / n_te
    assert np.isfinite(r).all()
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    v13 = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values
    print(f"{name}: spearman vs v13 {spearmanr(r, v13).statistic:.5f} -> {path}", flush=True)

# p5: v14-lean equal (CV-known 0.77332 family)
oof5, test5 = equal_blend(V14)
cv5 = roc_auc_score(y, oof5)
print(f"p5 v14-lean equal: OOF-CV {cv5:.5f}", flush=True)
if cv5 >= 0.7732:
    write_probe("p5_v14lean", test5)

# p6: v10-era equal, ship only if CV holds
oof6, test6 = equal_blend(V10)
cv6 = roc_auc_score(y, oof6)
print(f"p6 v10-era equal: OOF-CV {cv6:.5f}", flush=True)
if cv6 >= 0.7732:
    write_probe("p6_v10era", test6)
else:
    # try fitted weights on the v10 family OOF
    O = np.column_stack([v[0] for v in V10.values()])
    w = fit_weights(O, y)
    cv6b = roc_auc_score(y, O @ w)
    print(f"p6 fitted weights: OOF-CV {cv6b:.5f} | {dict(zip(V10, w.round(3)))}", flush=True)
    if cv6b >= 0.7732:
        Tm = np.column_stack([v[1] for v in V10.values()])
        write_probe("p6_v10fitted", Tm @ w)

# p7: rank-average of v13 and v14-lean (both CV ~0.7733, different vectors)
v13_logits = None
W = json.load(open("v13_weights.json"))
def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
def mean_L_npz_test(files): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)
T13 = {
    "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
    "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
    "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
}
wsum = sum(v for k, v in W.items() if k in T13)
v13_logits = sum(v * T13[k] for k, v in W.items() if k in T13) / wsum
oof13 = sum(v * np.load("y_gate.npy")[0:0] for v in []) if False else None  # skip, CV known
p7 = (rankdata(v13_logits) + rankdata(test5)) / (2 * n_te)
write_probe("p7_v13v14_mix", p7)
print("PROBES2 BUILT", flush=True)
