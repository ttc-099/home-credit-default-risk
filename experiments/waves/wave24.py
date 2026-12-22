# wave24: 3-component ticket v13 x fold10 x catfam via rank-mix of p13/p16
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import pandas as pd

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache); W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values; n_te = len(sub_ids)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
wsum = sum(v for v in W.values())
oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
f10_o = L(np.load("preds/wave15_fold10_member_oof.npy"))
catA = np.mean([L(np.load(f"preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
catB = np.mean([L(np.load(f"preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
cat_o = (catA + catB) / 2

# OOF sweep: inner mix a*f10 + (1-a)*cat at anchor 0.85; also sweep anchor
best = None
for anch in (0.75, 0.80, 0.85, 0.90):
    for a in np.arange(0.0, 1.01, 0.1):
        inner = a * f10_o + (1 - a) * cat_o
        h = roc_auc_score(y, anch * oof_v13 + (1 - anch) * inner)
        if best is None or h > best[0]:
            best = (h, round(anch, 2), round(float(a), 2))
h, anch, a = best
print(f"[sweep] best: {anch} v13 + {1-anch:.2f}({a} f10 + {1-a:.2f} cat) -> honest {h:.5f}", flush=True)

# ship via rank-mix of the two component CSVs (both share the 0.85 v13 core)
r13 = pd.read_csv("ship/p13_anchor85f10.csv")["TARGET"].values * n_te   # ranks: .85v13+.15f10
r16 = pd.read_csv("ship/p16_catanchor85.csv")["TARGET"].values * n_te  # ranks: .85v13+.15cat
# rank-mix: alpha*r13 + (1-alpha)*r16 == .85v13 + .15(alpha f10 + (1-alpha) cat) in rank space
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values
for alpha in (round(a, 2), 0.5):
    mixr = alpha * r13 + (1 - alpha) * r16
    r = rankdata(mixr) / n_te
    name = f"p18_tri{int(alpha*100)}"
    with open(f"ship/{name}.csv", "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(f"ship/{name}.csv")
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, v13_ship).statistic
    sp13 = spearmanr(chk.TARGET.values, r13 / n_te).statistic
    print(f"[ticket] {name}: sp_v13 {sp:.6f} sp_p13 {sp13:.6f}", flush=True)
print("WAVE24 DONE", flush=True)
