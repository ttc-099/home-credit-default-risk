# wave27: fine 2-D grid around the tri-mix peak (anchor 0.70-0.86 x inner f10 0.15-0.45)
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import pandas as pd

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
y = np.load("y_gate.npy")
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
r13 = pd.read_csv("ship/p13_anchor85f10.csv")["TARGET"].values * n_te
r16 = pd.read_csv("ship/p16_catanchor85.csv")["TARGET"].values * n_te
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values

res = []
for anch in np.arange(0.70, 0.865, 0.025):
    for a in np.arange(0.15, 0.455, 0.025):
        inner = a * f10_o + (1 - a) * cat_o
        h = roc_auc_score(y, anch * oof_v13 + (1 - anch) * inner)
        res.append((h, round(float(anch), 3), round(float(a), 3)))
res.sort(reverse=True)
print("top 6:")
for h, anch, a in res[:6]: print(f"  {anch} v13 + {1-anch:.3f}({a} f10 + {1-a:.3f} cat) -> {h:.5f}")
h, anch, a = res[0]
if h > 0.77347 + 0.00002:  # must beat peak by 2e-5 to count (fine-grid selection bias guard)
    # ship as rank-mix: alpha over p13/p16 with matching inner weight at anchor .85 equivalent
    # inner composition alpha*f10+(1-alpha)*cat at anchor (1-anch): r13 = .85v13+.15f10, r16 = .85v13+.15cat
    # rank-mix alpha_mix: alpha_mix*r13+(1-alpha_mix)*r16 has anchor .85; for other anchors scale toward v13 ranks approx
    alpha_mix = a  # at anchor .85
    mixr = alpha_mix * r13 + (1 - alpha_mix) * r16
    if abs(anch - 0.85) > 1e-9:
        rv = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values * n_te
        mixr = 0.85 / anch * 0 + (anch / 0.85) * mixr + (1 - anch / 0.85) * rv  # crude rescale toward v13 ranks
    r = rankdata(mixr) / n_te
    with open("ship/p20_finegrid.csv", "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv("ship/p20_finegrid.csv")
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, v13_ship).statistic
    print(f"[ticket] p20_finegrid honest {h:.5f} sp_v13 {sp:.6f}")
else:
    print("below selection-bias bar; no ticket")
