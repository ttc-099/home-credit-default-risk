"""composite sweep: tri30 structure + khiops 5% leg + nn at fixed small weight.
all on OOF. clears +0.0002 over 0.77329 (i.e. >= 0.77349) with margin over the 0.77347 peak
=> build the test side."""
import json
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
y = np.load(f"{BASE}/y_gate.npy"); n = len(y)
L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
oof_cache = json.load(open(f"{BASE}/oof_cache.json"))
names = list(oof_cache)
M = np.column_stack([np.array(oof_cache[k]) for k in names])
W = json.load(open(f"{BASE}/v13_weights.json"))
v13 = sum(W[k] * M[:, names.index(k)] for k in W) / sum(W.values())
f10 = L(np.load(f"{BASE}/preds/wave15_fold10_member_oof.npy"))
catA = np.mean([L(np.load(f"{BASE}/preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
catB = np.mean([L(np.load(f"{BASE}/preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
cat = (catA + catB) / 2
khi = L(np.load(f"{BASE}/preds/wave31_khiops_snb_oof.npy"))
nn = L(np.load(f"{BASE}/preds/wave39_nn_oof.npy"))

tri30 = 0.85 * v13 + 0.15 * (0.2 * f10 + 0.8 * cat)
base_pk = roc_auc_score(y, tri30)
print("tri30 reference: %.5f" % base_pk)
best = (0, None)
for wk in (0.03, 0.05, 0.07):
    for wn in (0.04, 0.06, 0.08, 0.10):
        mix = (1 - wk - wn) * tri30 + wk * khi + wn * nn
        h = roc_auc_score(y, mix)
        if h > best[0]:
            best = (h, (wk, wn))
        print("khi %.2f nn %.2f -> %.5f" % (wk, wn, h))
print("best composite %.5f at khi=%s nn=%s | vs baseline 0.77329 (%+.5f) vs peak 0.77347" %
      (best[0], best[1][0], best[1][1], best[0] - 0.77329, best[0] - 0.77347))
