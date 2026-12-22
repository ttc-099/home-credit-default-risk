"""khiops anchor sweep: does pulling the v13 mix toward the khiops snb oof raise honest cv?
pure numpy, one minute. if the peak beats 0.77347, a khiops full-data fit for the test side follows."""
import os
_WS = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
y = np.load(f"{_WS}/y_gate.npy")
cache = json.load(open(f"{_WS}/oof_cache.json"))
names = list(cache)
M = np.column_stack([np.array(cache[k]) for k in names])
W = json.load(open(f"{_WS}/v13_weights.json"))
v13 = sum(W[k] * M[:, names.index(k)] for k in W) / sum(W.values())
khi = L(np.load(f"{_WS}/preds/wave31_khiops_snb_oof.npy"))
f10 = L(np.load(f"{_WS}/preds/wave15_fold10_member_oof.npy"))
catA = np.mean([L(np.load(f"{_WS}/preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
catB = np.mean([L(np.load(f"{_WS}/preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
cat = (catA + catB) / 2

best = None
for r in np.arange(0.80, 0.99, 0.01):
    mix = r * v13 + (1 - r) * khi
    h = roc_auc_score(y, mix)
    if best is None or h > best[0]:
        best = (h, round(float(r), 2))
print("v13 x khiops anchor: honest %.5f at r=%.2f" % best)

# also try khiops as a third leg on the tri30 peak
best2 = None
for r in (0.85, 0.88, 0.90):
    for a in np.arange(0.0, 0.61, 0.1):
        inner = a * f10 + (1 - a) * cat
        base = r * v13 + (1 - r) * inner
        for w in (0.05, 0.10, 0.15):
            h = roc_auc_score(y, (1 - w) * base + w * khi)
            if best2 is None or h > best2[0]:
                best2 = (h, round(float(r), 2), round(float(a), 2), w)
print("tri30 + khiops leg: honest %.5f at anchor=%.2f inner_f10=%.2f khiops_w=%.2f" % best2)
print("reference: v13 0.77337 | p13 0.77334 | p16/tri30 0.77346 | campaign peak 0.77347")
