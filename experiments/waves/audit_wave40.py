"""wave40 audit: (a) prediction-space consistency of oof_cache vs wave40 candidates,
(b) fixed-weight oracle value of each wave40 member (the verdict number that matters),
(c) fitted weights in the honest halves to expose the coordinate-ascent pathology if present."""
import json
import numpy as np
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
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
tri30 = 0.85 * v13 + 0.15 * (0.2 * f10 + 0.8 * cat)
pairs = np.load(f"{BASE}/preds/wave40_khiops_pairs_oof.npy")
raw = np.load(f"{BASE}/preds/wave40_khiops_raw_oof.npy")

print("cache col0 range [%.4f, %.4f] mean %.4f" % (M[:, 0].min(), M[:, 0].max(), M[:, 0].mean()))
print("pairs range  [%.4f, %.4f] mean %.4f" % (pairs.min(), pairs.max(), pairs.mean()))
print("raw range    [%.4f, %.4f] mean %.4f" % (raw.min(), raw.max(), raw.mean()))
print("y mean %.4f" % y.mean())

print("\ntri30 reference %.5f" % roc_auc_score(y, tri30))
for tag, oof in [("pairs", pairs), ("raw", raw), ("plain_snb", np.load(f"{BASE}/preds/wave31_khiops_snb_oof.npy"))]:
    p = np.clip(oof, 1e-6, 1 - 1e-6)
    best = (0, 0)
    for w in (0.02, 0.03, 0.05, 0.07, 0.10, 0.15):
        h = roc_auc_score(y, (1 - w) * tri30 + w * L(p))
        if h > best[0]: best = (h, w)
    print("%s: fixed-weight best %.5f at w=%.2f (%+.5f vs tri30)" % (tag, best[0], best[1], best[0] - roc_auc_score(y, tri30)))

# expose the coordinate-ascent pathology on the pairs gate
def fit_weights(Mm, yy):
    k = Mm.shape[1]; w = np.ones(k) / k; best = roc_auc_score(yy, Mm @ w)
    for _ in range(5):
        for i in range(k):
            for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); v = roc_auc_score(yy, Mm @ w2)
                if v > best: best, w = v, w2
    return w
M14 = np.column_stack([M, np.clip(pairs, 1e-6, 1 - 1e-6)])
ws = []
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M14, y):
    w = fit_weights(M14[a], y[a]); ws.append(round(float(w[-1]), 3))
print("\npairs fitted weight in honest halves: %s (pathology if huge)" % ws)
