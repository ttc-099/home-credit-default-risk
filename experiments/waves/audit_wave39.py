"""wave39 audit: was the -0.00061 verdict real or a cap/optimizer artifact?
checks: (a) gate with NO cap, (b) fitted NN weight in each honest half, (c) NN weight forced to 0
must recover the baseline exactly if the machinery is sound."""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
y = np.load(f"{BASE}/y_gate.npy"); n = len(y)
oof_cache = json.load(open(f"{BASE}/oof_cache.json"))
names = list(oof_cache)
nn = np.clip(np.load(f"{BASE}/preds/wave39_nn_oof.npy"), 1e-6, 1 - 1e-6)
M = np.column_stack([np.array(oof_cache[k]) for k in names] + [nn])
BASELINE = 0.77329

def fit_weights(Mm, yy, cap=None, rounds=8):
    k = Mm.shape[1]; w = np.ones(k) / k; best = roc_auc_score(yy, Mm @ w)
    for _ in range(rounds):
        improved = False
        for i in range(k):
            for step in [0.2, 0.1, 0.05, 0.02, 0.01, -0.01, -0.02, -0.05, -0.1]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                s = w2.sum()
                if s == 0: continue
                w2 /= s
                if cap is not None and w2[-1] > cap:
                    w2[-1] = cap; w2[:-1] *= (1 - cap) / w2[:-1].sum()
                v = roc_auc_score(yy, Mm @ w2)
                if v > best: best, w, improved = v, w2, True
        if not improved: break
    return w

def honest(Mm, cap=None, force_nn_zero=False):
    out = np.zeros(n); ws = []
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Mm, y):
        Mm2 = Mm[a].copy()
        if force_nn_zero: Mm2[:, -1] = 0
        w = fit_weights(Mm2, y[a], cap=cap)
        ws.append(round(float(w[-1]), 4))
        Mm_b = Mm[b].copy()
        if force_nn_zero: Mm_b[:, -1] = 0
        out[b] = Mm_b @ w
    return roc_auc_score(y, out), ws

h0, _ = honest(M[:, :-1], force_nn_zero=False)
print("13-member baseline (recomputed): %.5f  | nn weight both halves: --" % h0)
hz, _ = honest(M, force_nn_zero=True)
print("14 cols, nn col zeroed:          %.5f  (machinery check, must ~= baseline)" % hz)
hu, wu = honest(M, cap=None)
print("14 cols, uncapped fit:           %.5f  | nn weights %s" % (hu, wu))
hc, wc = honest(M, cap=0.10)
print("14 cols, cap 0.10 (wave39 rule): %.5f  | nn weights %s" % (hc, wc))
print("wave39 reported 0.77268 (-0.00061)")
# also: best fixed small weight for nn, brute force
best = (0, 0)
for wnn in [0.02, 0.04, 0.06, 0.08]:
    M2 = M.copy(); w13 = fit_weights(M[:, :-1], y)
    wv = np.append(w13 * (1 - wnn), wnn)
    h = roc_auc_score(y, M @ wv)
    if h > best[0]: best = (h, wnn)
print("fixed nn weight sweep (13-member weights rescaled): best %.5f at w=%.2f" % best)
