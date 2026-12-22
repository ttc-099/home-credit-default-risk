"""Honest blend search over saved OOF predictions: weights fitted on one half of the rows, scored on the other."""
import numpy as np, os, sys
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import feats
y = feats.get_data('v3')[2]; n = len(y)
S = [42, 7, 2024]
ALL = {
 'v10_lgb': [f'v10_lgb_s{s}' for s in S], 'v10_cat': [f'v10_cat_s{s}' for s in S], 'v10_xgb': [f'v10_xgb_s{s}' for s in S],
 'v8_lgb': [f'v8_lgb_s{s}' for s in S], 'v8_cat': [f'v8_cat_s{s}' for s in S], 'v8_xgb': [f'v8_xgb_s{s}' for s in S],
 'BLN_lgb': [f'lgb_v11_BLN_s{s}' for s in S],
 'cat_strong': [f'cat_strong_c4_lr0.03_s{s}' for s in S], 'knn_lgb': [f'lgb_v11_knn_s{s}' for s in S],
 'hgb': [f'hgb_v11_s{s}' for s in S], 'noscore': [f'lgb_noscore_s{s}' for s in S],
}
def load(m): return np.load(f'preds/{m}.npz')['oof']
def space(ms): return np.mean([logit(np.clip(load(m), 1e-6, 1 - 1e-6)) for m in ms], 0)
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
def honest(use):
    avail = {k: [m for m in ALL[k] if os.path.exists(f'preds/{m}.npz')] for k in use}
    use = [k for k in use if avail[k]]
    M = np.column_stack([space(avail[k]) for k in use]); out = np.zeros(n)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out), dict(zip(use, np.round(fit_weights(M, y), 2))), {k: len(v) for k, v in avail.items()}
if __name__ == "__main__":
    base = ['v10_lgb', 'v10_cat', 'v10_xgb', 'v8_cat', 'v8_xgb', 'BLN_lgb', 'cat_strong', 'knn_lgb']
    for label, use in [('best so far', base), ('+ hgb', base + ['hgb']), ('+ noscore', base + ['noscore']),
                       ('+ hgb + noscore', base + ['hgb', 'noscore'])]:
        auc, w, seeds = honest(use)
        print(f'{label:16s} honest AUC {auc:.5f} | {w}')
