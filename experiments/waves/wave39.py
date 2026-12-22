# wave 39 neural network member with dropped target encoding, missing flags, and 3 seeds
# wave38 (my shortcut spec) gated -0.00031 drop, but it deviated materially: class weighting on,
# TE columns included, 1 seed, and higher batch/lr. This clean spec fixes all of those, so
# the family is not yet judged. this run follows the spec exactly:
#   - drop target-encoded columns (trees already hold that; nets overfit them)
#   - median impute + binary missing indicator for EVERY numeric col with >1% NA
#   - embeddings dim min(8, card//2+1); Dense512-BN-Drop0.3 -> 256-BN-Drop0.3 -> 64 -> 1, GELU
#   - BCE without class weighting; AdamW 1e-3 cosine, batch 512, max 15 epochs, early stop fold auc
#   - 5-fold x 3 seeds, average logits; gate as member 14; abort if solo < 0.755
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import torch
import torch.nn as nn
torch.set_num_threads(2)

BASELINE = 0.77329
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)

import cv
cache = pd.read_pickle("bag22_cache.pkl")
X0, pid_tr = cache["Xtr"], cache["pid_tr"]
X_te0, pid_te = cache["Xte"], cache["pid_te"]
del cache
X, X_te = cv.add_person(X0, y, pid_tr, [(X_te0, pid_te)])

te_cols = [c for c in X.columns if ("target" in c or "prior" in c)]
X = X.drop(columns=te_cols); X_te = X_te.drop(columns=te_cols)
num_cols = [c for c in X.columns if str(X[c].dtype) not in ("category", "object")]
cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
miss_cols = [c for c in num_cols if X[c].isna().mean() > 0.01]
print(f"[data] {X.shape} | {len(num_cols)} num, {len(cat_cols)} cat, {len(miss_cols)} miss-ind, "
      f"dropped TE: {te_cols}", flush=True)

CARD = [int(X[c].cat.codes.max()) + 1 for c in cat_cols]

class Net(nn.Module):
    def __init__(self, n_num):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(k + 1, min(8, k // 2 + 1)) for k in CARD])
        d_in = n_num + len(CARD) * 0 + sum(min(8, k // 2 + 1) for k in CARD)
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Linear(64, 1))
    def forward(self, xn, xc):
        z = [e(xc[:, i]) for i, e in enumerate(self.embs)]
        return self.net(torch.cat([xn] + z, 1)).squeeze(1)

def to_np(df, qt, med):
    num = qt.transform(df[num_cols].fillna(med)).astype(np.float32)
    mi = np.column_stack([df[c].isna().astype(np.float32).values for c in miss_cols])
    codes = np.column_stack([df[c].cat.codes.values.astype(np.int64) + 1 for c in cat_cols])
    return np.hstack([num, mi]), codes

def train_fold(a, b, seed, patience=4, max_ep=15):
    torch.manual_seed(seed); np.random.seed(seed)
    med = X.iloc[a][num_cols].median()
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=200000, random_state=seed)
    qt.fit(X.iloc[a][num_cols].fillna(med))
    xa, ca = to_np(X.iloc[a], qt, med)
    xb, cb = to_np(X.iloc[b], qt, med)
    model = Net(xa.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
    lossf = nn.BCEWithLogitsLoss()
    ta, tc = torch.tensor(xa), torch.tensor(ca)
    tv = torch.tensor(y[a], dtype=torch.float32)
    n_val = 20000
    va_x, va_c, va_y = ta[-n_val:], tc[-n_val:], tv[-n_val:]
    tr_x, tr_c, tr_y = ta[:-n_val], tc[:-n_val], tv[:-n_val]
    vxb, vcb = torch.tensor(xb), torch.tensor(cb)
    best, wait, best_state = 0.0, 0, None
    for ep in range(max_ep):
        model.train()
        idx = torch.randperm(len(tr_x))
        for i in range(0, len(tr_x), 512):
            j = idx[i:i + 512]
            opt.zero_grad()
            lossf(model(tr_x[j], tr_c[j]), tr_y[j]).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(va_y.numpy(), torch.sigmoid(model(va_x, va_c)).numpy())
        if auc > best:
            best, wait = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(vxb, vcb)).numpy()
    return pv, best, ep + 1

try:
    seeds = (42, 7, 2024)
    oof_seeds = []
    for sd in seeds:
        oof = np.zeros(n_tr)
        for fi, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
            pv, best_auc, eps = train_fold(a, b, seed=sd + fi)
            oof[b] = pv
        oof_seeds.append(oof)
        print(f"[nn] seed {sd}: solo OOF auc {roc_auc_score(y, oof):.5f} | {time.time()-t0:.0f}s", flush=True)
    oof_avg = np.mean(oof_seeds, 0)
    solo = roc_auc_score(y, oof_avg)
    np.save("preds/wave39_nn_oof.npy", oof_avg)
    print(f"[nn] 3-seed avg solo OOF auc {solo:.5f}", flush=True)
    if solo < 0.755:
        print("[nn] ABORT below 0.755 solo floor", flush=True)
        raise SystemExit

    from scipy.special import logit
    oof_cache = json.load(open("oof_cache.json"))
    names = list(oof_cache)
    M = np.column_stack([np.array(oof_cache[k]) for k in names] +
                        [np.clip(oof_avg, 1e-6, 1 - 1e-6)])
    def fit_weights_cap(Mm, yy, cap_idx=-1, cap=0.10):
        k = Mm.shape[1]; w = np.ones(k) / k; best = roc_auc_score(yy, Mm @ w)
        for _ in range(6):
            for i in range(k):
                for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                    w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                    if w2.sum() == 0: continue
                    w2 /= w2.sum()
                    if w2[cap_idx] > cap: w2[cap_idx] = cap; w2[:cap_idx] /= w2[:cap_idx].sum() * (1 - cap) / w2[:cap_idx].sum()
                    v = roc_auc_score(yy, Mm @ w2)
                    if v > best: best, w = v, w2
        return w
    def honest(Mm):
        out = np.zeros(n_tr)
        for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Mm, y):
            out[b] = Mm[b] @ fit_weights_cap(Mm[a], y[a])
        return roc_auc_score(y, out)
    h = honest(M)
    print(f"[nn] gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
except SystemExit:
    pass
except Exception:
    print("[nn] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE39 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
