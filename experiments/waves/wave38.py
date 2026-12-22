# wave 38: the neural member, retried on the current frame
# quick neural network member test to check diversity alongside the tree blend
# inside a tree blend. our MLP was judged dead a month ago on the OLD base. this is the rerun:
# bln + person-key columns, rank-gauss numerics, embeddings for categoricals.
# gates as member #14 in the honest 2-fold protocol, keep bar +0.0002.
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
X, pid_tr = cache["Xtr"], cache["pid_tr"]
X_te, pid_te = cache["Xte"], cache["pid_te"]
del cache
X, X_te = cv.add_person(X, y, pid_tr, [(X_te, pid_te)])

num_cols = [c for c in X.columns if str(X[c].dtype) in ("float32", "float64", "int64", "int32", "int16", "int8")]
cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
miss_cols = [c for c in num_cols if X[c].isna().mean() > 0.05][:8]
print(f"[data] {X.shape} | {len(num_cols)} num, {len(cat_cols)} cat | {time.time()-t0:.0f}s", flush=True)

class Net(nn.Module):
    def __init__(self, n_num, card, emb_dim=lambda k: min(24, (k + 1) // 2)):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(k + 1, emb_dim(k)) for k in card])
        d_in = n_num + sum(emb_dim(k) for k in card)
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 1))
    def forward(self, xn, xc):
        z = [e(xc[:, i]) for i, e in enumerate(self.embs)]
        h = torch.cat([xn] + z, 1)
        return self.net(h).squeeze(1)

def prep(train_idx, other_frames):
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=42)
    med = X.iloc[train_idx][num_cols].median()
    Xt_num = X.iloc[train_idx][num_cols].fillna(med)
    qt.fit(Xt_num)
    def to_np(df):
        num = qt.transform(df[num_cols].fillna(med)).astype(np.float32)
        mi = np.column_stack([df[c].isna().astype(np.float32).values for c in miss_cols]) if miss_cols else np.zeros((len(df), 0), np.float32)
        codes = np.column_stack([df[c].cat.codes.values.astype(np.int64) + 1 for c in cat_cols])  # -1 -> 0
        return np.hstack([num, mi]), codes
    tr = to_np(X.iloc[train_idx])
    return qt, med, tr, [to_np(d) for d in other_frames]

def train_fold(train_idx, val_idx, seed, patience=6, max_ep=70):
    torch.manual_seed(seed); np.random.seed(seed)
    qt, med, (xa, ca), [(xb, cb)] = prep(train_idx, [X.iloc[val_idx]])
    model = Net(xa.shape[1], [int(X[c].max()) + 1 for c in [] ] if False else [int(X[c].cat.codes.max()) + 1 for c in cat_cols])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    pos = y[train_idx].mean()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    ta = torch.tensor(xa); tc = torch.tensor(ca); tv = torch.tensor(y[train_idx], dtype=torch.float32)
    n_val = 20000
    va_x, va_c, va_y = ta[-n_val:], tc[-n_val:], tv[-n_val:]
    tr_x, tr_c, tr_y = ta[:-n_val], tc[:-n_val], tv[:-n_val]
    vxb, vcb = torch.tensor(xb), torch.tensor(cb)
    best, wait, best_state = 0.0, 0, None
    for ep in range(max_ep):
        model.train()
        idx = torch.randperm(len(tr_x))
        for i in range(0, len(tr_x), 2048):
            j = idx[i:i + 2048]
            opt.zero_grad()
            out = model(tr_x[j], tr_c[j])
            loss = lossf(out, tr_y[j])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(va_x, va_c)).numpy()
            auc = roc_auc_score(va_y.numpy(), pv)
        if auc > best:
            best, wait = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(vxb, vcb)).numpy()
    return pv, best, ep + 1

try:
    oof = np.zeros(n_tr)
    for fi, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        pv, best_auc, eps = train_fold(a, b, seed=42 + fi)
        oof[b] = pv
        print(f"[nn] fold {fi}: val-auc {best_auc:.5f} @ep{eps} | {time.time()-t0:.0f}s", flush=True)
    np.save("preds/wave38_nn_oof.npy", oof)
    solo = roc_auc_score(y, oof)
    print(f"[nn] solo OOF auc {solo:.5f}", flush=True)

    # gate as member 14
    oof_cache = json.load(open("oof_cache.json"))
    names = list(oof_cache)
    M = np.column_stack([np.array(oof_cache[k]) for k in names] + [np.clip(oof, 1e-6, 1 - 1e-6)])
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
    preds_oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        preds_oof[b] = M[b] @ fit_weights(M[a], y[a])
    h = roc_auc_score(y, preds_oof)
    print(f"[nn] gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
except Exception:
    print("[nn] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE38 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
