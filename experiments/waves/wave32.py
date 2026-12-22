# wave 32: smote diversity member + gating of the khiops OOF (runs after wave31)
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

os.environ.setdefault("OMP_NUM_THREADS", "2")
import lightgbm as lgb

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
KEEP_BAR = 0.0002
t0 = time.time()
BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])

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

def honest(M):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = honest(M13)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

# ---------- gate the khiops OOF from wave31 ----------
try:
    khi = np.load("preds/wave31_khiops_snb_oof.npy")
    assert khi.shape == (n_tr,)
    print("[khiops_snb] solo %.5f" % roc_auc_score(y, khi), flush=True)
    h = honest(np.column_stack([M13, L(khi)]))
    print(f"[khiops_snb] gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + KEEP_BAR else 'drop'}", flush=True)
except Exception:
    print("[khiops gate] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- smote diversity member ----------
def smote(Xmin, n_synth, k=5, seed=42):
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xmin))).fit(Xmin)
    _, idx = nn.kneighbors(Xmin)
    out = []
    num = Xmin.select_dtypes(include=[np.number])
    for _ in range(n_synth):
        i = rng.integers(len(Xmin))
        j = idx[i, rng.integers(1, idx.shape[1])]
        lam = rng.random()
        row = num.iloc[i].astype(float) * lam + num.iloc[j].astype(float) * (1 - lam)
        out.append(row.values)
    return pd.DataFrame(out, columns=num.columns, dtype=float)

try:
    cache = pd.read_pickle("bag22_cache.pkl")
    X_bln, _ = cache["Xtr"], None
    pid2_tr = cache["pid_tr"]
    del cache
    import cv
    P = dict(objective="binary", learning_rate=0.02, num_leaves=24, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=5, reg_alpha=1,
             cat_smooth=50, min_data_per_group=100, verbose=-1, n_jobs=2)
    oof = np.zeros(n_tr)
    for fold_i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y)):
        Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2_tr[a], [(X_bln.iloc[b], pid2_tr[b])])
        min_ix = np.where(y[a] == 1)[0]
        Xmin = Xa.iloc[min_ix].reset_index(drop=True)
        syn = smote(Xmin, n_synth=int(0.6 * len(min_ix)), seed=42 + fold_i)
        cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
        syn_full = pd.DataFrame(index=range(len(syn)), columns=Xa.columns)
        for c in Xa.columns:
            if c in cats:
                syn_full[c] = Xmin[c].mode()[0]
            else:
                syn_full[c] = syn[c] if c in syn.columns else Xmin[c].iloc[:len(syn)].values
        Xaug = pd.concat([Xa, syn_full[Xa.columns]], ignore_index=True)
        yaug = np.concatenate([y[a], np.ones(len(syn), dtype=int)])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **P)
        m.fit(Xaug, yaug, eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
        print(f"[smote] fold {fold_i} done | {time.time()-t0:.0f}s", flush=True)
    np.save("preds/wave32_smote_lgb_oof.npy", oof)
    print("[smote_lgb] solo %.5f" % roc_auc_score(y, oof), flush=True)
    h = honest(np.column_stack([M13, L(oof)]))
    print(f"[smote_lgb] gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + KEEP_BAR else 'drop'}", flush=True)
except Exception:
    print("[smote] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE32 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
