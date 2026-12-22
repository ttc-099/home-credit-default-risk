# wave 16b: TabPFN standalone, memory-lean (single estimator, resumable per fold)
_WS = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings, os, sys, time, gc, json, traceback
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

t0 = time.time()
y = np.load("y_gate.npy")

# build + persist top-40 frame once (needs the heavy stack briefly)
if not os.path.exists("preds/wave16_X40.npy"):
    import pandas as pd
    import lightgbm as lgb
    cache = pd.read_pickle("feat_cache.pkl")
    X_bln = cache["frames"]["bln"][0]
    del cache; gc.collect()
    m40 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=200,
                             objective="binary", n_jobs=2, verbose=-1, random_state=3).fit(X_bln, y)
    num_cols = list(X_bln.select_dtypes(include=[np.number]).columns)
    imp = pd.Series(m40.feature_importances_, index=X_bln.columns)
    TOP = [c for c in imp.sort_values(ascending=False).index if c in num_cols][:40]
    X40 = X_bln[TOP].copy()
    for c in X40.columns:
        X40[c] = X40[c].fillna(X40[c].median()).values
    np.save("preds/wave16_X40.npy", X40.values.astype(np.float32))
    print(f"[prep] X40 saved {X40.shape}", flush=True)
    del X_bln, X40, m40; gc.collect()

X40 = np.load("preds/wave16_X40.npy")
n_tr = len(y)
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X40, y))

# resume support: derive done folds from the saved part-file mask (source of truth)
oof = np.zeros(n_tr)
done_folds = set()
if os.path.exists("preds/wave16_tabpfn_oof_part.npy"):
    part = np.load("preds/wave16_tabpfn_oof_part.npy")
    for f, (a, b) in enumerate(splits):
        if (part[b] >= 0).all():
            oof[b] = part[b]
            done_folds.add(f)
print(f"[resume] folds already done: {sorted(done_folds)}", flush=True)

rng = np.random.default_rng(0)
try:
    from tabpfn import TabPFNClassifier
    for f, (a, b) in enumerate(splits):
        if f in done_folds: continue
        pos_idx = a[y[a] == 1]; neg_idx = a[y[a] == 0]
        n_pos = min(len(pos_idx), 420); n_neg = 5000 - n_pos
        sub = np.concatenate([rng.choice(pos_idx, n_pos, replace=False),
                              rng.choice(neg_idx, n_neg, replace=False)])
        clf = TabPFNClassifier(model_path=f"{_WS}/tabpfn_models/hf/hub/models--Prior-Labs--TabPFN-v2-clf/snapshots/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier-v2_default.ckpt",
                               device="cpu", ignore_pretraining_limits=True, n_estimators=1,
                               memory_saving_mode=True, n_jobs=1, n_preprocessing_jobs=1,
                               keep_cache_on_device=False)
        clf.fit(X40[sub], y[sub])
        for start in range(0, len(b), 4000):          # chunked predict: attention is quadratic in total rows
            chunk = b[start:start + 4000]
            oof[chunk] = clf.predict_proba(X40[chunk])[:, 1]
            gc.collect()
        del clf; gc.collect()
        part = oof.copy(); part[[i for i in range(n_tr) if i not in np.concatenate([bb for _, bb in splits[:f+1]])]] = -1
        np.save("preds/wave16_tabpfn_oof_part.npy", part)
        print(f"[tabpfn] fold {f} done, val auc {roc_auc_score(y[b], oof[b]):.5f}, rss {int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0])//1024}MB ({(time.time()-t0)/60:.0f}m)", flush=True)
    np.save("preds/wave16_tabpfn_oof.npy", oof)
    solo = roc_auc_score(y, oof)
    print(f"[tabpfn_member] solo {solo:.5f} (gate verdict next)", flush=True)
except Exception:
    print("[tabpfn] FAILED:\n" + traceback.format_exc(), flush=True)
print(f"WAVE16B DONE in {(time.time()-t0)/60:.0f} min", flush=True)
