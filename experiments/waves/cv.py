"""5-fold CV harness. Every model returns OOF predictions (honest AUC) and fold-averaged test predictions."""
import numpy as np, pandas as pd, time, sys
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import feats

N_SPLITS = 5


def add_knn(Xa, ya, Xb_list, ks=(100, 500)):
    """knn target features: inner OOF for the training part, full-fit for the others (no label leak)."""
    Za = feats.knn_space(pd.concat([Xa] + Xb_list))  # shared scaling, no labels involved
    n = len(Xa)
    Za_tr, rest = Za[:n], Za[n:]
    outs = [x.copy() for x in [Xa] + Xb_list]
    for k in ks:
        o, t = feats.knn_target_feature(Za_tr, ya, rest, k=k)
        outs[0][f"knn{k}"] = o
        pos = 0
        for i, x in enumerate(Xb_list):
            outs[i + 1][f"knn{k}"] = t[pos:pos + len(x)]
            pos += len(x)
    return outs


def run(fit_predict, X, y, Xte, knn=True, name="model", seed=feats.SEED, verbose=True):
    oof = np.zeros(len(X)); pte = np.zeros(len(Xte))
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    t0 = time.time()
    for f, (a, b) in enumerate(skf.split(X, y)):
        Xa, Xb, Xt = X.iloc[a], X.iloc[b], Xte
        if knn:
            Xa, Xb, Xt = add_knn(Xa, y[a], [Xb, Xt])
        pb, pt = fit_predict(Xa, y[a], Xb, y[b], Xt)
        oof[b] = pb; pte += pt / N_SPLITS
        if verbose:
            print(f"  [{name}] fold {f} auc {roc_auc_score(y[b], pb):.5f}  ({time.time()-t0:.0f}s)", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"[{name}] OOF AUC {auc:.5f}", flush=True)
    return oof, pte, auc


def add_person(Xa, ya, pa, others):
    """pid group size (train+test, label-free) and other-member default rate from training-fold labels only."""
    outs = [Xa.copy()] + [x.copy() for x, _ in others]
    s = pd.Series(ya, dtype=float).groupby(pa).agg(["sum", "count"])
    allp = np.concatenate([pa] + [p for _, p in others])
    size = pd.Series(allp).value_counts()
    # training rows: exclude self
    ss = s.reindex(pa); cnt = ss["count"].values - 1; sm = ss["sum"].values - ya
    outs[0]["pid_size"] = size.reindex(pa).values
    outs[0]["pid_prior_rate"] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    outs[0]["pid_prior_n"] = cnt
    for i, (_, p) in enumerate(others):
        ss = s.reindex(p)
        c = ss["count"].fillna(0).values
        outs[i + 1]["pid_size"] = size.reindex(p).values
        outs[i + 1]["pid_prior_rate"] = np.where(c > 0, ss["sum"].values / np.maximum(c, 1), np.nan)
        outs[i + 1]["pid_prior_n"] = c
    return outs


def run2(fit_predict, X, y, Xte, pid=None, name="model", seed=feats.SEED, save=True):
    """like run, with optional person features, and saves oof/test to preds/<name>.npz"""
    import os
    oof = np.zeros(len(X)); pte = np.zeros(len(Xte))
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    t0 = time.time()
    for f, (a, b) in enumerate(skf.split(X, y)):
        Xa, Xb, Xt = X.iloc[a], X.iloc[b], Xte
        if pid is not None:
            ptr, pte_ = pid
            Xa, Xb, Xt = add_person(Xa, y[a], ptr[a], [(Xb, ptr[b]), (Xt, pte_)])
        pb, pt = fit_predict(Xa, y[a], Xb, y[b], Xt)
        oof[b] = pb; pte += pt / N_SPLITS
        print(f"  [{name}] fold {f} auc {roc_auc_score(y[b], pb):.5f}  ({time.time()-t0:.0f}s)", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"[{name}] OOF AUC {auc:.5f}", flush=True)
    if save:
        os.makedirs("preds", exist_ok=True)
        np.savez(f"preds/{name}.npz", oof=oof, test=pte, auc=auc)
    return oof, pte, auc
