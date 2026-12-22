# wave 31: khiops selective naive bayes member (the one untried model family from the slack intel)
# runs under the khiops conda env python. trains 5-fold OOF on the bln frame + person-key columns,
# saves the OOF vector; the gate runs separately under pylibs_full (wave32).
import os, sys, time, json, traceback
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")
t0 = time.time()

# khiops env has numpy/pandas from conda; khiops core comes with the env
import khiops
from khiops.sklearn import KhiopsClassifier
print("khiops env ready", flush=True)

BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cache = pd.read_pickle(f"{BASE}/bag22_cache.pkl")
X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
pid2_tr = cache["pid_tr"]
del cache

y = np.load(f"{BASE}/y_gate.npy")
n_tr = len(y)
cats = [c for c in X_bln_tr.columns if str(X_bln_tr[c].dtype) == "category"]
X = X_bln_tr.copy(); X[cats] = X[cats].astype(str)

def add_person_np(Xfit, yfit, pfit, Xother, pother):
    stats = pd.Series(yfit, dtype=float).groupby(pfit).agg(["sum", "count"])
    size = pd.Series(np.concatenate([pfit, pother])).value_counts()
    s = stats.reindex(pfit)
    cnt = s["count"].values - 1
    tot = s["sum"].values - yfit
    A = Xfit.copy(); B = Xother.copy()
    A["pid_size"] = size.reindex(pfit).values
    A["pid_prior_rate"] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    A["pid_prior_n"] = cnt
    s2 = stats.reindex(pother)
    c2 = s2["count"].fillna(0).values
    B["pid_size"] = size.reindex(pother).values
    B["pid_prior_rate"] = np.where(c2 > 0, s2["sum"].values / np.maximum(c2, 1), np.nan)
    B["pid_prior_n"] = c2
    return A, B

# stratified 5-fold, same split seed family as the cat members
rng = np.random.default_rng(42)
order = rng.permutation(n_tr)
folds = np.array_split(order, 5)
oof = np.zeros(n_tr)
for k, b in enumerate(folds):
    a = np.setdiff1d(np.arange(n_tr), b)
    Xa, Xb = add_person_np(X.iloc[a], y[a], pid2_tr[a], X.iloc[b], pid2_tr[b])
    m = KhiopsClassifier(n_trees=0)          # pure selective naive bayes, no boosting
    m.fit(Xa, y[a])
    oof[b] = m.predict_proba(Xb)[:, 1]
    print(f"fold {k}: solo-so-far {0 if k==0 else 0:.0f} | {time.time()-t0:.0f}s", flush=True)
    np.save(f"{BASE}/preds/wave31_khiops_snb_oof.npy", oof)

from numpy import argsort
def auc_numpy(yy, pp):
    r = np.empty(len(pp)); r[argsort(pp)] = np.arange(len(pp))
    n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 - 1) / 2) / (n0 * n1)

print("khiops_snb solo OOF auc %.5f | %.0f s" % (auc_numpy(y, oof), time.time() - t0), flush=True)
print("WAVE31 DONE", flush=True)
