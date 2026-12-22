# wave 34: khiops full-data fit for the test vector (runs in the khiops conda env)
import os, time
import numpy as np
import pandas as pd
from khiops.sklearn import KhiopsClassifier

t0 = time.time()
BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cache = pd.read_pickle(f"{BASE}/bag22_cache.pkl")
X_tr, X_te = cache["Xtr"], cache["Xte"]
pid_tr, pid_te = cache["pid_tr"], cache["pid_te"]
y = np.load(f"{BASE}/y_gate.npy")
cats = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"]
X = X_tr.copy(); X[cats] = X[cats].astype(str)
Xt = X_te.copy(); Xt[cats] = Xt[cats].astype(str)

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

Xf, Xtest = add_person_np(X, y, pid_tr, Xt, pid_te)
m = KhiopsClassifier(n_trees=0)
m.fit(Xf, y)
p = m.predict_proba(Xtest)[:, 1]
np.save(f"{BASE}/preds/wave34_khiops_test.npy", p)
print("khiops full fit done, test vec saved | %.0f s" % (time.time() - t0), flush=True)
