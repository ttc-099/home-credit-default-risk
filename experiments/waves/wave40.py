# wave 40: the two literally-unmeasured leftovers
# A. khiops snb WITH pair construction (n_pairs=100) on the same bln+pid frame as wave31
#    (pure snb gated +0.00007; testing pairwise feature construction as well)
# B. khiops snb on the raw 33-column frame plus credit and annuity ratios
# both gate as candidate members; keep bar +0.0002 over 0.77329.
import os, time, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

t0 = time.time()
BASE = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
y = np.load(f"{BASE}/y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open(f"{BASE}/oof_cache.json"))
names = list(oof_cache)
M = np.column_stack([np.array(oof_cache[k]) for k in names])
BASELINE = 0.77329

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

def honest(Mm):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(Mm, y):
        out[b] = Mm[b] @ fit_weights(Mm[a], y[a])
    return roc_auc_score(y, out)

b0 = honest(M)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003

from khiops.sklearn import KhiopsClassifier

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

def run_khiops(tag, build_fold_frames, kwargs):
    oof = np.zeros(n_tr)
    for fi, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr), y)):
        A, B = build_fold_frames(a, b)
        m = KhiopsClassifier(**kwargs)
        m.fit(A, y[a])
        oof[b] = m.predict_proba(B)[:, 1]
        print(f"[{tag}] fold {fi} | {time.time()-t0:.0f}s", flush=True)
    solo = roc_auc_score(y, oof)
    np.save(f"{BASE}/preds/wave40_{tag}_oof.npy", oof)
    h = honest(np.column_stack([M, np.clip(oof, 1e-6, 1 - 1e-6)]))
    verdict = "KEEP" if h > BASELINE + 0.0002 else "drop"
    print(f"[{tag}] solo {solo:.5f} | gate {h:.5f} ({h-BASELINE:+.5f}) -> {verdict}", flush=True)
    return h

# ---------- A. snb + pair construction on bln+pid ----------
try:
    cache = pd.read_pickle(f"{BASE}/bag22_cache.pkl")
    Xb, Xt = cache["Xtr"], cache["Xte"]; ptr, pte = cache["pid_tr"], cache["pid_te"]
    del cache
    cats = [c for c in Xb.columns if str(Xb[c].dtype) == "category"]
    Xb[cats] = Xb[cats].astype(str); Xt[cats] = Xt[cats].astype(str)
    def frames_bln(a, b):
        return add_person_np(Xb.iloc[a], y[a], ptr[a], Xb.iloc[b], ptr[b])
    run_khiops("khiops_pairs", frames_bln, dict(n_trees=0, n_pairs=100))
except Exception as e:
    print("[A] FAILED:", repr(e), flush=True)

# ---------- B. snb on the raw application frame + ratios ----------
try:
    al = pd.read_pickle(f"{BASE}/feat_cache.pkl")["al"]
    keep = [c for c in al.columns if c not in ("TARGET", "SK_ID_CURR")]
    raw = al[keep].copy()
    raw["credit_annuity"] = al.AMT_CREDIT / al.AMT_ANNUITY.replace(0, np.nan)
    raw["credit_income"] = al.AMT_CREDIT / al.AMT_INCOME_TOTAL.replace(0, np.nan)
    raw["annuity_income"] = al.AMT_ANNUITY / al.AMT_INCOME_TOTAL.replace(0, np.nan)
    Xr = raw.iloc[:n_tr]; Xrt = raw.iloc[n_tr:]
    for c in Xr.columns:
        if str(Xr[c].dtype) == "object":
            Xr[c] = Xr[c].astype(str); Xrt[c] = Xrt[c].astype(str)
    def frames_raw(a, b):
        return Xr.iloc[a].copy(), Xr.iloc[b].copy()
    run_khiops("khiops_raw", frames_raw, dict(n_trees=0))
except Exception as e:
    print("[B] FAILED:", repr(e), flush=True)

print(f"WAVE40 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
