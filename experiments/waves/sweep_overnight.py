# overnight sweep: every candidate gets a 5-fold OOF, then a honest-blend gate against the v13 baseline.
# resumable: results append to sweep_results.csv, features cache to disk, passed candidates cache their OOF.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "sweep_results.csv"
t0 = time.time()

# ---------- cached blend gate ----------
y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)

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

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names]
    if new_oof is not None:
        cols.append(L(np.asarray(new_oof)))
    M = np.column_stack(cols)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    honest = roc_auc_score(y, out)
    return honest

def log_result(name, solo, honest, verdict, note=""):
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5) if solo else None,
                             honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict=verdict, note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

done = set(pd.read_csv(RES)["name"].tolist()) if os.path.exists(RES) else set()

# ---------- features (cached) ----------
import lightgbm as lgb
import exp_v11_blocks  # registers N etc.
from exp_v9 import v9_frame, pid
import cv
from exp_final import LGB_FINAL

FEAT_CACHE = "feat_cache.pkl"
if os.path.exists(FEAT_CACHE):
    cache = pd.read_pickle(FEAT_CACHE)
    FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
    print("features loaded from cache", flush=True)
else:
    import feats
    tr, te = feats.load()
    al = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
    key = (al["CODE_GENDER"].astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str))
    codes = pd.factorize(key)[0]
    pid2 = (codes[:len(tr)], codes[len(tr):])
    FR = {}
    for label, blocks in [("bln", ["B", "L", "N"]), ("ln", ["L", "N"]), ("base", [])]:
        FR[label] = v9_frame(list(blocks))
    pd.to_pickle({"frames": FR, "pid2": pid2, "al": al}, FEAT_CACHE)
    print("features built and cached", flush=True)

# 4 gb container: drop the frame we never use and halve numeric memory immediately
import gc
FR.pop("base", None)
for _k in FR:
    tr_f, te_f = FR[_k]
    for _df in (tr_f, te_f):
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache
gc.collect()
print("memory diet applied", flush=True)

QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, my_pid, name, seed=42, params=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    return oof

# ---------- experiment 1-3: regularized linear members (Session 5) ----------
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipe

def linear_member(name, penalty, C, l1_ratio=None):
    if name in done: return
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    X, _ = FR["bln"]
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    nums = [c for c in X.columns if c not in cats]
    Xd = X.copy()
    for c in cats:
        Xd[c] = Xd[c].astype(str)
    # saga rejects nan: fill numeric columns with medians first
    Xd[nums] = Xd[nums].fillna(Xd[nums].median())
    # sparse one-hot keeps memory tiny inside the 4 gb cap; dense dummies oom
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cats)],
                           remainder="passthrough")
    Xsp = ct.fit_transform(Xd)            # sparse: n rows x (dummies + numeric passthrough)
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xsp, y):
        # person prior appended as one dense column, computed fold-safe
        Xa_num = pd.DataFrame(index=Xd.iloc[a].index)
        Xb_num = pd.DataFrame(index=Xd.iloc[b].index)
        Xa_d, Xb_d = cv.add_person(Xa_num, y[a], pid[0][a], [(Xb_num, pid[0][b])])
        prior_a = Xa_d[["pid_size", "pid_prior_rate", "pid_prior_n"]].fillna(0).values.astype(np.float32)
        prior_b = Xb_d[["pid_size", "pid_prior_rate", "pid_prior_n"]].fillna(0).values.astype(np.float32)
        from scipy.sparse import hstack as sphstack, csr_matrix
        Xa = sphstack([Xsp[a], csr_matrix(prior_a)]).tocsr()
        Xb = sphstack([Xsp[b], csr_matrix(prior_b)]).tocsr()
        sc_mean = np.asarray(Xa.mean(axis=0)).ravel()
        sq = Xa.multiply(Xa).mean(axis=0)
        sc_std = np.sqrt(np.asarray(sq).ravel() - sc_mean ** 2 + 1e-9)
        from scipy.sparse import diags
        def scale(M):
            M = M.copy()
            idx = M.indices
            M.data = (M.data - sc_mean[idx]) / sc_std[idx]
            return M
        kw = dict(penalty=penalty, C=C, max_iter=500, solver="saga", n_jobs=2, random_state=42)
        if l1_ratio is not None:
            kw["l1_ratio"] = l1_ratio
        m = LogisticRegression(**kw).fit(scale(Xa), y[a])
        oof[b] = m.predict_proba(scale(Xb))[:, 1]
    del Xd, Xsp
    gc.collect()
    solo = roc_auc_score(y, oof)
    np.save(f"preds/sweep_{name}_oof.npy", oof)
    log_result(name, solo, gate(oof), "keep" if gate(oof) > BASELINE + 0.0002 else "drop",
               f"{penalty} C={C}" + (f" l1r={l1_ratio}" if l1_ratio else ""))

linear_member("enet_C03", "elasticnet", 0.03, 0.5)
linear_member("enet_C01", "elasticnet", 0.1, 0.5)
linear_member("ridge_C1", "l2", 1.0)
linear_member("lasso_C003", "l1", 0.03)

# ---------- experiment 4: random forest (the missing tree family) ----------
from sklearn.ensemble import RandomForestClassifier

def rf_member(name, min_leaf=20):
    if name in done: return
    X, _ = FR["ln"]
    Xd = X.copy()
    for c in Xd.columns:
        if str(Xd[c].dtype) == "category":
            Xd[c] = Xd[c].cat.add_categories(["na"]).fillna("na").astype(str)
    Xd = Xd.fillna(Xd.median(numeric_only=True))
    for c in Xd.select_dtypes(include="object").columns:
        Xd[c] = pd.factorize(Xd[c])[0].astype(np.float32)
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xd, y):
        Xa, Xb = cv.add_person(Xd.iloc[a], y[a], pid[0][a], [(Xd.iloc[b], pid[0][b])])
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=min_leaf, max_features="sqrt",
                                   n_jobs=2, random_state=42)
        m.fit(Xa, y[a])
        oof[b] = m.predict_proba(Xb)[:, 1]
    solo = roc_auc_score(y, oof)
    np.save(f"preds/sweep_{name}_oof.npy", oof)
    log_result(name, solo, gate(oof), "keep" if gate(oof) > BASELINE + 0.0002 else "drop")

rf_member("rf_leaf20")

# ---------- experiment 5: knn as classifier (Session 6) ----------
from sklearn.neighbors import KNeighborsClassifier

def knn_member(name, k=400):
    if name in done: return
    f1 = al.EXT_SOURCE_1.fillna(al.EXT_SOURCE_1.median())
    f3 = al.EXT_SOURCE_3.fillna(al.EXT_SOURCE_3.median())
    e2 = al.EXT_SOURCE_2.fillna(al.EXT_SOURCE_2.median())
    term = (al.AMT_CREDIT / al.AMT_ANNUITY).values
    Z = np.column_stack([f1, e2, f3, term / np.nanstd(term) * 0.1]).astype(np.float32)
    Ztr = Z[:len(y)]
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Ztr, y):
        m = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=2).fit(Ztr[a], y[a])
        oof[b] = m.predict_proba(Ztr[b])[:, 1]
    solo = roc_auc_score(y, oof)
    np.save(f"preds/sweep_{name}_oof.npy", oof)
    log_result(name, solo, gate(oof), "keep" if gate(oof) > BASELINE + 0.0002 else "drop", f"k={k}")

knn_member("knn400")

# ---------- experiments 6-8: new person keys (data-engineering hunt) ----------
def key_test(name, extra):
    if name in done: return
    key = (al["CODE_GENDER"].astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str) + extra)
    codes = pd.factorize(key)[0]
    my_pid = (codes[:len(y)], codes[len(y):])
    X, _ = FR["bln"]
    oof = quick_oof(X, my_pid, name)
    solo = roc_auc_score(y, oof)
    np.save(f"preds/sweep_{name}_oof.npy", oof)
    log_result(name, solo, gate(oof), "keep" if gate(oof) > BASELINE + 0.0002 else "drop")

key_test("key_car", "_" + al["OWN_CAR_AGE"].fillna(-1).astype(int).astype(str))
key_test("key_occ", "_" + al["OCCUPATION_TYPE"].fillna("na").astype(str))
key_test("key_phone_car", "_" + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str)
         + "_" + al["OWN_CAR_AGE"].fillna(-1).astype(int).astype(str))

# ---------- experiment 9: OOF target encoding of organization ( Session 6 style encoding ) ----------
def org_te(name):
    if name in done: return
    X, _ = FR["bln"]
    org_all = al["ORGANATION_TYPE"].astype(str).str[:2] if False else al["ORGANIZATION_TYPE"].astype(str).str[:2]
    org_tr = org_all.iloc[:len(y)].reset_index(drop=True)
    te = np.zeros(len(al))
    gm_full = y.mean()
    # out-of-fold encoding for train rows
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(org_tr, y):
        stats = pd.Series(y[a]).groupby(org_tr.iloc[a]).agg(["mean", "count"])
        gm = y[a].mean()
        o = org_tr.iloc[b]
        m = o.map(stats["mean"]); c = o.map(stats["count"]).fillna(0)
        te[b] = np.where(c > 20, (m * c + gm * 20) / (c + 20), gm)
    # full-train encoding for test rows
    stats = pd.Series(y).groupby(org_tr).agg(["mean", "count"])
    o = org_all.iloc[len(y):]
    m = o.map(stats["mean"]); c = o.map(stats["count"]).fillna(0)
    te[len(y):] = np.where(c > 20, (m * c + gm_full * 20) / (c + 20), gm_full)
    X2 = X.assign(org_te=pd.Series(te[:len(y)].values))
    oof = quick_oof(X2, pid, name)
    solo = roc_auc_score(y, oof)
    np.save(f"preds/sweep_{name}_oof.npy", oof)
    log_result(name, solo, gate(oof), "keep" if gate(oof) > BASELINE + 0.0002 else "drop")

org_te("org_te")

# ---------- experiment 10: caruana ensemble selection on everything cached ----------
def caruana(name):
    if name in done: return
    pool = {k: np.array(v) for k, v in oof_cache.items()}
    for f in os.listdir("preds"):
        if f.startswith("sweep_") and f.endswith("_oof.npy"):
            pool[f[6:-8]] = L(np.load(f"preds/{f}"))
    pool = {k: L(v) if np.max(v) <= 1 and np.min(v) >= 0 else v for k, v in pool.items()}
    keys = list(pool)
    P = np.column_stack([pool[k] for k in keys])
    # honest: select on half, apply to other half
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(P, y):
        idx = np.zeros(P.shape[1], dtype=int); best = 0
        cur = np.zeros(len(a))
        for it in range(60):
            cands = (cur[:, None] * it + P[a]) / (it + 1)
            aucs = [roc_auc_score(y[a], c) for c in cands.T]
            j = int(np.argmax(aucs))
            if aucs[j] <= best and it > 5:
                break
            best = aucs[j]; cur = (cur * it + P[a, j]) / (it + 1); idx[j] += 1
        w = idx / idx.sum()
        out[b] = P[b] @ w
    honest = roc_auc_score(y, out)
    log_result(name, None, honest, "keep" if honest > BASELINE + 0.0002 else "drop",
               f"pool={len(keys)}")

caruana("caruana_blend")

print("SWEEP DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
