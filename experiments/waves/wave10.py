# wave 10: error-driven diagnosis - WHERE does the blend misrank?
# for every segment (categorical value, numeric decile, missingness cell, twin status):
#   local AUC, size, and headroom upper bound if the segment ranked at global AUC
# significance: segments must hold after a simple split-half stability check
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

t0 = time.time()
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

# honest blend OOF
M = np.column_stack([np.array(oof_cache[k]) for k in names])
blend = np.zeros(len(y))
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
    blend[b] = M[b] @ fit_weights(M[a], y[a])
global_auc = roc_auc_score(y, blend)
print(f"[diag] global honest blend AUC {global_auc:.5f}", flush=True)

cache_pk = pd.read_pickle("feat_cache.pkl")
al = cache_pk["al"]; pid2 = cache_pk["pid2"]
n_tr = len(y)
tr_al = al.iloc[:n_tr]

# split-half stability helper
rng = np.random.default_rng(0)
half = rng.random(n_tr) < 0.5

def seg_report(mask, label, min_n=800):
    n = int(mask.sum())
    if n < min_n: return None
    ys, ps = y[mask], blend[mask]
    if ys.sum() < 20 or (1 - ys).sum() < 20: return None
    auc = roc_auc_score(ys, ps)
    # stability: both halves must be below global - 0.01 to count
    a1 = roc_auc_score(ys[half[mask]], ps[half[mask]]) if ys[half[mask]].sum() > 5 and (1-ys[half[mask]]).sum() > 5 else np.nan
    a2 = roc_auc_score(ys[~half[mask]], ps[~half[mask]]) if ys[~half[mask]].sum() > 5 and (1-ys[~half[mask]]).sum() > 5 else np.nan
    stable = (a1 < global_auc - 0.01) and (a2 < global_auc - 0.01)
    return (label, n, float(ys.mean()), round(auc, 5), round(auc - global_auc, 5), stable)

rows = []
try:
    # categorical segments from raw application columns
    cat_cols = ["CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
                "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE",
                "NAME_CONTRACT_TYPE", "product"] if "product" in tr_al.columns else \
               ["CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
                "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE",
                "NAME_CONTRACT_TYPE"]
    for c in cat_cols:
        if c not in tr_al.columns: continue
        vc = tr_al[c].fillna("NA").value_counts()
        for val, cnt in vc.items():
            if cnt < 800: continue
            m = (tr_al[c].fillna("NA") == val).values
            r = seg_report(m, f"{c}={val}")
            if r: rows.append(r)
    # numeric deciles + missingness
    for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_INCOME_TOTAL", "DAYS_BIRTH",
              "DAYS_EMPLOYED", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_LAST_PHONE_CHANGE"]:
        if c not in tr_al.columns: continue
        s = tr_al[c]
        m_nan = s.isna().values
        if m_nan.sum() >= 800:
            r = seg_report(m_nan, f"{c}=missing")
            if r: rows.append(r)
        q = pd.qcut(s.fillna(s.median()), 10, duplicates="drop")
        for lev in q.cat.categories:
            m = (q == lev).values & ~m_nan
            r = seg_report(m, f"{c}={str(lev)}")
            if r: rows.append(r)
    # twin status segments
    sz = pd.Series(pid2[0]).map(pd.Series(pid2[0]).value_counts())
    r = seg_report((sz > 1).values, "in twin group")
    if r: rows.append(r)
    r = seg_report((sz == 1).values, "singleton person")
    if r: rows.append(r)
    # days_employed sentinel
    if "DAYS_EMPLOYED" in tr_al.columns:
        m = (tr_al["DAYS_EMPLOYED"] == 365243).values
        r = seg_report(m, "DAYS_EMPLOYED=sentinel")
        if r: rows.append(r)
except Exception:
    print(traceback.format_exc(), flush=True)

df = pd.DataFrame(rows, columns=["segment", "n", "pos_rate", "local_auc", "vs_global", "stable"])
df = df.sort_values("vs_global")
print("\n=== worst 25 segments (stable only) ===", flush=True)
print(df[df["stable"]].head(25).to_string(index=False), flush=True)
print("\n=== worst 10 (any, for context) ===", flush=True)
print(df.head(10).to_string(index=False), flush=True)
df.to_csv("wave10_segments.csv", index=False)
print(f"\nWAVE10 DIAG DONE in {(time.time()-t0)/60:.1f} min", flush=True)
