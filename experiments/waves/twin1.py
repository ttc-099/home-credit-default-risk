# twin analysis: measure the duplicate-person gold, then simulate a twin-anchored blend honestly
# guards: int casts, shape asserts, per-section try/except, baseline re-assert
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

t0 = time.time()
BASELINE = 0.77329

tr = pd.read_csv("input/train.csv")
te = pd.read_csv("input/test.csv")
n_tr, n_te = len(tr), len(te)
y = tr["TARGET"].values.astype(np.float64)
al = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
print(f"train {n_tr} test {n_te} | base rate {y.mean():.4f}", flush=True)

# keys: BASE (gender + age@id-issue + age@registration), PHONE (adds age@phone-change)
BASE_KEY = (al["CODE_GENDER"].astype(str) + "_"
            + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
            + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str))
PHONE_KEY = BASE_KEY + "_" + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str)

def twin_report(name, key):
    codes = pd.factorize(key)[0]
    ptr, pte = codes[:n_tr], codes[n_tr:]
    df = pd.DataFrame({"pid": codes, "is_tr": np.r_[np.ones(n_tr, bool), np.zeros(n_te, bool)]})
    g = df.groupby("pid")["is_tr"].agg(["size", "sum"])
    multi = g[g["size"] > 1]
    tr_only = ((multi["sum"] == multi["size"])).sum()
    te_only = (multi["sum"] == 0).sum()
    span = ((multi["sum"] > 0) & (multi["sum"] < multi["size"])).sum()
    # test rows with >=1 train twin
    grp_tr = pd.Series(ptr).map(pd.Series(y).groupby(ptr).count()) if False else None
    cnt_tr = pd.DataFrame({"pid": ptr}).pid.map(pd.Series(ptr).value_counts())
    test_with_twin = int((pd.DataFrame({"pid": pte}).pid.map(pd.Series(ptr).value_counts()).fillna(0) > 0).sum())
    # within-train twin label agreement (all pairs within multi-member train groups)
    tr_multi = pd.DataFrame({"pid": ptr, "y": y})
    sz = tr_multi["pid"].value_counts()
    tr_multi = tr_multi[tr_multi["pid"].map(sz) > 1]
    agree, pairs = np.nan, 0
    if len(tr_multi):
        ps, ys = tr_multi["pid"].values, tr_multi["y"].values
        order = np.argsort(ps, kind="stable"); ps, ys = ps[order], ys[order]
        same = np.r_[ps[1:] == ps[:-1], False]
        pairs = int(same.sum())
        if pairs: agree = float((ys[1:][same[:-1] + np.r_[False, same[1:-1]]] == ys[:-1][same[:-1] + np.r_[False, same[1:-1]]]).mean())
    print(f"[{name}] groups>1: {len(multi)} | span tr+te: {span} | tr-only: {tr_only} | test rows w/ train twin: {test_with_twin} ({100*test_with_twin/n_te:.1f}%) | train twin pairs: {pairs} | label agreement: {agree}", flush=True)
    return ptr, pte, pairs, agree

try:
    ptr_b, pte_b, pairs_b, agree_b = twin_report("BASE", BASE_KEY)
except Exception:
    print(traceback.format_exc(), flush=True)
try:
    ptr_p, pte_p, pairs_p, agree_p = twin_report("PHONE", PHONE_KEY)
except Exception:
    print(traceback.format_exc(), flush=True)

# false-positive probe: are BASE-key twins the same person? compare stable fields within pairs vs random pairs
try:
    def pair_stats(ptr, label):
        d = pd.DataFrame({"pid": ptr, "inc": al["AMT_INCOME_TOTAL"].values[:n_tr],
                          "occ": al["OCCUPATION_TYPE"].values[:n_tr], "org": al["ORGANIZATION_TYPE"].values[:n_tr],
                          "e2": al["EXT_SOURCE_2"].values[:n_tr], "gender": al["CODE_GENDER"].values[:n_tr],
                          "birth": al["DAYS_BIRTH"].values[:n_tr]})
        sz = d["pid"].value_counts(); m = d[d["pid"].map(sz) > 1].sort_values("pid")
        a1 = m.iloc[::2]; a2 = m.iloc[1::2]; keep = (a1["pid"].values == a2["pid"].values)
        a1, a2 = a1[keep], a2[keep]
        rng = np.random.default_rng(0)
        r2 = d.iloc[rng.permutation(len(d))[:len(a1)]].reset_index(drop=True)
        r1 = d.iloc[rng.permutation(len(d))[:len(a1)]].reset_index(drop=True)
        def rep(x, z):
            return (pd.Series(np.abs(x - z) / (np.abs(x) + 1e-9)).median(),
                    (x.round(-0) == z.round(-0)).mean())
        inc_t = float((np.abs(a1["inc"].values - a2["inc"].values) / a2["inc"].values).clip(0, 5).mean())
        inc_r = float((np.abs(r1["inc"].values - r2["inc"].values) / r2["inc"].values).clip(0, 5).mean())
        occ_t = float((a1["occ"].fillna("na").values == a2["occ"].fillna("na").values).mean())
        occ_r = float((r1["occ"].fillna("na").values == r2["occ"].fillna("na").values).mean())
        print(f"[{label}] twin-pairs {len(a1)} | income rel-diff: twin {inc_t:.3f} vs random {inc_r:.3f} | occ match: {occ_t:.2f} vs {occ_r:.2f}", flush=True)
        # exact-duplicate probe on ALL 33 shared columns (train+test)
        shared = [c for c in tr.columns if c != "TARGET"]
        full_dup = al.duplicated(subset=shared, keep=False)
        fd_tr = full_dup[:n_tr]; fd_te = full_dup[n_tr:]
        grp_dup = pd.DataFrame({"pid": np.arange(len(al))[full_dup], "is_tr": al["is_tr"].values[full_dup] if "is_tr" in al else np.r_[np.ones(n_tr, bool), np.zeros(n_te, bool)][full_dup]})
        dup_all = int(full_dup.sum())
        print(f"[{label}] exact dup rows (all 33 cols, train+test): {dup_all} of {len(al)}", flush=True)
    pair_stats(ptr_b, "BASE-probe")
except Exception:
    print(traceback.format_exc(), flush=True)

# honest simulation: twin-anchored blend on the 2-fold gate (override only from the other half)
try:
    cache = json.load(open("oof_cache.json"))
    names = list(cache)
    M = np.column_stack([np.array(cache[k]) for k in names])
    def fit_weights(Ma, ya):
        k = Ma.shape[1]; w = np.ones(k) / k; best = roc_auc_score(ya, Ma @ w)
        for _ in range(5):
            for i in range(k):
                for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                    w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                    if w2.sum() == 0: continue
                    w2 /= w2.sum(); v = roc_auc_score(ya, Ma @ w2)
                    if v > best: best, w = v, w2
        return w
    assert len(M) == n_tr, f"cache rows {len(M)} != train {n_tr}"

    # twin label lookup by pid (train only)
    def build_twin_map(ptr):
        df = pd.DataFrame({"pid": ptr, "y": y})
        return df.groupby("pid")["y"].agg(["sum", "count"])

    for key_name, ptr in [("BASE", ptr_b), ("PHONE", ptr_p)]:
        tm = build_twin_map(ptr)
        for rule, alpha in [("hard", 1.0), ("soft70", 0.7), ("soft50", 0.5), ("soft30", 0.3)]:
            out = np.zeros(n_tr)
            overridden = 0
            for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
                w = fit_weights(M[a], y[a])
                pb = M[b] @ w
                # twins whose group has at least one member in half a (training side)
                s_a = pd.Series(y[a]).groupby(ptr[a]).agg(["sum", "count"])
                pmap = s_a["sum"].reindex(ptr[b]).fillna(0).values
                nmap = s_a["count"].reindex(ptr[b]).fillna(0).values
                has_twin = nmap > 0
                twin_rate = np.divide(pmap, nmap, out=np.full(len(b), np.nan), where=nmap > 0)
                ov = has_twin & np.isfinite(twin_rate)
                anchored = pb.copy()
                anchored[ov] = (1 - alpha) * pb[ov] + alpha * twin_rate[ov]
                overridden += int(ov.sum())
                out[b] = anchored
            auc = roc_auc_score(y, out)
            print(f"[sim {key_name} {rule}] honest {auc:.5f} ({auc-BASELINE:+.5f}) | rows anchored per half-sum {overridden}", flush=True)
except Exception:
    print(traceback.format_exc(), flush=True)

print(f"TWIN ANALYSIS DONE in {(time.time()-t0)/60:.1f} min", flush=True)
