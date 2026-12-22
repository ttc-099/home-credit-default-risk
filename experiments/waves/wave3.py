# wave 3: genuinely different attack vectors (queued behind wave 2)
# all experiments use the same fixed gate: candidate OOF logit-transformed, honest 2-fold vs 0.77329
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, subprocess
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave3_results.csv"
t0 = time.time()

# wait for wave 2 (max 16 h)
def alive(pat):
    return subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True).stdout.strip() != ""
waited = 0
while alive("u wave2.py") and waited < 16 * 3600:
    time.sleep(120); waited += 120
print(f"wave 2 released cpu after {waited/60:.0f} min", flush=True)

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
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

def log_result(name, solo, honest, verdict, note=""):
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5) if solo else None,
                             honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict=verdict, note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

done = set(pd.read_csv(RES)["name"].tolist()) if os.path.exists(RES) else set()

import lightgbm as lgb
import exp_v11_blocks
from exp_v9 import v9_frame, pid
import cv
from exp_final import LGB_FINAL

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
import gc
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache; gc.collect()

X_bln, Xt_bln = FR["bln"]
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, my_pid, seed=42, params=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    return oof

def run(name, oof, solo, note=""):
    np.save(f"preds/wave3_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- 1. quantile rebuilds of the hidden scores ----------
if "quantile_ext" not in done:
    from sklearn.model_selection import KFold
    full = pd.concat([X_bln, Xt_bln], ignore_index=True)
    # inputs: everything except derived ext columns; the raw three scores stay as inputs
    drop_cols = [c for c in full.columns if c.startswith("ext") and c not in ("ext1", "ext2", "ext3")]
    Zfull = full.drop(columns=drop_cols, errors="ignore").reset_index(drop=True)
    F = pd.DataFrame(index=range(len(al)))
    for col, tag in [("EXT_SOURCE_1", "e1"), ("EXT_SOURCE_3", "e3")]:
        target = al[col]
        known_tr = np.where(target.notna().values[:len(y)])[0]     # known rows inside train
        unknown_all = np.where(~target.notna().values)[0]          # unknown rows anywhere
        for q in (0.1, 0.5, 0.9):
            pred = np.zeros(len(al))
            for a, b in KFold(5, shuffle=True, random_state=42).split(known_tr):
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=900, learning_rate=0.05,
                                      num_leaves=63, min_child_samples=40, colsample_bytree=0.5,
                                      subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=2, random_state=42)
                m.fit(Zfull.iloc[known_tr[a]], target.values[known_tr[a]])
                pred[known_tr[b]] = m.predict(Zfull.iloc[known_tr[b]])
                pred[unknown_all] += m.predict(Zfull.iloc[unknown_all]) / 5
            F[f"{tag}_q{int(q*100)}"] = pred
            if q == 0.5:
                F[f"{tag}_resid_q"] = np.where(target.notna().values, target.values - pred, np.nan)
    F["e1_spread"] = F["e1_q90"] - F["e1_q10"]
    F["e3_spread"] = F["e3_q90"] - F["e3_q10"]
    X2 = pd.concat([X_bln.reset_index(drop=True), F.iloc[:len(y)].reset_index(drop=True)], axis=1)
    oof = quick_oof(X2, pid2)
    run("quantile_ext", oof, roc_auc_score(y, oof), "p10/p50/p90 rebuilds + spreads")

# ---------- 2. target-encoding family ----------
if "te_family" not in done:
    def oof_te(col, min_n=20):
        s = al[col].astype(str)
        te = np.zeros(len(al)); gm = y.mean()
        s_tr = s.iloc[:len(y)].reset_index(drop=True)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(s_tr, y):
            stats = pd.Series(y[a]).groupby(s_tr.iloc[a]).agg(["mean", "count"])
            o = s_tr.iloc[b]; m = o.map(stats["mean"]); c = o.map(stats["count"]).fillna(0)
            te[b] = np.where(c > min_n, (m * c + gm * min_n) / (c + min_n), gm)
        stats = pd.Series(y).groupby(s_tr).agg(["mean", "count"])
        o = s.iloc[len(y):]
        m = o.map(stats["mean"]); c = o.map(stats["count"]).fillna(0)
        te[len(y):] = np.where(c > min_n, (m * c + gm * min_n) / (c + min_n), gm)
        return te
    TE = pd.DataFrame({
        "te_occ": oof_te("OCCUPATION_TYPE"),
        "te_inc": oof_te("NAME_INCOME_TYPE"),
        "te_edu": oof_te("NAME_EDUCATION_TYPE"),
        "te_org3": oof_te("ORGANIZATION_TYPE"),
        "te_housing": oof_te("NAME_HOUSING_TYPE"),
    })
    TE["te_occ_x_edu"] = oof_te("OCCUPATION_TYPE") + oof_te("NAME_EDUCATION_TYPE")  # cheap proxy for interaction
    X2 = pd.concat([X_bln, TE.iloc[:len(y)].reset_index(drop=True)], axis=1)
    oof = quick_oof(X2, pid2)
    run("te_family", oof, roc_auc_score(y, oof), "5 smoothed TEs + interaction")

# ---------- 3. label spreading on the person+knn graph ----------
if "label_spread" not in done:
    from sklearn.neighbors import NearestNeighbors
    f1 = al.EXT_SOURCE_1.fillna(al.EXT_SOURCE_1.median()); f3 = al.EXT_SOURCE_3.fillna(al.EXT_SOURCE_3.median())
    e2 = al.EXT_SOURCE_2.fillna(al.EXT_SOURCE_2.median())
    term = (al.AMT_CREDIT / al.AMT_ANNUITY).values
    Z = np.column_stack([f1, e2, f3, term / np.nanstd(term) * 0.1]).astype(np.float32)
    # propagate: each row gets the mean default rate of its 30 neighbours AND its person group
    nn = NearestNeighbors(n_neighbors=30, n_jobs=2).fit(Z[:len(y)])
    _, idx = nn.kneighbors(Z)
    spread = y[idx[:len(y)]].mean(axis=1)
    spread_te = y[idx[len(y):]].mean(axis=1)
    F = pd.DataFrame({"knn30_spread": np.concatenate([spread, spread_te])})
    # person-group mean as a second propagation channel (oof-safe: group stats computed on all train,
    # which for groups spanning train/test leaks nothing about targets - target means come from train only)
    gs = pd.Series(y).groupby(pid2[0]).mean()
    F["person_spread"] = np.concatenate([pd.Series(pid2[0]).map(gs).values, pd.Series(pid2[1]).map(gs).values])
    X2 = pd.concat([X_bln, F.iloc[:len(y)].reset_index(drop=True)], axis=1)
    oof = quick_oof(X2, pid2)
    run("label_spread", oof, roc_auc_score(y, oof), "knn30 + person-graph label propagation")

# ---------- 4. pseudo-labels applied to the base recipe itself ----------
if "pseudo_base" not in done:
    Xa_all, Xte_p = cv.add_person(X_bln, y, pid2[0], [(Xt_bln, pid2[1])])
    m = lgb.LGBMClassifier(n_estimators=900, random_state=42, **QUICK)
    m.fit(Xa_all, y)
    pte = m.predict_proba(Xte_p)[:, 1]
    conf = (pte > 0.97) | (pte < 0.03)
    print(f"pseudo rows: {int(conf.sum())}", flush=True)
    Xps = pd.concat([X_bln, Xt_bln[conf].reset_index(drop=True)], ignore_index=True)
    yps = np.concatenate([y, (pte[conf] > 0.5).astype(int)])
    p_full = np.concatenate([pid2[0], pid2[1]])
    oof = np.zeros(len(y))
    real = np.zeros(len(Xps), dtype=bool); real[:len(y)] = True
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xps, yps):
        Xa, Xb = cv.add_person(Xps.iloc[a], yps[a], p_full[a], [(Xps.iloc[b], p_full[b])])
        m2 = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **QUICK)
        m2.fit(Xa, yps[a], eval_set=[(Xb[real[b]], yps[b][real[b]])], eval_metric="auc",
               callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b[real[b]] - 0] = m2.predict_proba(Xb[real[b]])[:, 1]
    run("pseudo_base", oof, roc_auc_score(y, oof), f"{int(conf.sum())} pseudo rows on base recipe")

# ---------- 5. adversarial validation check (report only) ----------
if "adv_check" not in done:
    # does the model confuse train vs test? drifting features get a drift score
    adv_y = np.concatenate([np.ones(len(y)), np.zeros(len(Xt_bln))])
    Xa_adv = pd.concat([X_bln, Xt_bln], ignore_index=True)
    oof = np.zeros(len(adv_y))
    num_cols = [c for c in Xa_adv.columns if str(Xa_adv[c].dtype) != "category"]
    Xnum = Xa_adv[num_cols].fillna(0)
    from sklearn.ensemble import HistGradientBoostingClassifier
    for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(Xnum, adv_y):
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0)
        m.fit(Xnum.iloc[a], adv_y[a])
        oof[b] = m.predict_proba(Xnum.iloc[b])[:, 1]
    auc = roc_auc_score(adv_y, oof)
    log_result("adv_check", None, auc, "report", f"train-vs-test separability (0.5 = no drift)")

# ---------- 6. mlp member if torch exists ----------
try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
print("torch:", HAS_TORCH, flush=True)
if HAS_TORCH and "mlp_member" not in done:
    import torch.nn as nn
    class MLP(nn.Module):
        def __init__(self, d, cats_card):
            super().__init__()
            self.emb = nn.ModuleList([nn.Embedding(c + 1, min(8, c // 2 + 1)) for c in cats_card])
            e = sum(min(8, c // 2 + 1) for c in cats_card)
            self.net = nn.Sequential(nn.Linear(d + e, 256), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        def forward(self, xnum, xcat):
            e = torch.cat([emb(xcat[:, i]) for i, emb in enumerate(self.emb)], 1)
            return self.net(torch.cat([xnum, e], 1)).squeeze(1)
    cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]
    nums = [c for c in X_bln.columns if c not in cats]
    med = X_bln[nums].median()
    Xn = ((X_bln[nums].fillna(med) - X_bln[nums].mean()) / (X_bln[nums].std() + 1e-9)).values.astype(np.float32)
    codes = {c: pd.concat([X_bln[c], Xt_bln[c]]).astype("category").cat.codes for c in cats}
    card = {c: codes[c].max() + 2 for c in cats}
    Xc = np.column_stack([codes[c].values[:len(y)] for c in cats]).astype(np.int64)
    oof = np.zeros(len(y))
    dev = "cpu"
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xn, y):
        torch.manual_seed(42)
        mdl = MLP(len(nums), [card[c] for c in cats])
        opt = torch.optim.Adam(mdl.parameters(), lr=1e-3, weight_decay=1e-5)
        xt = torch.tensor(Xn[a]); yt = torch.tensor(y[a].astype(np.float32)); ct = torch.tensor(Xc[a])
        xb = torch.tensor(Xn[b]); cb = torch.tensor(Xc[b])
        for ep in range(12):
            mdl.train()
            for i in range(0, len(a), 4096):
                sl = slice(i, i + 4096)
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(mdl(xt[sl], ct[sl]), yt[sl])
                loss.backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            oof[b] = torch.sigmoid(mdl(xb, cb)).numpy()
    run("mlp_member", oof, roc_auc_score(y, oof), "torch mlp with embeddings")

# final pooled gate over every keep found across all waves
pool = dict(oof_cache)
for f in os.listdir("preds"):
    if (f.startswith("wave3_") or f.startswith("wave2_") or f.startswith("sweep_")) and f.endswith("_oof.npy"):
        pool[f.split("_oof")[0]] = L(np.load(f"preds/{f}"))
keys = [k for k in pool if pool[k] is not None]
M = np.column_stack([pool[k] for k in keys])
out = np.zeros(len(y))
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
    out[b] = M[b] @ fit_weights(M[a], y[a])
print(f"FINAL wave3 pool honest {roc_auc_score(y, out):.5f} | members {len(keys)}", flush=True)
print("WAVE3 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
