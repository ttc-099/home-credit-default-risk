# wave 2: aggressive hunt. waits for wave 1 to release the cpu, then runs a large queue of
# quick CV-gated experiments. every result appends to wave2_results.csv; keeps are cached.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, subprocess
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave2_results.csv"
t0 = time.time()

# wait for wave 1 to finish (max 5 h)
def wave1_alive():
    out = subprocess.run(["pgrep", "-f", "sweep_overnight"], capture_output=True, text=True)
    return out.stdout.strip() != ""
waited = 0
while wave1_alive() and waited < 5 * 3600:
    time.sleep(60); waited += 60
print(f"wave 1 released cpu after {waited/60:.0f} min of waiting", flush=True)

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
    df = pd.concat([df, row], ignore_index_index=False) if False else pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

done = set(pd.read_csv(RES)["name"].tolist()) if os.path.exists(RES) else set()

import lightgbm as lgb
import exp_v11_blocks
from exp_v9 import v9_frame, pid
import cv
from exp_final import LGB_FINAL

FEAT_CACHE = "feat_cache.pkl"
cache = pd.read_pickle(FEAT_CACHE)
FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
X_bln, Xt_bln = FR["bln"]

QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, my_pid, seed=42, params=None, extra_eval=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    return oof

def run(name, oof, solo, note=""):
    np.save(f"preds/wave2_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- A. person-key space: systematic compositions ----------
BASE_KEY = ((al["CODE_GENDER"].astype(str) + "_"
             + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
             + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)))
KEY_PARTS = {
    "phone": (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str),
    "car": al["OWN_CAR_AGE"].fillna(-1).astype(int).astype(str),
    "occ": al["OCCUPATION_TYPE"].fillna("na").astype(str),
    "org": al["ORGANIZATION_TYPE"].astype(str).str[:3],
    "edu": al["NAME_EDUCATION_TYPE"].astype(str),
    "incq": (al["AMT_INCOME_TOTAL"] // 20000).astype(int).astype(str),
    "kids": al["CNT_CHILDREN"].astype(int).astype(str),
}
KEY_COMBOS = [
    ("key_phone_car", ["phone", "car"]),
    ("key_phone_occ", ["phone", "occ"]),
    ("key_phone_car_occ", ["phone", "car", "occ"]),
    ("key_phone_incq", ["phone", "incq"]),
    ("key_phone_edu", ["phone", "edu"]),
    ("key_phone_org", ["phone", "org"]),
    ("key_phone_kids", ["phone", "kids"]),
    ("key_car_occ_edu", ["car", "occ", "edu"]),
]
for name, parts in KEY_COMBOS:
    if name in done: continue
    key = BASE_KEY
    for p in parts:
        key = key + "_" + KEY_PARTS[p]
    codes = pd.factorize(key)[0]
    my_pid = (codes[:len(y)], codes[len(y):])
    oof = quick_oof(X_bln, my_pid)
    run(name, oof, roc_auc_score(y, oof), "+".join(parts))

# ---------- B. recency-weighted person prior as columns ----------
if "recency_prior" not in done:
    def recency_prior(days_gap, half_life=365.0):
        F = pd.DataFrame(index=al.index)
        h = pd.DataFrame({"p": pid2[0].tolist() + pid2[1].tolist(), "t": -al.DAYS_BIRTH.values})
        h = h.reset_index().sort_values(["p", "t"])
        g = h.groupby("p")
        F["days_last"] = (h["t"] - g["t"].shift(1)).values
        return F.sort_index().reset_index(drop=True)
    F = recency_prior(None)
    X2 = X_bln.assign(prior_days_gap=F["days_gap"] if "days_gap" in F else F["days_last"])
    oof = quick_oof(X2, pid2)
    run("recency_prior", oof, roc_auc_score(y, oof), "days since prev app as column")

# ---------- C. monotone constraints on ext scores ----------
if "mono_ext" not in done:
    # constraint list must match the matrix AFTER add_person appends its 3 pid columns
    mono = [1 if c in ("ext1", "ext2", "ext3") else 0 for c in X_bln.columns] + [0, 0, 0]
    params = dict(QUICK); params["monotone_constraints"] = mono
    oof = quick_oof(X_bln, pid2, params=params)
    run("mono_ext", oof, roc_auc_score(y, oof), "monotone +1 on ext1/2/3")

# ---------- D. random-subspace mini-stack ----------
if "rss_stack" not in done:
    rng = np.random.RandomState(7)
    cols = list(X_bln.columns)
    subs = []
    for k in range(6):
        pick = rng.choice(cols, size=max(20, len(cols) // 3), replace=False)
        subs.append(X_bln[pick])
    meta = np.zeros((len(y), len(subs)))
    for i, Xs in enumerate(subs):
        meta[:, i] = quick_oof(Xs, pid2)
    m_oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(meta, y):
        w = nnls(meta[a], y[a])[0]
        m_oof[b] = meta[b] @ w
    run("rss_stack", m_oof, roc_auc_score(y, m_oof), "6 random 1/3-subspaces nnls-stacked")

# ---------- E. rank-space blend of the cached members (pure numpy) ----------
if "rank_blend" not in done:
    R = np.column_stack([pd.Series(oof_cache[k]).rank().values / len(y) for k in names])
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(R, y):
        out[b] = R[b] @ fit_weights(R[a], y[a])
    h = roc_auc_score(y, out)
    log_result("rank_blend", None, h, "KEEP" if h > BASELINE + 0.0002 else "drop", "ranks not logits")

# ---------- F. nnls blend in logit space ----------
if "nnls_blend" not in done:
    M = np.column_stack([np.array(oof_cache[k]) for k in names])
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ nnls(M[a], y[a])[0]
    h = roc_auc_score(y, out)
    log_result("nnls_blend", None, h, "KEEP" if h > BASELINE + 0.0002 else "drop", "nnls weights")

# ---------- G. random search around the tuned params ----------
RS = [
    ("rs1_lr01_l32", dict(learning_rate=0.01, num_leaves=32)),
    ("rs2_lr03_l16", dict(learning_rate=0.03, num_leaves=16)),
    ("rs3_col25", dict(colsample_bytree=0.25)),
    ("rs4_col10", dict(colsample_bytree=0.10)),
    ("rs5_lam40", dict(reg_lambda=40.0)),
    ("rs6_lam5", dict(reg_lambda=5.0)),
    ("rs7_mcs800", dict(min_child_samples=800)),
    ("rs8_bin127", dict(max_bin=127)),
    ("rs9_sl0.7", dict(subsample=0.7)),
    ("rs10_lr005", dict(learning_rate=0.005, num_leaves=16, min_child_samples=600)),
]
for name, over in RS:
    if name in done: continue
    params = dict(QUICK); params.update(over)
    oof = quick_oof(X_bln, pid2, params=params)
    run(name, oof, roc_auc_score(y, oof), str(over))

# ---------- H. fraud-digit + heaping features ----------
if "digit_fraud" not in done:
    inc = al["AMT_INCOME_TOTAL"]
    F = pd.DataFrame({
        "inc_round_k": (inc % 1000 == 0).astype(int).values,
        "inc_round_500": (inc % 500 == 0).astype(int).values,
        "age_heap": ((-al.DAYS_BIRTH % 365) < 7).astype(int).values,
        "credit_round_10k": (al.AMT_CREDIT % 10000 == 0).astype(int).values,
        "annuity_round_100": (al.AMT_ANNUITY.fillna(-1) % 100 == 0).astype(int).values,
    })
    X2 = pd.concat([X_bln, F], axis=1)
    oof = quick_oof(X2, pid2)
    run("digit_fraud", oof, roc_auc_score(y, oof), "rounding/heaping flags")

# ---------- I. pseudo-labeling (the untried front) ----------
if "pseudo_blend" not in done:
    # confident test predictions from the shipped v13 file become extra training rows
    sub = pd.read_csv("input/sample_submission.csv")
    # v13's shipped preds were not copied; rebuild approximate pseudo-labels from the blend gate instead:
    # use the fitted blend OOF as the labeling model is not possible for test rows, so use member
    # test-average where available: we only have OOFs here, so approximate pseudo-labels from a
    # full-fit quick model on all rows
    Xa_all, _ = cv.add_person(X_bln, y, pid2[0], [(Xt_bln, pid2[1])])
    m = lgb.LGBMClassifier(n_estimators=900, random_state=42, **QUICK)
    m.fit(Xa_all, y)
    pte = m.predict_proba(Xt_bln)[:, 1]
    conf = (pte > 0.97) | (pte < 0.03)
    print(f"pseudo-labels: {conf.sum()} confident test rows of {len(pte)}", flush=True)
    Xps = pd.concat([X_bln, Xt_bln[conf].reset_index(drop=True)], ignore_index=True)
    yps = np.concatenate([y, (pte[conf] > 0.5).astype(int)])
    oof = np.zeros(len(y))
    idx_all = np.arange(len(Xps))
    real_mask = np.zeros(len(Xps), dtype=bool); real_mask[:len(y)] = True
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xps, yps):
        Xa, Xb = cv.add_person(Xps.iloc[a], yps[a], np.concatenate([pid2[0], pid2[1]])[a],
                               [(Xps.iloc[b], np.concatenate([pid2[0], pid2[1]])[b])])
        m2 = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **QUICK)
        # early stop on the real rows of the validation fold only
        m2.fit(Xa, yps[a], eval_set=[(Xb[real_mask[b]], yps[b][real_mask[b]])], eval_metric="auc",
               callbacks=[lgb.early_stopping(250, verbose=False)])
        rb = b[real_mask[b]]
        oof[rb - 0] = m2.predict_proba(Xb[real_mask[b]])[:, 1]
    run("pseudo_blend", oof, roc_auc_score(y, oof), f"{int(conf.sum())} pseudo rows")

# final re-gate with every KEEP
keeps = []
for f in os.listdir("preds"):
    if (f.startswith("wave2_") or f.startswith("sweep_")) and f.endswith("_oof.npy"):
        keeps.append(f)
all_oofs = {k: np.array(v) for k, v in oof_cache.items()}
for f in keeps:
    all_oofs[f.split("_oof")[0]] = np.load(f"preds/{f}")
keys = list(all_oofs)
M = np.column_stack([all_oofs[k] for k in keys])
out = np.zeros(len(y))
for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
    out[b] = M[b] @ fit_weights(M[a], y[a])
print(f"FINAL wave2 pool honest {roc_auc_score(y, out):.5f} | members {len(keys)}", flush=True)
print("WAVE2 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
