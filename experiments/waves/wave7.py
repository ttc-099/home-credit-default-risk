# wave 7: five genuinely untried idea classes
# A) test-side twin averaging: label-free variance reduction on same-person prediction pairs
# B) boosting variants: dart, goss, extra_trees (diversity members)
# C) listwise ranking objective (rank_xendcg, one giant group per fold - AUC is a ranking metric)
# D) interaction-limited trees (max_interaction_depth 1 = additive, 2)
# E) sklearn HistGradientBoosting member
# guards: baseline re-assert, try/except per section, shape asserts, int casts, no early stop with dart
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave7_results.csv"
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

def gate_blend_oof():
    """returns the 2-fold honest blend OOF scores (not AUC) for label-free transforms"""
    M = np.column_stack([np.array(oof_cache[k]) for k in names])
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return M, out

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    assert M.shape[0] == len(y)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate()
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT - verdicts from this run are void"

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

def quick_oof(X, seed=42, params=None, fit_kw=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], pid2[0][a], [(X.iloc[b], pid2[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        kw = dict(eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
        if fit_kw: kw.update(fit_kw)
        m.fit(Xa, y[a], **kw)
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y), f"{name}: oof length {len(oof)} != {len(y)}"
    np.save(f"preds/wave7_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- A. twin prediction averaging (label-free transform of the blend) ----------
if "twin_avg" not in done:
    try:
        M, blend = gate_blend_oof()
        base_auc = roc_auc_score(y, blend)
        assert abs(base_auc - BASELINE) < 0.0003
        for key_name, keyfn in [
            ("base", lambda: (al["CODE_GENDER"].astype(str) + "_"
                              + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
                              + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str))),
            ("phone", lambda: None)]:
            if key_name == "phone":
                k = (al["CODE_GENDER"].astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str))
            else:
                k = keyfn()
            codes = pd.factorize(k)[0][:len(y)]
            df = pd.DataFrame({"pid": codes, "p": blend})
            sz = df["pid"].value_counts()
            multi = df[df["pid"].map(sz) > 1]
            for strength, tag in [(1.0, "avg"), (0.5, "half")]:
                out = blend.copy()
                for pid, grp in multi.groupby("pid"):
                    idx = grp.index.values
                    m = grp["p"].mean()
                    out[idx] = (1 - strength) * blend[idx] + strength * m
                auc = roc_auc_score(y, out)
                log_result(f"twin_{key_name}_{tag}", None, auc,
                           "KEEP" if auc > BASELINE + 0.0002 else "drop",
                           f"{len(multi)} rows in twin groups, strength {strength}")
    except Exception:
        print("[twin_avg] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. boosting variants ----------
try:
    if "dart_member" not in done:
        p = dict(QUICK); p.update(boosting="dart", learning_rate=0.03)
        # dart: fixed trees, no early stopping
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=800, random_state=42, **p)
            m.fit(Xa, y[a])
            oof[b] = m.predict_proba(Xb)[:, 1]
        run("dart_member", oof, roc_auc_score(y, oof), "dart, 800 trees fixed")
    if "goss_member" not in done:
        p = dict(QUICK); p.update(boosting="goss")
        oof = quick_oof(X_bln, params=p)
        run("goss_member", oof, roc_auc_score(y, oof), "goss boosting")
    if "extratrees_member" not in done:
        p = dict(QUICK); p.update(extra_trees=True)
        oof = quick_oof(X_bln, params=p)
        run("extratrees_member", oof, roc_auc_score(y, oof), "extra_trees splits")
except Exception:
    print("[boost-variants] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. listwise ranking objective ----------
try:
    if "rank_member" not in done:
        p = dict(QUICK); p.update(objective="rank_xendcg", n_estimators=1200, learning_rate=0.03)
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(**p, random_state=42)
            m.fit(Xa, y[a].astype(int), group=np.array([len(a)]))
            oof[b] = m.predict(Xb)          # ranking models: raw scores via predict
        run("rank_member", oof, roc_auc_score(y, oof), "rank_xendcg, single group per fold")
except Exception:
    print("[rank] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- D. interaction-limited trees ----------
try:
    for d in (1, 2):
        nm = f"midepth{d}"
        if nm in done: continue
        p = dict(QUICK); p.update(max_interaction_depth=d)
        oof = quick_oof(X_bln, params=p)
        run(nm, oof, roc_auc_score(y, oof), f"max_interaction_depth {d}")
except Exception:
    print("[mi-depth] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- E. sklearn HistGradientBoosting member ----------
try:
    if "hgb_member" not in done:
        from sklearn.ensemble import HistGradientBoostingClassifier
        cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]
        nums = [c for c in X_bln.columns if c not in cats]
        codes = {c: X_bln[c].astype("category").cat.codes for c in cats}
        card = {c: int(codes[c].max()) + 2 for c in cats}
        Xh = X_bln[nums].copy()
        for c in cats:
            Xh[c] = codes[c].astype(np.float64).where(codes[c] >= 0, np.nan)
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xh, y):
            Xa, Xb = cv.add_person(Xh.iloc[a], y[a], pid2[0][a], [(Xh.iloc[b], pid2[0][b])])
            m = HistGradientBoostingClassifier(learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=25,
                                               l2_regularization=1.0, early_stopping=True,
                                               categorical_features=[Xa.columns.get_loc(c) for c in cats],
                                               random_state=42)
            m.fit(Xa, y[a])
            oof[b] = m.predict_proba(Xb)[:, 1]
        run("hgb_member", oof, roc_auc_score(y, oof), "sklearn hgb with native categoricals")
except Exception:
    print("[hgb] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

print("WAVE7 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
