# wave 42: three techniques from public winning writeups, none measured in our ledger
# a. adversarial validation (1st-place tool): can a model tell train from test?
# b. auxiliary-task residuals (5th-place pattern): predict log AMT_ANNUITY from the applicant,
#    feed residual + prediction back as features, re-run the phone member.
# c. restack with one raw feature (1st-place L3): ExtraTrees depth 4 min_leaf 1000 on the
#    7 member OOF logits + log income, gated against the v13 mix.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier

os.environ.setdefault("OMP_NUM_THREADS", "2")
import lightgbm as lgb

BASELINE = 0.77329
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)
M = np.column_stack([np.array(oof_cache[k]) for k in names])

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

# ---------- A. adversarial validation ----------
try:
    cache = pd.read_pickle("bag22_cache.pkl")
    Xb, Xt = cache["Xtr"], cache["Xte"]
    del cache
    Xb2 = Xb.drop(columns=[c for c in Xb.columns if "prior" in c or "target" in c], errors="ignore")
    Xt2 = Xt[Xb2.columns]
    av = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=2)
    aucs = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xb2, np.zeros(len(Xb2))):
        Z = pd.concat([Xb2.iloc[a], Xt2], ignore_index=True)
        zy = np.concatenate([np.zeros(len(a)), np.ones(len(Xt2))])
        idx = np.arange(len(Z)); np.random.default_rng(0).shuffle(idx)
        av2 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=2)
        # score held-out train rows against full test sample
        av2.fit(pd.concat([Xb2.iloc[b], Xt2.iloc[:20000]], ignore_index=True),
                np.concatenate([np.zeros(len(b)), np.ones(20000)]))
        p_test = av2.predict_proba(Xt2.iloc[20000:])[:, 1]
        p_train = av2.predict_proba(Xb2)[:, 1]
        from sklearn.metrics import roc_auc_score as ras
        aucs.append(ras(np.concatenate([np.ones(len(p_test)), np.zeros(len(p_train))]),
                        np.concatenate([p_test, p_train])))
    print(f"[AV] train-vs-test auc {np.mean(aucs):.4f} (0.50 = identical, >0.55 = shift)", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. annuity auxiliary-task residuals + phone member re-run ----------
try:
    import cv
    fc = pd.read_pickle("feat_cache.pkl")
    al = fc["al"]
    base_cols = [c for c in al.columns if c not in ("TARGET", "SK_ID_CURR", "AMT_ANNUITY")]
    Z = al[base_cols].copy()
    for c in Z.columns:
        if Z[c].dtype == object or str(Z[c].dtype) in ("string", "str"):
            Z[c] = Z[c].astype("category")
    tgt = np.log1p(al.AMT_ANNUITY.fillna(al.AMT_ANNUITY.median()).values)
    known = al.AMT_ANNUITY.notna().values
    pred = np.zeros(len(Z))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(Z)), (tgt * 100).astype(int)):
        mr = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=2)
        mr.fit(Z.iloc[a][known[a]], tgt[a][known[a]])
        pred[b] = mr.predict(Z.iloc[b])
    resid = np.where(known, tgt - pred, np.nan)
    print(f"[B] annuity model r2-ish corr {np.corrcoef(tgt[known], pred[known])[0,1]:.4f}", flush=True)

    cache = pd.read_pickle("bag22_cache.pkl")
    Xb, Xt = cache["Xtr"], cache["Xte"]; ptr, pte = cache["pid_tr"], cache["pid_te"]
    del cache
    Xb = Xb.copy(); Xt = Xt.copy()
    Xb["ann_resid"] = resid[:n_tr]; Xt["ann_resid"] = resid[n_tr:]
    Xb["ann_pred"] = pred[:n_tr]; Xt["ann_pred"] = pred[n_tr:]
    PHONE_LGB = dict(objective="binary", learning_rate=0.015, num_leaves=24, min_child_samples=200,
                     colsample_bytree=0.25, subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0,
                     min_split_gain=0.0, max_bin=63, cat_smooth=100.0, min_data_per_group=50,
                     verbose=-1, n_jobs=2)
    oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xb, y):
        Xa, Xb_ = cv.add_person(Xb.iloc[a], y[a], ptr[a], [(Xb.iloc[b], ptr[b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **PHONE_LGB)
        m.fit(Xa, y[a], eval_set=[(Xb_, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb_)[:, 1]
    np.save("preds/wave42_annresid_phone_oof.npy", oof)
    from scipy.special import logit
    L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
    solo_new = roc_auc_score(y, oof)
    phone_ref = L(np.array(oof_cache["phone_lgb"]))
    solo_ref = roc_auc_score(y, phone_ref)
    h = honest(np.column_stack([M, L(oof)]))
    print(f"[B] phone solo with ann-resid {solo_new:.5f} vs ref {solo_ref:.5f} | gate {h:.5f} "
          f"({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. restack with one raw feature ----------
try:
    from scipy.special import logit
    L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
    W = json.load(open("v13_weights.json"))
    v13_oof = sum(W[k] * M[:, names.index(k)] for k in W) / sum(W.values())
    fc = pd.read_pickle("feat_cache.pkl")
    inc = np.log1p(fc["al"].AMT_INCOME_TOTAL.fillna(fc["al"].AMT_INCOME_TOTAL.median()).values[:n_tr])
    del fc
    R = np.column_stack([M[:, names.index(k)] for k in W] + [inc])
    # nested oof: inner 5-fold produces stacker oof, outer honest gate
    stack_oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(R, y):
        et = ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=1000,
                                  max_features=1.0, n_jobs=2, random_state=42)
        et.fit(R[a], y[a])
        stack_oof[b] = et.predict_proba(R[b])[:, 1]
    blend = 0.5 * v13_oof + 0.5 * L(stack_oof)
    mix_auc = roc_auc_score(y, v13_oof)
    print(f"[C] restack solo {roc_auc_score(y, L(stack_oof)):.5f} | v13 mix ref {mix_auc:.5f} | "
          f"50/50 {roc_auc_score(y, blend):.5f}", flush=True)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE42 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
