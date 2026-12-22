# wave 41: seed-deepening for the two heaviest members (the last unrun micro-vein)
# tuned_xgb (0.245) and phone_lgb (0.215) carry 46% of the blend and sit at 3 refit seeds each.
# v14-era measurement: 3->6 seeds on OOF members = +0.00003 honest. test-side expectation ~+0.00002-4.
# recipes copied exactly from the v13 notebook: PHONE_LGB on bln+pid2, XGB_TUNED on ln+pid.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

import gc
import lightgbm as lgb
import xgboost as xgb
import cv

cache = pd.read_pickle("bag22_cache.pkl")
X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
del cache; gc.collect()

fc = pd.read_pickle("feat_cache.pkl")
X_ln_tr, X_ln_te = fc["frames"]["ln"][0], fc["frames"]["ln"][1]
pid_tr, pid_te = fc["pid2"][0], fc["pid2"][1]
del fc; gc.collect()

PHONE_LGB = dict(objective="binary", learning_rate=0.015, num_leaves=24, min_child_samples=200,
                 colsample_bytree=0.25, subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0,
                 min_split_gain=0.0, max_bin=63, cat_smooth=100.0, min_data_per_group=50,
                 verbose=-1, n_jobs=2)
XGB_TUNED = dict(learning_rate=0.02, max_depth=4, min_child_weight=5.0, subsample=1.0,
                 colsample_bytree=0.2, reg_lambda=20.0, reg_alpha=2.0, gamma=0.0, max_bin=256)

# ---------- A. phone_lgb refits, seeds 13 and 777 ----------
try:
    for s in (13, 777):
        out = f"preds/wave41_phone_refit_s{s}.npy"
        if os.path.exists(out):
            print(f"[A] s{s} exists", flush=True); continue
        its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X_bln_tr, y):
            Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=s, **PHONE_LGB)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            its.append(int(m.best_iteration_))
        n_full = int(np.mean(its) * 1.1)
        Xf, Xt = cv.add_person(X_bln_tr, y, pid2_tr, [(X_bln_te, pid2_te)])
        m = lgb.LGBMClassifier(n_estimators=n_full, random_state=s, **PHONE_LGB)
        m.fit(Xf, y)
        np.save(out, m.predict_proba(Xt)[:, 1])
        print(f"[A] phone s{s}: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. tuned_xgb refits, seeds 13 and 777 ----------
try:
    X_all, X_te = cv.add_person(X_ln_tr, y, pid_tr, [(X_ln_te, pid_te)])
    for s in (13, 777):
        out = f"preds/wave41_xgb_refit_s{s}.npy"
        if os.path.exists(out):
            print(f"[B] s{s} exists", flush=True); continue
        its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X_ln_tr, y):
            Xa, Xb, _ = cv.add_person(X_ln_tr.iloc[a], y[a], pid_tr[a],
                                       [(X_ln_tr.iloc[b], pid_tr[b]), (X_ln_te, pid_te)])
            m = xgb.XGBClassifier(n_estimators=6000, tree_method="hist", enable_categorical=True,
                                  max_cat_to_onehot=1, eval_metric="auc", early_stopping_rounds=250,
                                  n_jobs=2, random_state=s, **XGB_TUNED)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
            its.append(int(m.best_iteration) + 1)
        n_full = int(np.mean(its) * 1.1)
        m = xgb.XGBClassifier(n_estimators=n_full, tree_method="hist", enable_categorical=True,
                              max_cat_to_onehot=1, n_jobs=2, random_state=s, **XGB_TUNED)
        m.fit(X_all, y)
        np.save(out, m.predict_proba(X_te)[:, 1])
        print(f"[B] xgb s{s}: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. ticket p29: p27 composition with 5-seed phone + xgb ----------
try:
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    phone5 = mean_L_npy([f"preds/wave33_phone_refit_s{s}.npy" for s in (42, 7, 2024)] +
                        [f"preds/wave41_phone_refit_s{s}.npy" for s in (13, 777)])
    xgb5 = mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in (42, 7, 2024)] +
                      [f"preds/wave41_xgb_refit_s{s}.npy" for s in (13, 777)])
    catstrong3 = np.mean([L(np.load("preds/wave33_catstrong_refit.npy")),
                          L(np.load("preds/wave37_catstrong_refit_s7.npy")),
                          L(np.load("preds/wave37_catstrong_refit_s2024.npy"))], 0)
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in (42, 7, 2024)]),
        "cat_strong": catstrong3,
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in (42, 7, 2024)]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in (42, 7, 2024)]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in (42, 7, 2024)]),
        "tuned_xgb":  xgb5,
        "phone_lgb":  phone5,
    }
    wsum = sum(W[k] for k in T7)
    mix_w = sum(W[k] * T7[k] for k in T7) / wsum
    f10_t = np.load("preds/wave20_fold10_refit_test.npy")
    catfam_refit = 0.5 * L(np.load("preds/wave36_catA_refit.npy")) + 0.5 * L(np.load("preds/wave36_catB_refit.npy"))
    test_logits = 0.85 * mix_w + 0.15 * (0.2 * f10_t + 0.8 * catfam_refit)
    r = rankdata(test_logits) / n_te
    path = "ship/p29_tri30refit5seed.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    p27 = pd.read_csv("ship/p27_tri30refit3.csv")["TARGET"].values
    print(f"[ticket] p29: sp_vs_p27 {spearmanr(chk.TARGET.values, p27)[0]:.6f} -> {path}", flush=True)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE41 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
