# wave 43: two defensible leftovers
# A. EXT imputer quality: the rebuild (corr 0.693/0.372/0.497) was never optimized - a stronger
#    regressor makes better ext_pred/ext_resid features, which cat_strong consumes directly.
# B. cat family third seed (42): catA/catB sit at 2 seeds; 3 seeds finishes the anchor leg.
#    then p30 = the p29 composition with the 3-seed catfam anchor.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

import gc
import lightgbm as lgb
from catboost import CatBoostClassifier
import cv

fc = pd.read_pickle("feat_cache.pkl")
FR = fc["frames"]; pid2 = fc["pid2"]; al = fc["al"]
base = FR["base"]
X_v10_tr, X_v10_te = base[0].copy(), base[1].copy()
del fc; gc.collect()

def predict_column_strong(Z, t, known, seed=42):
    pred = np.zeros(len(Z)); k_idx = np.where(known)[0]; u_idx = np.where(~known)[0]
    for a, b in KFold(5, shuffle=True, random_state=seed).split(k_idx):
        mm = lgb.LGBMRegressor(n_estimators=1800, learning_rate=0.03, num_leaves=96,
                               min_child_samples=40, colsample_bytree=0.7, subsample=0.8,
                               subsample_freq=1, reg_lambda=1.0, verbose=-1, n_jobs=2, random_state=seed)
        mm.fit(Z.iloc[k_idx[a]], t[k_idx[a]])
        pred[k_idx[b]] = mm.predict(Z.iloc[k_idx[b]])
        if len(u_idx): pred[u_idx] += mm.predict(Z.iloc[u_idx]) / 5
    return pred

# ---------- A. stronger EXT rebuild -> cat_strong member gate ----------
try:
    scores = pd.DataFrame(index=al.index)
    filled = {}
    for k, col in [("1", al.EXT_SOURCE_1), ("3", al.EXT_SOURCE_3)]:
        other = al.EXT_SOURCE_3 if k == "1" else al.EXT_SOURCE_1
        Zfull = pd.concat([base[0], base[1]], ignore_index=True).assign(ext2=al.EXT_SOURCE_2.values, other=other.values)
        known = col.notna().values
        p = predict_column_strong(Zfull, col.fillna(0).values, known)
        scores[f"ext{k}_pred"] = p
        scores[f"ext{k}_resid"] = np.where(known, col.values - p, np.nan)
        filled[k] = np.where(known, col.values, p)
        r = np.corrcoef(col.values[known], p[known])[0, 1]
        print(f"[A] EXT_{k} strong rebuild corr {r:.4f}", flush=True)
    trio = np.vstack([filled["1"], al.EXT_SOURCE_2.values, filled["3"]])
    scores["ext_mean_filled"] = np.nanmean(trio, axis=0)
    scores["ext_min_filled"] = np.nanmin(trio, axis=0)
    scores["ext_prod_filled"] = filled["1"] * al.EXT_SOURCE_2.fillna(0.5).values * filled["3"]
    XA = X_v10_tr.copy(); XB = X_v10_te.copy()
    for c in scores.columns:
        XA[c] = scores[c].values[:n_tr]; XB[c] = scores[c].values[n_tr:]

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

    CAT_STRONG = dict(learning_rate=0.03, depth=6, l2_leaf_reg=5, max_ctr_complexity=4,
                      thread_count=2, verbose=0, allow_writing_files=False)
    def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
    def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})
    oof = np.zeros(n_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(XA, y):
        Xfa, Xfb = cv.add_person(XA.iloc[a], y[a], pid2[0][a], [(XA.iloc[b], pid2[0][b])])
        mc = CatBoostClassifier(iterations=6000, eval_metric="AUC", od_type="Iter", od_wait=250,
                                random_seed=42, **CAT_STRONG)
        mc.fit(as_text(Xfa), y[a], cat_features=text_cols(Xfa), eval_set=(as_text(Xfb), y[b]))
        oof[b] = mc.predict_proba(as_text(Xfb))[:, 1]
    np.save("preds/wave43_catstrong_strongext_oof.npy", oof)
    h = honest(np.column_stack([M, L(oof)]))
    solo = roc_auc_score(y, oof)
    print(f"[A] cat_strong(strong-ext) solo {solo:.5f} | gate {h:.5f} ({h-0.77329:+.5f})", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. cat family seed 42 + p30 ticket ----------
try:
    cache = pd.read_pickle("bag22_cache.pkl")
    Xb, Xt = cache["Xtr"], cache["Xte"]; ptr, pte = cache["pid_tr"], cache["pid_te"]
    del cache; gc.collect()
    def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
    def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})
    CFGS = {"catA": dict(depth=6, learning_rate=0.03, l2_leaf_reg=3.0),
            "catB": dict(depth=5, learning_rate=0.05, l2_leaf_reg=5.0)}
    for cname, cfg in CFGS.items():
        out = f"preds/wave43_{cname}_refit_s42.npy"
        if os.path.exists(out):
            print(f"[B] {cname} s42 exists", flush=True); continue
        its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xb, y):
            Xfa, Xfb = cv.add_person(Xb.iloc[a], y[a], ptr[a], [(Xb.iloc[b], ptr[b])])
            mc = CatBoostClassifier(iterations=4000, eval_metric="AUC", early_stopping_rounds=250,
                                    random_seed=42, thread_count=2, verbose=False,
                                    allow_writing_files=False, **cfg)
            mc.fit(as_text(Xfa), y[a], cat_features=text_cols(Xfa), eval_set=(as_text(Xfb), y[b]))
            its.append(int(mc.get_best_iteration() or 4000) + 1)
        n_full = int(np.mean(its) * 1.1)
        Xf, Xt2 = cv.add_person(Xb, y, ptr, [(Xt, pte)])
        mc = CatBoostClassifier(iterations=n_full, random_seed=42, thread_count=2, verbose=False,
                                allow_writing_files=False, **cfg)
        mc.fit(as_text(Xf), y, cat_features=text_cols(Xf))
        np.save(out, mc.predict_proba(as_text(Xt2))[:, 1])
        print(f"[B] {cname} s42: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)

    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    phone5 = mean_L_npy([f"preds/wave33_phone_refit_s{s}.npy" for s in (42, 7, 2024)] +
                        [f"preds/wave41_phone_refit_s{s}.npy" for s in (13, 777)])
    xgb5 = mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in (42, 7, 2024)] +
                      [f"preds/wave41_xgb_refit_s{s}.npy" for s in (13, 777)])
    catstrong3 = mean_L_npy(["preds/wave33_catstrong_refit.npy",
                             "preds/wave37_catstrong_refit_s7.npy",
                             "preds/wave37_catstrong_refit_s2024.npy"])
    catA3 = mean_L_npy([f"preds/wave36_catA_refit.npy", "preds/wave43_catA_refit_s42.npy"]) if False else \
        0.6667 * L(np.load("preds/wave36_catA_refit.npy")) + 0.3333 * L(np.load("preds/wave43_catA_refit_s42.npy"))
    catB3 = 0.6667 * L(np.load("preds/wave36_catB_refit.npy")) + 0.3333 * L(np.load("preds/wave43_catB_refit_s42.npy"))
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
    catfam3 = 0.5 * catA3 + 0.5 * catB3
    test_logits = 0.85 * mix_w + 0.15 * (0.2 * f10_t + 0.8 * catfam3)
    r = rankdata(test_logits) / n_te
    path = "ship/p30_full5seed.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    p27 = pd.read_csv("ship/p27_tri30refit3.csv")["TARGET"].values
    print(f"[ticket] p30: sp_vs_p27 {spearmanr(chk.TARGET.values, p27)[0]:.6f} -> {path}", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE43 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
