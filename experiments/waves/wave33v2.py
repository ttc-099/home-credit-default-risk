# wave 33v2: phone_lgb refits + v10 frame rebuild + cat_strong refit + p22 tickets
# (the original wave33 died on a missing v10 frame; this rebuilds v10 = base + rebuilt EXT scores)
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold, KFold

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
from catboost import CatBoostClassifier

# ---------- A. phone_lgb full refits (bln from the lean cache) ----------
try:
    cache = pd.read_pickle("bag22_cache.pkl")
    X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
    pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
    del cache; gc.collect()
    import cv
    PHONE_LGB = dict(objective="binary", learning_rate=0.015, num_leaves=24, min_child_samples=200,
                     colsample_bytree=0.25, subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0,
                     min_split_gain=0.0, max_bin=63, cat_smooth=100.0, min_data_per_group=50,
                     verbose=-1, n_jobs=2)
    for s in (42, 7, 2024):
        out = f"preds/wave33_phone_refit_s{s}.npy"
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

# ---------- B. rebuild v10 = base + rebuilt EXT scores, then cat_strong refit ----------
try:
    out = "preds/wave33_catstrong_refit.npy"
    if not os.path.exists(out):
        cache = pd.read_pickle("feat_cache.pkl")
        FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
        FR.pop("base_frames", None)
        base = FR["base"]
        X_v10_tr, X_v10_te = base[0].copy(), base[1].copy()
        del cache; gc.collect()

        def predict_column(Z, t, known, seed=42):
            pred = np.zeros(len(Z)); k_idx = np.where(known)[0]; u_idx = np.where(~known)[0]
            for a, b in KFold(5, shuffle=True, random_state=seed).split(k_idx):
                mm = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.05, num_leaves=63,
                                       min_child_samples=50, colsample_bytree=0.6, subsample=0.8,
                                       subsample_freq=1, verbose=-1, n_jobs=2, random_state=seed)
                mm.fit(Z.iloc[k_idx[a]], t[k_idx[a]])
                pred[k_idx[b]] = mm.predict(Z.iloc[k_idx[b]])
                if len(u_idx): pred[u_idx] += mm.predict(Z.iloc[u_idx]) / 5
            return pred

        scores = pd.DataFrame(index=al.index)
        filled = {}
        for k, col in [("1", al.EXT_SOURCE_1), ("3", al.EXT_SOURCE_3)]:
            other = al.EXT_SOURCE_3 if k == "1" else al.EXT_SOURCE_1
            Z = base[0].iloc[:0].append(base[1].iloc[:0]) if False else None
            Zfull = pd.concat([base[0], base[1]], ignore_index=True)
            Zfull = Zfull.assign(ext2=al.EXT_SOURCE_2.values, other=other.values)
            known = col.notna().values
            p = predict_column(Zfull, col.fillna(0).values, known)
            scores[f"ext{k}_pred"] = p
            scores[f"ext{k}_resid"] = np.where(known, col.values - p, np.nan)
            filled[k] = np.where(known, col.values, p)
            print(f"[B] EXT_{k} rebuilt | {time.time()-t0:.0f}s", flush=True)
        trio = np.vstack([filled["1"], al.EXT_SOURCE_2.values, filled["3"]])
        scores["ext_mean_filled"] = np.nanmean(trio, axis=0)
        scores["ext_min_filled"] = np.nanmin(trio, axis=0)
        scores["ext_prod_filled"] = filled["1"] * al.EXT_SOURCE_2.fillna(0.5).values * filled["3"]
        for c in scores.columns:
            X_v10_tr[c] = scores[c].values[:n_tr]
            X_v10_te[c] = scores[c].values[n_tr:]
        print(f"[B] v10 rebuilt: train {X_v10_tr.shape} test {X_v10_te.shape} | {time.time()-t0:.0f}s", flush=True)

        CAT_STRONG = dict(learning_rate=0.03, depth=6, l2_leaf_reg=5, max_ctr_complexity=4,
                          thread_count=2, verbose=0, allow_writing_files=False)
        def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
        def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})
        its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_v10_tr, y):
            Xa, Xb = cv.add_person(X_v10_tr.iloc[a], y[a], pid2[0][a], [(X_v10_tr.iloc[b], pid2[0][b])])
            cats = text_cols(Xa)
            mc = CatBoostClassifier(iterations=6000, eval_metric="AUC", od_type="Iter", od_wait=250,
                                    random_seed=42, **CAT_STRONG)
            mc.fit(as_text(Xa), y[a], cat_features=cats, eval_set=(as_text(Xb), y[b]))
            its.append(int(mc.get_best_iteration() or 6000) + 1)
        n_full = int(np.mean(its) * 1.1)
        Xf, Xt = cv.add_person(X_v10_tr, y, pid2[0], [(X_v10_te, pid2[1])])
        cats = text_cols(Xf)
        mc = CatBoostClassifier(iterations=n_full, random_seed=42, **CAT_STRONG)
        mc.fit(as_text(Xf), y, cat_features=cats)
        np.save(out, mc.predict_proba(as_text(Xt))[:, 1])
        print(f"[B] cat_strong: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. p22 tickets ----------
try:
    S = [42, 7, 2024]
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz_test(m): return np.mean([L(np.load(f"preds/{x}.npz")["test"]) for x in m], 0)
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": L(np.load("preds/wave33_catstrong_refit.npy")),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  mean_L_npy([f"preds/wave33_phone_refit_s{s}.npy" for s in S]),
    }
    wsum = sum(W[k] for k in T7)
    test_refit = sum(W[k] * T7[k] for k in T7) / wsum
    fold10_test = np.load("preds/wave20_fold10_refit_test.npy")

    def write_ticket(name, test_logits):
        r = rankdata(test_logits) / n_te
        path = f"ship/{name}.csv"
        with open(path, "w", newline="") as f:
            f.write("SK_ID_CURR,TARGET\n")
            for sid, p in zip(sub_ids, r):
                f.write("%d,%.6f\n" % (sid, p))
        chk = pd.read_csv(path)
        assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
        v13s = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values
        p13s = pd.read_csv("ship/p13_anchor85f10.csv")["TARGET"].values
        print(f"[ticket] {name}: sp_v13 {spearmanr(chk.TARGET.values, v13s)[0]:.6f} "
              f"sp_p13 {spearmanr(chk.TARGET.values, p13s)[0]:.6f} -> {path}", flush=True)

    write_ticket("p22_v13refit", test_refit)
    write_ticket("p22_p13refit", 0.85 * test_refit + 0.15 * fold10_test)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE33V2 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
