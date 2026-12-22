# wave 33: full-data refits of the two fold-averaged members (phone_lgb, cat_strong)
# full-data refit lever for the 37.5% of blend weight still fold-averaged (phone_lgb 0.215,
# cat_strong 0.160) is predicted by models that each saw only 80% of the training rows.
# every other full-data member uses the refit rule; the v6->v8 refit step was worth +0.0006 LB.
# also builds tickets: the v13 mix with the two refit vectors swapped in, anchored like p13.
# NOTE: honest CV cannot see this change (same OOFs); the rating is pre-registered from precedent.
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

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
cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
X_bln_tr, X_bln_te = FR["bln"][0], FR["bln"][1]
X_v10_tr, X_v10_te = FR["v10"][0], FR["v10"][1]
del cache; gc.collect()
print("[cache] bln + v10 loaded | %.0f s" % (time.time() - t0), flush=True)

import cv
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

PHONE_LGB = dict(objective="binary", learning_rate=0.015, num_leaves=24, min_child_samples=200,
                 colsample_bytree=0.25, subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0,
                 min_split_gain=0.0, max_bin=63, cat_smooth=100.0, min_data_per_group=50,
                 verbose=-1, n_jobs=2)
CAT_STRONG = dict(learning_rate=0.03, depth=6, l2_leaf_reg=5, max_ctr_complexity=4, thread_count=2,
                  verbose=0, allow_writing_files=False)

def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})

# ---------- A. phone_lgb full refits (3 seeds) ----------
try:
    for s in (42, 7, 2024):
        out = f"preds/wave33_phone_refit_s{s}.npy"
        if os.path.exists(out):
            print(f"[A] s{s} exists", flush=True); continue
        its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X_bln_tr, y):
            Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2[0][a], [(X_bln_tr.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=s, **PHONE_LGB)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            its.append(int(m.best_iteration_))
        n_full = int(np.mean(its) * 1.1)
        Xf, Xt = cv.add_person(X_bln_tr, y, pid2[0], [(X_bln_te, pid2[1])])
        m = lgb.LGBMClassifier(n_estimators=n_full, random_state=s, **PHONE_LGB)
        m.fit(Xf, y)
        np.save(out, m.predict_proba(Xt)[:, 1])
        print(f"[A] phone s{s}: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. cat_strong full refit (seed 42) ----------
try:
    out = "preds/wave33_catstrong_refit.npy"
    if not os.path.exists(out):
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

# ---------- C. tickets: v13 mix with refit vectors, p13-anchored ----------
try:
    S = [42, 7, 2024]
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz_test(m): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in m], 0)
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

print(f"WAVE33 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
