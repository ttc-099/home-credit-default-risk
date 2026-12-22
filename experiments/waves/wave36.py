# wave 36: cat-family full refits + the tri30-refit and dual-view tickets
# mechanism: the refit swap lifted the p13-family centre by +0.00025 (realized). the tri30
# structure carries +0.00012 of honest CV over p13. combining both = the highest-centre ticket
# we can build honestly. also: averaging each member's refit vector with its fold-averaged
# vector is a two-view ensemble (the fold models see different 80% subsets).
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
from catboost import CatBoostClassifier
import cv

cache = pd.read_pickle("bag22_cache.pkl")
X_bln_tr, X_bln_te = cache["Xtr"], cache["Xte"]
pid2_tr, pid2_te = cache["pid_tr"], cache["pid_te"]
del cache; gc.collect()

# ---------- A. cat family (catA/catB configs) full refits ----------
try:
    def text_cols(D): return [c for c in D.columns if str(D[c].dtype) == "category"]
    def as_text(D): return D.assign(**{c: D[c].astype(str) for c in text_cols(D)})
    CFGS = {"catA": dict(depth=6, learning_rate=0.03, l2_leaf_reg=3.0),
            "catB": dict(depth=5, learning_rate=0.05, l2_leaf_reg=5.0)}
    for cname, cfg in CFGS.items():
        out = f"preds/wave36_{cname}_refit.npy"
        if os.path.exists(out):
            print(f"[A] {cname} exists", flush=True); continue
        # iterate over both seeds like the family definition, refit each on full data
        vecs, its_all = [], []
        for sd in (13, 777):
            its = []
            for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln_tr, y):
                Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2_tr[a], [(X_bln_tr.iloc[b], pid2_tr[b])])
                mc = CatBoostClassifier(iterations=4000, eval_metric="AUC", early_stopping_rounds=250,
                                        random_seed=sd, thread_count=2, verbose=False,
                                        allow_writing_files=False, **cfg)
                mc.fit(as_text(Xa), y[a], cat_features=text_cols(Xa), eval_set=(as_text(Xb), y[b]))
                its.append(int(mc.get_best_iteration() or 4000) + 1)
            n_full = int(np.mean(its) * 1.1)
            Xf, Xt = cv.add_person(X_bln_tr, y, pid2_tr, [(X_bln_te, pid2_te)])
            mc = CatBoostClassifier(iterations=n_full, random_seed=sd, thread_count=2, verbose=False,
                                    allow_writing_files=False, **cfg)
            mc.fit(as_text(Xf), y, cat_features=text_cols(Xf))
            vecs.append(L(mc.predict_proba(as_text(Xt))[:, 1]))
            its_all.append((sd, its, n_full))
            print(f"[A] {cname} s{sd}: iters {its} -> refit {n_full} | {time.time()-t0:.0f}s", flush=True)
        np.save(out, np.mean(vecs, 0))
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. tickets ----------
try:
    S = [42, 7, 2024]
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz_test(m): return np.mean([L(np.load(f"preds/{x}.npz")["test"]) for x in m], 0)

    T7_refit = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": L(np.load("preds/wave33_catstrong_refit.npy")),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  mean_L_npy([f"preds/wave33_phone_refit_s{s}.npy" for s in S]),
    }
    T7_fold = dict(T7_refit)
    T7_fold["cat_strong"] = mean_L_npz_test(["cat_strong_c4_lr0.03_s42"])
    T7_fold["phone_lgb"] = mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S])

    wsum = sum(W[k] for k in T7_refit)
    refit_mix = sum(W[k] * T7_refit[k] for k in T7_refit) / wsum
    fold_mix = sum(W[k] * T7_fold[k] for k in T7_fold) / wsum
    dual_mix = 0.5 * refit_mix + 0.5 * fold_mix

    f10_t = np.load("preds/wave20_fold10_refit_test.npy")
    catfam_refit = 0.5 * L(np.load("preds/wave36_catA_refit.npy")) + 0.5 * L(np.load("preds/wave36_catB_refit.npy"))

    def write_ticket(name, test_logits):
        r = rankdata(test_logits) / n_te
        path = f"ship/{name}.csv"
        with open(path, "w", newline="") as f:
            f.write("SK_ID_CURR,TARGET\n")
            for sid, p in zip(sub_ids, r):
                f.write("%d,%.6f\n" % (sid, p))
        chk = pd.read_csv(path)
        assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
        best = pd.read_csv("ship/p22_p13refit.csv")["TARGET"].values
        print(f"[ticket] {name}: sp_vs_p13refit {spearmanr(chk.TARGET.values, best)[0]:.6f} -> {path}", flush=True)

    # p24: tri30 structure (0.85 v13 + 0.15*(0.2 f10 + 0.8 catfam)) with ALL refit vectors
    write_ticket("p24_tri30refit", 0.85 * refit_mix + 0.15 * (0.2 * f10_t + 0.8 * catfam_refit))
    # p25: dual view (refit + fold-avg averaged per member) with the p13 anchor
    write_ticket("p25_dualp13refit", 0.85 * dual_mix + 0.15 * f10_t)
    # p26: dual view, tri30 structure
    write_ticket("p26_dualtri30refit", 0.85 * dual_mix + 0.15 * (0.2 * f10_t + 0.8 * catfam_refit))
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE36 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
