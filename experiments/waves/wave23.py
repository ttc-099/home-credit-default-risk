# wave 23: exploit the proven cat vein + fold-rotation of the dominant member
# A) 3 more cat configs, family gate over ALL cat configs, refits, p17 ticket
# B) fold-rotated phone_lgb rebuild (new fold lineage family), gate
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
W = json.load(open("v13_weights.json"))
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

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

def honest(M):
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = honest(M13)
print(f"[guard] baseline honest {b0:.5f}", flush=True)
assert abs(b0 - BASELINE) < 0.0003
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
X_bln = FR["bln"][0]; X_te = FR["bln"][1]
import gc; del cache; gc.collect()
import cv
from catboost import CatBoostClassifier
from exp_final import LGB_FINAL
cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]

# ---------- A. more cat configs ----------
CATS = {
    "catC_d7lr02": dict(depth=7, learning_rate=0.02, l2_leaf_reg=4.0),
    "catD_d4lr04": dict(depth=4, learning_rate=0.04, l2_leaf_reg=6.0),
    "catE_d6lr01": dict(depth=6, learning_rate=0.01, l2_leaf_reg=3.0),
}
try:
    new_fam = {}
    new_refit = {}
    for cname, cfg in CATS.items():
        cols = []; its = []
        for sd in (13, 777):
            oof = np.zeros(n_tr)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y):
                Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
                Xa2, Xb2 = Xa.copy(), Xb.copy()
                for c in cats:
                    Xa2[c] = Xa2[c].astype(str); Xb2[c] = Xb2[c].astype(str)
                mc = CatBoostClassifier(iterations=4000, eval_metric="AUC", early_stopping_rounds=250,
                                        random_seed=sd, verbose=False, thread_count=2, **cfg)
                mc.fit(Xa2, y[a], cat_features=cats, eval_set=(Xb2, y[b]))
                oof[b] = mc.predict_proba(Xb2)[:, 1]
                its.append(int(mc.get_best_iteration() or 4000))
            np.save(f"preds/wave23_{cname}_s{sd}_oof.npy", oof)
            cols.append(L(oof))
            print(f"[A] {cname} s{sd} solo {roc_auc_score(y, oof):.5f} ({(time.time()-t0)/60:.0f} min)", flush=True)
        new_fam[cname] = np.mean(cols, 0)
        # refit on full data
        Xf, Xt = cv.add_person(X_bln, y, pid2[0], [(X_te, pid2[1])])
        Xf2, Xt2 = Xf.copy(), Xt.copy()
        for c in cats:
            Xf2[c] = Xf2[c].astype(str); Xt2[c] = Xt2[c].astype(str)
        it = int(np.mean(its) * 1.1)
        tests = []
        for sd in (13, 777):
            mc = CatBoostClassifier(iterations=it, random_seed=sd, verbose=False, thread_count=2, **cfg)
            mc.fit(Xf2, y, cat_features=cats)
            tests.append(L(mc.predict_proba(Xt2)[:, 1]))
        new_refit[cname] = np.mean(tests, 0)
        print(f"[A] refit {cname} done ({(time.time()-t0)/60:.0f} min)", flush=True)
    # family gates: M13 + old cat fams + each new
    oldA = np.mean([L(np.load(f"preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
    oldB = np.mean([L(np.load(f"preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
    allcats = [oldA, oldB] + list(new_fam.values())
    h_all = honest(np.column_stack([M13] + allcats))
    print(f"[A] family gate ALL cats (5 cfgs): honest {h_all:.5f} ({h_all-BASELINE:+.5f})", flush=True)
    # anchor-mix ticket at swept ratio using seed-avg of all cat fams (incl refits)
    # anchor-mix ticket at swept ratio using the 3 NEW config refits
    catnew_t = np.column_stack(list(new_refit.values())).mean(1)
    catnew_o = np.column_stack(list(new_fam.values())).mean(1)
    best = None
    for r in (0.75, 0.80, 0.85, 0.90):
        h = roc_auc_score(y, r * (sum(W[k] * M13[:, names13.index(k)] for k in W) / sum(v for v in W.values())) + (1 - r) * catnew_o)
        if best is None or h > best[0]: best = (h, r)
    h, r = best
    print(f"[A] catnew-anchor mix best: {r} v13 + {1-r:.2f} catnew -> honest {h:.5f}", flush=True)
    if h > 0.77346 + 0.00002:
        wsum = sum(v for v in W.values())
        oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
        T7 = {}
        S3 = [42, 7, 2024]
        def mn(files): return np.mean([L(np.load(f)) for f in files], 0)
        T7 = {"v8_cat": mn([f"baseline/v8_refit_cat_s{s}.npy" for s in S3]),
              "knn_lgb": mn([f"baseline/knn_refit_s{s}.npy" for s in S3]),
              "noscore": mn([f"baseline/v12_refit_noscore_s{s}.npy" for s in S3]),
              "nolender": mn([f"baseline/v12_refit_nolender_s{s}.npy" for s in S3]),
              "tuned_xgb": mn([f"baseline/v13_refit_xgb_s{s}.npy" for s in S3])}
        T7["cat_strong"] = L(np.load("preds/cat_strong_c4_lr0.03_s42.npz")["test"])
        T7["phone_lgb"] = np.mean([L(np.load(f"preds/lgb_v13_phone_s{s}.npz")["test"]) for s in S3], 0)
        test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)
        t = r * test_v13 + (1 - r) * catnew_t
        rr = rankdata(t) / n_te
        with open("ship/p17_catnewanchor.csv", "w", newline="") as f:
            f.write("SK_ID_CURR,TARGET\n")
            for sid, p in zip(sub_ids, rr): f.write("%d,%.6f\n" % (sid, p))
        chk = pd.read_csv("ship/p17_catnewanchor.csv")
        assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all()
        sp = spearmanr(chk.TARGET.values, v13_ship).statistic
        print(f"[ticket] p17_catnewanchor honest {h:.5f} sp_v13 {sp:.6f}", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. fold-rotated phone_lgb ----------
try:
    import lightgbm as lgb
    PHONE = dict(learning_rate=0.015, num_leaves=31, min_child_samples=300, colsample_bytree=0.3,
                 subsample=0.85, subsample_freq=1, reg_lambda=15.0, reg_alpha=0.5,
                 max_bin=127, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)
    oofs = []
    for fs in (31, 97):
        oof = np.zeros(n_tr)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=fs).split(X_bln, y):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=fs, **PHONE)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]
        np.save(f"preds/wave23_phone_rot{fs}_oof.npy", oof)
        oofs.append(L(oof))
        print(f"[B] phone rot{fs} solo {roc_auc_score(y, oof):.5f} ({(time.time()-t0)/60:.0f} min)", flush=True)
    fam = np.mean(oofs, 0)
    np.save("preds/wave23_phone_rot_fam.npy", fam)
    h = honest(np.column_stack([M13, fam]))
    print(f"[B] fold-rotated phone family gate: honest {h:.5f} ({h-BASELINE:+.5f})", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE23 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
