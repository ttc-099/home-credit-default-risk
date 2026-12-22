"""v13 assembly:
1) phone-key LightGBM member: 5-fold CV (3 seeds) with the phone-verified person key -> OOF + fold-avg test
2) tuned XGBoost (trial 9, LN blocks) full-data refits (3 seeds)
3) honest blend over all members (half/half weight fit), simple weights; write CSV only if CV beats v11's 0.77311.
Resumable: every stage checks preds/ for saved files first."""
import warnings; warnings.filterwarnings("ignore")
import sys, os, time; _a = sys.argv; sys.argv = ["x"]
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.special import logit
from scipy.stats import rankdata
import cv, blend_search as bs
import exp_v11_blocks
from exp_v9 import v9_frame, y, pid
from exp_final import LGB_FINAL
sys.argv = _a

t0 = time.time()
L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))

# ---------- 1) phone-key lgb member (tuned t20 settings) ----------
P = dict(learning_rate=0.015, num_leaves=24, min_child_samples=200, colsample_bytree=0.25,
         subsample=0.8, subsample_freq=1, reg_lambda=1.0, reg_alpha=1.0, min_split_gain=0.0,
         max_bin=63, cat_smooth=100.0, min_data_per_group=50,
         objective="binary", n_jobs=12, verbose=-1)

import feats
tr, te = feats.load()
al = pd.concat([tr.drop(columns="TARGET"), te], ignore_index=True)
key = (al["CODE_GENDER"].astype(str) + "_"
       + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
       + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str) + "_"
       + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str))
codes = pd.factorize(key)[0]
pid2 = (codes[:len(tr)], codes[len(tr):])

X, Xt = v9_frame(["B", "L", "N"])
for s in (42, 7, 2024):
    out = f"preds/lgb_v13_phone_s{s}.npz"
    if os.path.exists(out):
        print(f"[phone s{s}] exists", flush=True); continue
    oof = np.zeros(len(y)); pte = np.zeros(len(Xt))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xa, Xb, Xtt = cv.add_person(X.iloc[a], y[a], pid2[0][a], [(X.iloc[b], pid2[0][b]), (Xt, pid2[1])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=s, **P)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]; pte += m.predict_proba(Xtt)[:, 1] / 5
    auc = roc_auc_score(y, oof)
    np.savez(out, oof=oof, test=pte, auc=auc)
    print(f"[phone s{s}] OOF {auc:.5f} ({time.time()-t0:.0f}s)", flush=True)

# ---------- 2) tuned xgb (trial 9, LN) refits ----------
XP = dict(learning_rate=0.02, max_depth=4, min_child_weight=5.0, subsample=1.0,
          colsample_bytree=0.2, reg_lambda=20.0, reg_alpha=2.0, gamma=0.0, max_bin=256)
XL, XT = v9_frame(["L", "N"])
Xall, Xtest = cv.add_person(XL, y, pid[0], [(XT, pid[1])])
for s in (42, 7, 2024):
    out = f"preds/v13_refit_xgb_s{s}.npy"
    if os.path.exists(out):
        print(f"[xgb s{s}] exists", flush=True); continue
    its = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(XL, y):
        Xa, Xb, _ = cv.add_person(XL.iloc[a], y[a], pid[0][a], [(XL.iloc[b], pid[0][b]), (XT, pid[1])])
        m = xgb.XGBClassifier(n_estimators=6000, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                              eval_metric="auc", early_stopping_rounds=250, n_jobs=12, random_state=s, **XP)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
        its.append(m.best_iteration + 1)
    n_full = int(np.mean(its) * 1.1)
    m = xgb.XGBClassifier(n_estimators=n_full, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                          n_jobs=12, random_state=s, **XP).fit(Xall, y)
    np.save(out, m.predict_proba(Xtest)[:, 1])
    print(f"[xgb s{s}] iters {its} -> refit {n_full} ({time.time()-t0:.0f}s)", flush=True)

# ---------- 3) honest blend + write ----------
S = [42, 7, 2024]
MEM = {   # name: (oof names, test names or None -> fold-avg npz['test'])
    "v10_lgb": ([f"v10_lgb_s{s}" for s in S], [f"v10_refit_lgb_s{s}.npy" for s in S]),
    "v10_cat": ([f"v10_cat_s{s}" for s in S], [f"v10_refit_cat_s{s}.npy" for s in S]),
    "v10_xgb": ([f"v10_xgb_s{s}" for s in S], [f"v10_refit_xgb_s{s}.npy" for s in S]),
    "v8_cat": ([f"v8_cat_s{s}" for s in S], [f"v8_refit_cat_s{s}.npy" for s in S]),
    "v8_xgb": ([f"v8_xgb_s{s}" for s in S], [f"v8_refit_xgb_s{s}.npy" for s in S]),
    "BLN_lgb": ([f"lgb_v11_BLN_s{s}" for s in S], [f"v12_refit_BLN_s{s}.npy" for s in S]),
    "cat_strong": ([m for m in [f"cat_strong_c4_lr0.03_s{s}" for s in S] if os.path.exists(f"preds/{m}.npz")], None),
    "knn_lgb": ([f"lgb_v11_knn_s{s}" for s in S], [f"knn_refit_s{s}.npy" for s in S]),
    "noscore": ([f"lgb_noscore_s{s}" for s in S], [f"v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender": ([f"lgb_nolender_s{s}" for s in S], [f"v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb": ([f"tuned_xgb_t9_s{s}" for s in S], [f"v13_refit_xgb_s{s}.npy" for s in S]),
    "tuned_lgb": ([f"tuned_lgb_t20_s{s}" for s in S], None),
    "phone_lgb": ([f"lgb_v13_phone_s{s}" for s in S], None),
}
O, T = {}, {}
for name, (oofs, tests) in MEM.items():
    oofs = [m for m in oofs if os.path.exists(f"preds/{m}.npz")]
    O[name] = np.mean([L(np.load(f"preds/{m}.npz")["oof"]) for m in oofs], 0)
    if tests:
        T[name] = np.mean([L(np.load(f"preds/{t}")) for t in tests], 0)
    else:
        T[name] = np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in oofs], 0)
    print(f"{name:11s} {len(oofs)} seeds | OOF {roc_auc_score(y, O[name]):.5f}", flush=True)

names = list(MEM)
bs.ALL.update({k: v[0] for k, v in MEM.items()})
auc_honest, w_h, _ = bs.honest(names)
M = np.column_stack([O[k] for k in names])
w = bs.fit_weights(M, y)
fitted = roc_auc_score(y, M @ w)
print(f"honest {auc_honest:.5f} | fitted {fitted:.5f} | v11 0.77311 | equal {roc_auc_score(y, M.mean(1)):.5f}", flush=True)
print("weights:", {k: round(float(v), 3) for k, v in zip(names, w) if v > 0}, flush=True)

if max(auc_honest, fitted) > 0.77311:
    final = sum(wi * T[k] for wi, k in zip(w, names))
    final = rankdata(final) / len(final)
    _, _, _, ids = feats.get_data("v3")
    out = feats.COMP / "99 Submission" / "v13" / "submission_v13.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(ids, final):
            f.write("%d,%.6f\n" % (sid, p))
    import csv
    r = list(csv.reader(open(out)))
    assert r[0] == ["SK_ID_CURR", "TARGET"] and len(r) == 61501
    assert [x[0] for x in r[1:]] == [str(i) for i in ids] and all(0 <= float(x[1]) <= 1 for x in r[1:])
    v11 = pd.read_csv(feats.COMP / "99 Submission" / "v11" / "submission_v11.csv")
    from scipy.stats import spearmanr
    print("WROTE", out, "| checks passed | rank corr with v11 %.4f"
          % spearmanr(v11.TARGET, final)[0], flush=True)
else:
    print("NO WRITE: does not beat v11 CV; keep v11 as the submission", flush=True)
