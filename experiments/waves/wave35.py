# wave 35: p23 ticket (tri30 + khiops leg) + fixed smote member, gated
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

os.environ.setdefault("OMP_NUM_THREADS", "2")
import lightgbm as lgb

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
t0 = time.time()
y = np.load("y_gate.npy"); n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
W = json.load(open("v13_weights.json"))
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
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003

# ---------- A. p23 ticket: tri30 structure + 5% khiops leg ----------
try:
    khi_t = L(np.load("preds/wave34_khiops_test.npy"))
    # reproduce the sweep-winning mix on the test side:
    # 0.85 v13 + 0.15*(0.2 f10 + 0.8 cat) then (1-0.05)*that + 0.05*khiops
    def mean_L_npz_test(m): return np.mean([L(np.load(f"preds/{x}.npz")["test"]) for x in m], 0)
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    S = [42, 7, 2024]
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
    }
    test_v13 = sum(W[k] * T7[k] for k in T7) / sum(W[k] for k in T7)
    f10_t = np.load("preds/wave20_fold10_refit_test.npy")
    # cat test vectors were never persisted; compose the cat leg from the shipped p16 csv ranks
    # p16 = rank(0.85 v13 + 0.15 catfam) -> catfam_test = (rank16*n - 0.85*test_v13)/0.15 is not
    # recoverable in logit space, so build p23 as a RANK mix of shipped csvs + the khiops vector.
    r_tri = pd.read_csv("ship/p18_tri30.csv")["TARGET"].values * n_te     # tri30 ranks (honest 0.77346)
    khi_r = rankdata(khi_t)
    mix = 0.95 * r_tri + 0.05 * khi_r
    r = rankdata(mix) / n_te
    path = "ship/p23_tri30khi05.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    tri = pd.read_csv("ship/p18_tri30.csv")["TARGET"].values
    print(f"[ticket] p23_tri30khi05: sp_tri30 {spearmanr(chk.TARGET.values, tri)[0]:.6f} -> {path}", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. smote member, fixed: nearest neighbours in median-imputed space, ratio 0.25 ----------
try:
    cache = pd.read_pickle("bag22_cache.pkl")
    X_bln = cache["Xtr"]; pid2_tr = cache["pid_tr"]
    del cache
    import cv
    P = dict(objective="binary", learning_rate=0.02, num_leaves=24, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=5, reg_alpha=1,
             cat_smooth=50, min_data_per_group=100, verbose=-1, n_jobs=2)
    oof = np.zeros(n_tr)
    for fold_i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y)):
        Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2_tr[a], [(X_bln.iloc[b], pid2_tr[b])])
        num = Xa.select_dtypes(include=[np.number])
        med = num.median()
        num_i = num.fillna(med).values.astype(np.float32)
        min_ix = np.where(y[a] == 1)[0]
        rng = np.random.default_rng(42 + fold_i)
        nn = NearestNeighbors(n_neighbors=6).fit(num_i[min_ix])
        _, idx = nn.kneighbors(num_i[min_ix])
        n_syn = int(0.25 * len(min_ix))
        rows = np.empty((n_syn, num_i.shape[1]), dtype=np.float32)
        for i in range(n_syn):
            m1 = rng.integers(len(min_ix)); m2 = idx[m1, 1 + rng.integers(5)]
            lam = rng.random()
            rows[i] = num_i[min_ix][m1] * lam + num_i[min_ix][m2] * (1 - lam)
        syn = pd.DataFrame(rows, columns=num.columns)
        cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
        syn_full = pd.DataFrame(index=range(n_syn), columns=Xa.columns)
        for c in Xa.columns:
            if c in cats:
                syn_full[c] = Xa[c].iloc[min_ix].mode()[0]
            elif c in syn.columns:
                syn_full[c] = syn[c].values
            else:
                syn_full[c] = Xa[c].iloc[min_ix].iloc[:n_syn].values
        Xaug = pd.concat([Xa, syn_full[Xa.columns]], ignore_index=True)
        yaug = np.concatenate([y[a], np.ones(n_syn, dtype=int)])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **P)
        m.fit(Xaug, yaug, eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
        print(f"[smote] fold {fold_i} | {time.time()-t0:.0f}s", flush=True)
    np.save("preds/wave35_smote_lgb_oof.npy", oof)
    print("[smote_lgb] solo %.5f" % roc_auc_score(y, oof), flush=True)
    h = honest(np.column_stack([M13, L(oof)]))
    print(f"[smote_lgb] gate honest {h:.5f} ({h-BASELINE:+.5f}) -> {'KEEP' if h > BASELINE + 0.0002 else 'drop'}", flush=True)
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE35 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
