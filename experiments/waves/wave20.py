# wave 20: leaderboard draw-probe tickets + last ledger entry
# A) verify v13 rebuild + p4 integrity, build fitted/equal multi-family tickets (numpy only)
# B) fold10 refit (full data, 1.15x early-stop iters) -> fold10 tickets
# C) kNN score smoothing of v13 OOF (CV ledger only, NO ship - twin-denoise LB lesson)
# guards: baseline re-assert, per-section try/except, shape asserts, fresh log
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
SHIP_BAR = BASELINE - 0.00005   # ticket must be CV-parity within 5e-5
S = [42, 7, 2024]
t0 = time.time()
y = np.load("y_gate.npy")
n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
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

def gate_fixed(M, w_full=None):
    """honest 2-fold: weights fitted on the training half only (or fixed if given)."""
    out = np.zeros(n_tr)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        w = w_full if w_full is not None else fit_weights(M[a], y[a])
        out[b] = M[b] @ w
    return roc_auc_score(y, out), w

# ---------- guard ----------
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
b0, _ = gate_fixed(M13)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003

v13_ship = pd.read_csv("baseline/submission_v13.csv")
assert (v13_ship["SK_ID_CURR"].values == sub_ids).all()

QUEUE = []  # (name, honest, spearman_vs_v13, path)

def write_ticket(name, test_logits, honest, note):
    r = rankdata(test_logits) / n_te
    assert r.shape == (n_te,) and np.isfinite(r).all()
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, v13_ship.TARGET.values).statistic
    ok = honest >= SHIP_BAR
    QUEUE.append(dict(name=name, honest=round(honest, 5), sp_v13=round(sp, 6), ship=ok, note=note))
    print(f"[ticket] {name}: honest {honest:.5f} | spearman vs v13 {sp:.6f} | {'SHIP-READY' if ok else 'below bar, parked'} | {note}", flush=True)

# ---------- A. multi-family tickets from existing refit vectors ----------
try:
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz_test(files): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)
    def mean_L_npz_oof(files): return np.mean([L(np.load(f"preds/{m}.npz")["oof"]) for m in files], 0)

    # 7 v13 members with refit test vectors
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
    }
    for k, v in T7.items():
        assert v.shape == (n_te,) and np.isfinite(v).all(), k
    O7 = {k: np.array(oof_cache[k]) for k in T7}

    # v14 groups (npz have both oof and test, seed-averaged)
    V14 = {
        "tunedxgb_v14": [f"tunedxgb_v14_s{s}" for s in (13, 777, 99)],
        "phonelgb_v14": [f"phonelgb_v14_s{s}" for s in (13, 777, 99)],
        "tunedlgb_v14": [f"tunedlgb_v14_s{s}" for s in (13, 777, 99)],
        "cat_v14":      [f"cat_v14_tuned_s{s}" for s in S],
    }
    O14 = {k: mean_L_npz_oof(v) for k, v in V14.items()}
    T14 = {k: mean_L_npz_test(v) for k, v in V14.items()}

    cols11 = list(T7) + list(T14)
    M11 = np.column_stack([O7[k] for k in cols11[:7]] + [O14[k] for k in cols11[7:]])
    Tm11 = np.column_stack([T7[k] for k in cols11[:7]] + [T14[k] for k in cols11[7:]])
    assert M11.shape == (n_tr, 11) and Tm11.shape == (n_te, 11)

    # p8: fitted weights over the 11, honest 2-fold
    h8, w8 = gate_fixed(M11)
    if h8 >= SHIP_BAR:
        wf = fit_weights(M11, y)
        write_ticket("p8_fit11", Tm11 @ wf, h8, f"fitted 11-family weights {dict(zip(cols11, wf.round(3)))}")

    # p9: equal weights over the 11
    eq = np.ones(11) / 11
    h9, _ = gate_fixed(M11, eq)
    if h9 >= SHIP_BAR:
        write_ticket("p9_eq11", Tm11 @ eq, h9, "equal 11-family")

    # v13 OOF/test anchors for mixes
    wsum = sum(v for v in W.values())
    oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
    test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)

    # p11: 0.8 v13 + 0.2 eq11 (anchored structural nudge)
    mix_oof = 0.8 * oof_v13 + 0.2 * (M11 @ eq)
    h11 = roc_auc_score(y, mix_oof)
    if h11 >= SHIP_BAR:
        write_ticket("p11_anchor80", 0.8 * test_v13 + 0.2 * (Tm11 @ eq), h11, "0.8 v13 + 0.2 eq11")

    # p12: 0.9 v13 + 0.1 fold-family equal (v14 groups only)
    eq14 = np.ones(4) / 4
    mix2 = 0.9 * oof_v13 + 0.1 * (np.column_stack(list(O14.values())) @ eq14)
    h12 = roc_auc_score(y, mix2)
    if h12 >= SHIP_BAR:
        t14e = np.column_stack(list(T14.values())) @ eq14
        write_ticket("p12_anchor90", 0.9 * test_v13 + 0.1 * t14e, h12, "0.9 v13 + 0.1 v14-lean")

    # p4 integrity re-check
    p4 = pd.read_csv("ship/p4_equal.csv")
    sp4 = spearmanr(p4.TARGET.values, v13_ship.TARGET.values).statistic
    print(f"[p4] equal-weight v13 blend spearman vs v13 {sp4:.6f} (same-family variant)", flush=True)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. fold10 refit + fold10 tickets ----------
try:
    fold10_oof = np.load("preds/wave15_fold10_member_oof.npy")
    assert fold10_oof.shape == (n_tr,)
    import gc
    cache = pd.read_pickle("feat_cache.pkl")
    FR = cache["frames"]; pid2 = cache["pid2"]
    FR.pop("base", None)
    for _k in FR:
        for _df in FR[_k]:
            for _c in _df.columns:
                if str(_df[_c].dtype) == "float64":
                    _df[_c] = _df[_c].astype(np.float32)
    X_bln_tr = FR["bln"][0]; X_bln_te = FR["bln"][1]
    del cache; gc.collect()
    import lightgbm as lgb
    import cv
    from exp_final import LGB_FINAL
    QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
                 subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
                 max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)
    # early-stop iter count from one 80/20 split, seed 2025 lineage
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=2025).split(X_bln_tr, y))[0]
    Xa, Xb = cv.add_person(X_bln_tr.iloc[a], y[a], pid2[0][a], [(X_bln_tr.iloc[b], pid2[0][b])])
    m = lgb.LGBMClassifier(n_estimators=6000, random_state=2025, **QUICK)
    m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
          callbacks=[lgb.early_stopping(250, verbose=False)])
    best_it = int(m.best_iteration_ or 6000)
    print(f"[fold10] holdout best_iter {best_it} -> full refit at {int(best_it*1.15)}", flush=True)
    Xf, Xt = cv.add_person(X_bln_tr, y, pid2[0], [(X_bln_te, pid2[1])])
    mf = lgb.LGBMClassifier(n_estimators=int(best_it * 1.15), random_state=2025, **QUICK)
    mf.fit(Xf, y)
    fold10_test = L(mf.predict_proba(Xt)[:, 1])
    np.save("preds/wave20_fold10_refit_test.npy", fold10_test)
    del FR, X_bln_tr, X_bln_te, Xf, Xt; gc.collect()

    # rebuild the 11-member matrices (cheap, after gc)
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz_test(files): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)
    def mean_L_npz_oof(files): return np.mean([L(np.load(f"preds/{m}.npz")["oof"]) for m in files], 0)
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
    }
    V14 = {
        "tunedxgb_v14": [f"tunedxgb_v14_s{s}" for s in (13, 777, 99)],
        "phonelgb_v14": [f"phonelgb_v14_s{s}" for s in (13, 777, 99)],
        "tunedlgb_v14": [f"tunedlgb_v14_s{s}" for s in (13, 777, 99)],
        "cat_v14":      [f"cat_v14_tuned_s{s}" for s in S],
    }
    O11 = np.column_stack([np.array(oof_cache[k]) for k in T7] + [mean_L_npz_oof(v) for v in V14.values()])
    Tm11 = np.column_stack(list(T7.values()) + [mean_L_npz_test(v) for v in V14.values()])
    wsum = sum(v for v in W.values())
    oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
    test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)

    # p10: fitted weights over 11 + fold10
    M12 = np.column_stack([O11, L(fold10_oof)])
    Tm12 = np.column_stack([Tm11, fold10_test])
    h10, _ = gate_fixed(M12)
    if h10 >= SHIP_BAR:
        wf = fit_weights(M12, y)
        write_ticket("p10_fit12", Tm12 @ wf, h10, "fitted 12-family incl fold10")

    # p13: 0.85 v13 + 0.15 fold10 (anchor + best-solo new blood)
    mix3 = 0.85 * oof_v13 + 0.15 * L(fold10_oof)
    h13 = roc_auc_score(y, mix3)
    if h13 >= SHIP_BAR:
        write_ticket("p13_anchor85f10", 0.85 * test_v13 + 0.15 * fold10_test, h13, "0.85 v13 + 0.15 fold10")
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- C. kNN score smoothing (ledger only, no ship) ----------
try:
    tr = pd.read_csv("input/train.csv", usecols=[
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY"])
    tr["DAYS_EMPLOYED"] = tr["DAYS_EMPLOYED"].replace(365243, np.nan)
    for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"):
        tr[c] = np.log1p(tr[c].clip(lower=0))
    Xs = ((tr - tr.mean()) / tr.std()).fillna(0).values.astype(np.float32)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=51, n_jobs=2).fit(Xs)
    wsum = sum(v for v in W.values())
    oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
    base_auc = roc_auc_score(y, oof_v13)
    sm = oof_v13.copy()
    chunk = 20000
    for i in range(0, n_tr, chunk):
        _, idx = nn.kneighbors(Xs[i:i + chunk])
        sm[i:i + chunk] = 0.5 * oof_v13[i:i + chunk] + 0.5 * oof_v13[idx[:, 1:]].mean(1)
    sm_auc = roc_auc_score(y, sm)
    print(f"[knnsmooth] v13 OOF AUC {base_auc:.5f} -> smoothed {sm_auc:.5f} ({sm_auc-base_auc:+.5f}) | ledger only, no ship (twin-denoise LB lesson)", flush=True)
except Exception:
    print("[C] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- D. final queue ----------
q = pd.DataFrame(QUEUE)
q.to_csv("wave20_tickets.csv", index=False)
print("\n=== WAVE20 SHIP QUEUE ===", flush=True)
if len(q):
    q["rank"] = q.honest  # provisional; final ranking in report
    print(q.sort_values("honest", ascending=False).to_string(index=False), flush=True)
else:
    print("(no ticket passed the CV bar)", flush=True)
print(f"WAVE20 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
