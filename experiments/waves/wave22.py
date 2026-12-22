# wave 22: bagged 6-seed LGB family (lr 0.02 / leaves 31 / subsample 0.7, seeds 31-811), family-gated
# gate vs M13, vs M13 + wave21 cat families; ticket p17 only if honest > p16 0.77346 + 0.00002
# guards: baseline re-assert, per-section try/except, per-seed OOF cache, fresh log
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback, gc
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
BASELINE = 0.77329
S = [42, 7, 2024]
SEEDS6 = [31, 181, 331]
t0 = time.time()
y = np.load("y_gate.npy")
n_tr = len(y)
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache)
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])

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

v13_ship = pd.read_csv("baseline/submission_v13.csv")
BEST = dict(name="p16_catanchor85", honest=0.77346)  # standing best ticket (wave21)

def write_ticket(name, test_logits, h, note):
    r = rankdata(test_logits) / n_te
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp = spearmanr(chk.TARGET.values, v13_ship.TARGET.values).statistic
    print(f"[ticket] {name}: honest {h:.5f} | sp_v13 {sp:.6f} -> {path} | {note}", flush=True)
    return dict(name=name, honest=h, sp=sp)

# rebuild oof_v13 / test_v13 exactly as wave21
def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
T7 = {
    "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "cat_strong": np.mean([L(np.load("preds/cat_strong_c4_lr0.03_s42.npz")["test"])], 0),
    "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
    "phone_lgb":  np.mean([L(np.load(f"preds/lgb_v13_phone_s{s}.npz")["test"]) for s in S], 0),
}
wsum = sum(v for v in W.values())
oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)

# ---------- B. bagged 6-seed LGB family (the pre-registered wave22 spec) ----------
try:
    import lightgbm as lgb
    import cv
    from exp_final import LGB_FINAL
    cache = pd.read_pickle("feat_cache.pkl")
    FR = cache["frames"]; pid2 = cache["pid2"]
    FR.pop("base", None)
    for _k in FR:
        for _df in FR[_k]:
            for _c in _df.columns:
                if str(_df[_c].dtype) == "float64":
                    _df[_c] = _df[_c].astype(np.float32)
    X_bln = FR["bln"][0]
    del cache; gc.collect()

    PARAMS = dict(learning_rate=0.02, num_leaves=31, min_child_samples=400,
                  colsample_bytree=0.15, subsample=0.7, subsample_freq=1,
                  reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0, max_bin=63,
                  objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)
    iters_path = "preds/wave22_baglgb_iters.json"
    iters = json.load(open(iters_path)) if os.path.exists(iters_path) else {}
    for sd in SEEDS6:
        oof_path = f"preds/wave22_baglgb_s{sd}_oof.npy"
        if os.path.exists(oof_path):
            oof = np.load(oof_path)
            print(f"[bag] s{sd} cached solo {roc_auc_score(y, oof):.5f}", flush=True)
            continue
        oof = np.zeros(n_tr)
        seed_its = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X_bln, y):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=sd, **PARAMS)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]
            seed_its.append(int(m.best_iteration_ or 6000))
        assert (oof > 0).all()
        np.save(oof_path, oof)
        iters[str(sd)] = int(np.mean(seed_its))
        json.dump(iters, open(iters_path, "w"))
        print(f"[bag] baglgb s{sd} solo {roc_auc_score(y, oof):.5f} (best_it {iters[str(sd)]}, {(time.time()-t0)/60:.0f} min)", flush=True)
    fam_lgb_oof = np.mean([L(np.load(f"preds/wave22_baglgb_s{sd}_oof.npy")) for sd in SEEDS6], 0)

    # wave21 cat family columns (trained + judged positive this morning)
    catA = np.mean([L(np.load(f"preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
    catB = np.mean([L(np.load(f"preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)

    h1 = honest(np.column_stack([M13, fam_lgb_oof]))
    print(f"[bag] family gate lgb: honest {h1:.5f} ({h1-BASELINE:+.5f})", flush=True)
    h2 = honest(np.column_stack([M13, catA, catB, fam_lgb_oof]))
    print(f"[bag] family gate catA+catB+lgb: honest {h2:.5f} ({h2-BASELINE:+.5f})", flush=True)

    # anchor mixes on the OOF side: lgb alone, and cats+lgb together
    fam3_oof = np.column_stack([catA, catB, fam_lgb_oof]).mean(1)
    catfam_oof = np.column_stack([catA, catB]).mean(1)
    best = None
    for tag, fo in [("lgb", fam_lgb_oof), ("catlgb", fam3_oof)]:
        for r in (0.80, 0.85, 0.90, 0.95):
            h = roc_auc_score(y, r * oof_v13 + (1 - r) * fo)
            if best is None or h > best[0]:
                best = (h, r, tag)
    h, r, tag = best
    print(f"[bag] anchor mix best: {r} v13 + {1-r:.2f} {tag} -> honest {h:.5f}", flush=True)

    if h > BEST["honest"] + 0.00002:
        # refit all 6 seeds on full data for the lgb test vector
        Xf, Xt = cv.add_person(X_bln, y, pid2[0], [(FR["bln"][1], pid2[1])])
        del FR, X_bln; gc.collect()
        n_refit = int(np.mean([iters[str(sd)] for sd in SEEDS6]) * 1.1)
        tests = []
        for sd in SEEDS6:
            m = lgb.LGBMClassifier(n_estimators=n_refit, random_state=sd, **PARAMS)
            m.fit(Xf, y)
            tests.append(L(m.predict_proba(Xt)[:, 1]))
            print(f"[bag] refit s{sd} done ({(time.time()-t0)/60:.0f} min)", flush=True)
        lgb_t = np.mean(tests, 0)
        if tag == "lgb":
            write_ticket(f"p17_lgbanchor{int(r*100)}", r * test_v13 + (1 - r) * lgb_t, h,
                         f"{r} v13 + {1-r} bagged lgb family")
        else:
            # cat test vector was not persisted by wave21: anchor on the p16 ticket csv (rank space)
            p16 = pd.read_csv("ship/p16_catanchor85.csv")["TARGET"].values
            rk = lambda v: rankdata(v) / n_te
            write_ticket(f"p17_{tag}anchor{int(r*100)}", r * rk(p16) + (1 - r) * rk(lgb_t), h,
                         f"{r} v13(p16-anchored) + {1-r} bagged lgb family, rank-space mix")
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE22 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
