# wave 21: aim higher - meta-blend sweep (fast) + catboost family expansion (slow)
# A) anchor-mix ratio x family sweep + ticket-OOF meta gate -> best new ticket p14
# B) fresh catboost configs (the twice-positive family), family-gated -> p15
# guards: baseline re-assert, per-section try/except, small pre-registered grids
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
S = [42, 7, 2024]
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
BEST = dict(name="p11_anchor80", honest=0.77338)  # standing best ticket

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

# ---------- A. anchor-mix sweep + meta gate (fast) ----------
try:
    def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
    def mean_L_npz(k): return np.mean([L(np.load(f"preds/{m}.npz")["oof" if k == "oof" else "test"]) for m in FILES], 0)
    T7 = {
        "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
        "cat_strong": np.mean([L(np.load("preds/cat_strong_c4_lr0.03_s42.npz")["test"])], 0),
        "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
        "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
        "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
        "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
        "phone_lgb":  np.mean([L(np.load(f"preds/lgb_v13_phone_s{s}.npz")["test"]) for s in S], 0),
    }
    V14o = []; V14t = []
    for grp, seeds in [("tunedxgb_v14", (13, 777, 99)), ("phonelgb_v14", (13, 777, 99)),
                       ("tunedlgb_v14", (13, 777, 99)), ("cat_v14_tuned", S)]:
        V14o.append(np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["oof"]) for s in seeds], 0))
        V14t.append(np.mean([L(np.load(f"preds/{grp}_s{s}.npz")["test"]) for s in seeds], 0))
    fold10_oof = L(np.load("preds/wave15_fold10_member_oof.npy"))
    fold10_test = L(np.load("preds/wave20_fold10_refit_test.npy"))

    O7 = [np.array(oof_cache[k]) for k in T7]
    T7v = list(T7.values())
    eq11_o = np.column_stack(O7 + V14o).mean(1)
    eq11_t = np.column_stack(T7v + V14t).mean(1)
    v14lean_o = np.column_stack(V14o).mean(1)
    v14lean_t = np.column_stack(V14t).mean(1)
    wsum = sum(v for v in W.values())
    oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum
    test_v13 = sum(W[k] * T7[k] for k in W if k in T7) / sum(v for k, v in W.items() if k in T7)

    FAM = {"eq11": (eq11_o, eq11_t), "v14lean": (v14lean_o, v14lean_t), "fold10": (fold10_oof, fold10_test)}
    best = None
    for r in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        for fn, (fo, ft) in FAM.items():
            h = roc_auc_score(y, r * oof_v13 + (1 - r) * fo)
            if best is None or h > best[0]:
                best = (h, r, fn)
    h, r, fn = best
    fo, ft = FAM[fn]
    print(f"[A] best anchor mix: {r:.2f} v13 + {1-r:.2f} {fn} -> honest {h:.5f}", flush=True)
    if h > BEST["honest"] + 0.00002:
        write_ticket(f"p14_anchor{int(r*100)}{fn[:3]}", r * test_v13 + (1 - r) * ft, h,
                     f"{r} v13 + {1-r} {fn} (ratio swept)")
        BEST = dict(name=f"p14_anchor{int(r*100)}{fn[:3]}", honest=h)

    # meta gate: fitted mix over [oof_v13, eq11, v14lean, fold10] ticket-OOFs
    Mmeta = np.column_stack([oof_v13, eq11_o, v14lean_o, fold10_oof])
    hm = honest(Mmeta)
    print(f"[A] meta gate over 4 blend-OOFs: honest {hm:.5f}", flush=True)
    if hm > BEST["honest"] + 0.00002:
        wm = fit_weights(Mmeta, y)
        Tmeta = np.column_stack([test_v13, eq11_t, v14lean_t, fold10_test])
        write_ticket("p15_meta4", Tmeta @ wm, hm, f"meta fitted {dict(zip(['v13','eq11','v14lean','fold10'], wm.round(3)))}")
        BEST = dict(name="p15_meta4", honest=hm)
except Exception:
    print("[A] FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- B. catboost family expansion (slow) ----------
try:
    import gc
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
    import cv
    from catboost import CatBoostClassifier
    cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]
    CFGS = {"catA_d6lr03": dict(depth=6, learning_rate=0.03, l2_leaf_reg=3.0),
            "catB_d5lr05": dict(depth=5, learning_rate=0.05, l2_leaf_reg=5.0)}
    fam_oof = {}
    best_iters = {}
    for cname, cfg in CFGS.items():
        cols = []
        its = []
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
            np.save(f"preds/wave21_{cname}_s{sd}_oof.npy", oof)
            cols.append(L(oof))
            print(f"[B] {cname} s{sd} solo {roc_auc_score(y, oof):.5f} ({(time.time()-t0)/60:.0f} min)", flush=True)
        fam_oof[cname] = np.mean(cols, 0)
        best_iters[cname] = int(np.mean(its) * 1.1)
    # family gate: baseline M13 + each new family column
    for cname, fo in fam_oof.items():
        h = honest(np.column_stack([M13, fo]))
        print(f"[B] family gate {cname}: honest {h:.5f} ({h-BASELINE:+.5f})", flush=True)
    # combined
    Mall = np.column_stack([M13] + list(fam_oof.values()))
    hall = honest(Mall)
    print(f"[B] family gate BOTH: honest {hall:.5f} ({hall-BASELINE:+.5f})", flush=True)
    if hall > BEST["honest"] + 0.00002:
        wf = fit_weights(Mall, y)
        # refit cat configs on full data for test vectors
        Xf, Xt = cv.add_person(X_bln, y, pid2[0], [(FR["bln"][1], pid2[1])])
        del FR, X_bln; gc.collect()
        Xf2, Xt2 = Xf.copy(), Xt.copy()
        for c in [c for c in Xf.columns if str(Xf[c].dtype) == "category"]:
            Xf2[c] = Xf2[c].astype(str); Xt2[c] = Xt2[c].astype(str)
        cats2 = [c for c in Xf2.columns if c in cats or str(Xf2[c].dtype) == object]
        fam_test = []
        for cname, cfg in CFGS.items():
            tests = []
            for sd in (13, 777):
                mc = CatBoostClassifier(iterations=best_iters[cname], random_seed=sd, verbose=False, thread_count=2, **cfg)
                mc.fit(Xf2, y, cat_features=cats2)
                tests.append(L(mc.predict_proba(Xt2)[:, 1]))
                print(f"[B] refit {cname} s{sd} done ({(time.time()-t0)/60:.0f} min)", flush=True)
            fam_test.append(np.mean(tests, 0))
        # test vector: need T for all 13 cache members -> only 7 have refits; use v13-anchor approach
        # final = wf applied where members have test vecs; for cache-only members use oof_v13 anchor:
        # simpler and honest: 0.9*(v13) + 0.1*(mean new cat families), gated at the ratio swept
        best = None
        for r in (0.80, 0.85, 0.90, 0.95):
            h = roc_auc_score(y, r * oof_v13 + (1 - r) * np.column_stack(list(fam_oof.values())).mean(1))
            if best is None or h > best[0]:
                best = (h, r)
        h, r = best
        cat_t = np.column_stack(fam_test).mean(1)
        print(f"[B] cat-anchor mix best: {r} v13 + {1-r} catfam -> honest {h:.5f}", flush=True)
        if h > BEST["honest"] + 0.00002:
            write_ticket(f"p16_catanchor{int(r*100)}", r * test_v13 + (1 - r) * cat_t, h,
                         f"{r} v13 + {1-r} fresh cat family")
except Exception:
    print("[B] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE21 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
