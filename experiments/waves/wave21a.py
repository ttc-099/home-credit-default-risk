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


print("WAVE21A DONE", flush=True)
