# wave 5: the four remaining honest fronts
# 1) per-member platt/isotonic calibration inside the gate (blend transform, no training)
# 2) adversarial sample weighting (train members tilted toward the test distribution)
# 3) person-grouped-fold diversity member (twins share folds, so the member learns a different bias)
# 4) capped coordinate descent on member config with the honest gate as objective (resumable)
# guards: baseline re-assert, try/except per section, int casts, shape asserts
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave5_results.csv"
t0 = time.time()

y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)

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

def gate(new_oof=None, calib=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    assert M.shape[0] == len(y)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        Ma, Mb = M[a].copy(), M[b].copy()
        if calib is not None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.isotonic import IsotonicRegression
            for j in range(M.shape[1]):
                if calib == "platt":
                    lr = LogisticRegression(C=1e6).fit(Ma[:, [j]], y[a])
                    Mb[:, j] = L(lr.predict_proba(Mb[:, [j]])[:, 1])
                else:
                    ir = IsotonicRegression(out_of_bounds="clip").fit(Ma[:, j], y[a])
                    Mb[:, j] = L(ir.predict(Mb[:, j]).clip(1e-6, 1 - 1e-6))
        w = fit_weights(Ma, y[a])
        out[b] = Mb @ w
    return roc_auc_score(y, out)

b0 = gate()
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT - verdicts from this run are void"

def log_result(name, solo, honest, verdict, note=""):
    row = pd.DataFrame([dict(name=name, solo_auc=round(solo, 5) if solo else None,
                             honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict=verdict, note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] solo {solo if solo else '-'} | honest {honest:.5f} ({honest-BASELINE:+.5f}) -> {verdict} | {note}", flush=True)

done = set(pd.read_csv(RES)["name"].tolist()) if os.path.exists(RES) else set()

import lightgbm as lgb
import cv
from exp_final import LGB_FINAL

cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]; al = cache["al"]
import gc
FR.pop("base", None)
for _k in FR:
    for _df in FR[_k]:
        for _c in _df.columns:
            if str(_df[_c].dtype) == "float64":
                _df[_c] = _df[_c].astype(np.float32)
del cache; gc.collect()

X_bln, Xt_bln = FR["bln"]
QUICK = dict(learning_rate=0.015, num_leaves=24, min_child_samples=400, colsample_bytree=0.15,
             subsample=0.8, subsample_freq=1, reg_lambda=20.0, reg_alpha=0.5, min_split_gain=0.0,
             max_bin=63, objective="binary", n_jobs=2, verbose=-1, **LGB_FINAL)

def quick_oof(X, my_pid, seed=42, params=None, weights=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], sample_weight=weights[a] if weights is not None else None,
              eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    assert len(oof) == len(y)
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y), f"{name}: oof length {len(oof)} != {len(y)}"
    np.save(f"preds/wave5_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- 1. calibration-aware blending (report only, pure cache math) ----------
if "calib_report" not in done:
    try:
        hp = gate(calib="platt"); hi = gate(calib="iso")
        log_result("calib_platt", None, hp, "report", "per-member platt inside gate")
        log_result("calib_iso", None, hi, "report", "per-member isotonic inside gate")
        log_result("calib_report", None, b0, "report", f"plain gate reference {b0:.5f}")
    except Exception:
        print("[calib] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- 2. adversarial sample weighting ----------
if "adv_weight" not in done:
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        adv_y = np.concatenate([np.ones(len(y)), np.zeros(len(Xt_bln))])
        Xa = pd.concat([X_bln, Xt_bln], ignore_index=True)
        num_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
        Xn = Xa[num_cols].fillna(0)
        assert Xn.shape[0] == len(adv_y)
        oof_adv = np.zeros(len(adv_y))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(Xn, adv_y):
            m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0)
            m.fit(Xn.iloc[a], adv_y[a])
            oof_adv[b] = m.predict_proba(Xn.iloc[b])[:, 1]
        auc_adv = roc_auc_score(adv_y, oof_adv)
        w = np.clip(oof_adv[:len(y)] / (1 - oof_adv[:len(y)]), 0.25, 4.0)
        w = w / w.mean()
        oof = quick_oof(X_bln, pid2, weights=w)
        run("adv_weight", oof, roc_auc_score(y, oof), f"adv auc {auc_adv:.3f}, w clip .25-4")
    except Exception:
        print("[adv_weight] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- 3. person-grouped-fold diversity member ----------
if "grouped_fold" not in done:
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        oof = np.zeros(len(y)); seen = np.zeros(len(y), bool)
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X_bln, y, groups=pid2[0]):
            Xa, Xb = cv.add_person(X_bln.iloc[a], y[a], pid2[0][a], [(X_bln.iloc[b], pid2[0][b])])
            m = lgb.LGBMClassifier(n_estimators=6000, random_state=42, **QUICK)
            m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]; seen[b] = True
        assert seen.all(), "grouped folds left rows unseen"
        run("grouped_fold", oof, roc_auc_score(y, oof), "person-grouped 5-fold (twins share folds)")
    except Exception:
        print("[grouped_fold] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- 4. coordinate descent on config, honest gate objective ----------
if "cd_final" not in done:
    try:
        PHONE_KEY = (al["CODE_GENDER"].astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str) + "_"
                     + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str))
        codes = pd.factorize(PHONE_KEY)[0]
        my_pid = (codes[:len(y)], codes[len(y):])
        axes = {"learning_rate": [0.008, 0.015, 0.03],
                "num_leaves": [16, 24, 48],
                "min_child_samples": [200, 400, 800],
                "colsample_bytree": [0.10, 0.15, 0.25],
                "reg_lambda": [10.0, 20.0, 40.0],
                "max_bin": [63, 127]}
        cur = {k: QUICK[k] for k in axes}
        oof0 = quick_oof(X_bln, my_pid, params=cur)
        np.save("preds/wave5_cd0_oof.npy", oof0)
        best_h = gate(oof0); evals = 1
        log_result("cd0", roc_auc_score(y, oof0), best_h, "eval", f"start config {json.dumps(cur)}")
        improved, rnd = True, 0
        while improved and evals < 24:
            improved = False; rnd += 1
            for ax, vals in axes.items():
                stop = False
                for v in vals:
                    if evals >= 24: stop = True; break
                    if v == cur[ax]: continue
                    p = dict(cur); p[ax] = v; evals += 1
                    oof = quick_oof(X_bln, my_pid, params=p)
                    np.save(f"preds/wave5_cd{evals}_oof.npy", oof)
                    h = gate(oof)
                    log_result(f"cd{evals}", roc_auc_score(y, oof), h, "eval", f"{ax}={v}")
                    if h > best_h + 1e-5:
                        best_h, cur, improved = h, p, True
                if stop: break
        oof = quick_oof(X_bln, my_pid, params=cur)
        run("cd_final", oof, roc_auc_score(y, oof), json.dumps({k: cur[k] for k in axes}))
        print(f"[cd] best honest {best_h:.5f} after {evals} evals | config {json.dumps(cur)}", flush=True)
    except Exception:
        print("[cd] SECTION FAILED:\n" + traceback.format_exc(), flush=True)

# ---------- final: pool cache + wave5 keeps ----------
try:
    pool = dict(oof_cache)
    for f in os.listdir("preds"):
        if f.startswith("wave5_") and f.endswith("_oof.npy"):
            pool[f.split("_oof")[0]] = L(np.load(f"preds/{f}"))
    M = np.column_stack([pool[k] for k in pool])
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    print(f"FINAL wave5 pool honest {roc_auc_score(y, out):.5f} | members {M.shape[1]}", flush=True)
except Exception:
    print("[final pool] FAILED:\n" + traceback.format_exc(), flush=True)
print("WAVE5 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
