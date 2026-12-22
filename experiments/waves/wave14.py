# wave 14: symbolic evolution over composite feature expressions
# grammar: top-15 numeric features x {+,-,*,/,min,max,absdiff}, depth<=3
# fitness: 5-fold small-LGBM AUC delta vs base frame (proxy), winners get the full honest gate
# pre-registered ship bar: full honest gate >= BASELINE + 0.0002
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback, random
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave14_results.csv"
t0 = time.time()
rng = np.random.default_rng(7)
PYR = random.Random(7)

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

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate()
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

def log_result(name, honest, note):
    row = pd.DataFrame([dict(name=name, honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict="KEEP" if honest > BASELINE + 0.0002 else "drop", note=note,
                             mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    pd.concat([df, row], ignore_index=True).to_csv(RES, index=False)
    print(f"[{name}] honest {honest:.5f} ({honest-BASELINE:+.5f}) | {note}", flush=True)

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
X_bln = FR["bln"][0]
n_tr = len(y)

SMALL = dict(learning_rate=0.05, num_leaves=31, min_samples_leaf=100, colsample_bytree=0.4,
             subsample=0.8, subsample_freq=1, reg_lambda=10.0, objective="binary",
             n_jobs=2, verbose=-1, n_estimators=400, **{k: v for k, v in LGB_FINAL.items() if k not in ("n_estimators",)})

def small_oof(X):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=11).split(X, y):
        m = lgb.LGBMClassifier(random_state=11, **SMALL)
        m.fit(X.iloc[a], y[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    return roc_auc_score(y, oof)

base_auc = small_oof(X_bln)
print(f"[proxy] base small-LGBM AUC {base_auc:.5f}", flush=True)

# top numeric features by a quick importance fit
m = lgb.LGBMClassifier(random_state=3, **SMALL).fit(X_bln, y)
num_cols = list(X_bln.select_dtypes(include=[np.number]).columns)
imp = pd.Series(m.feature_importances_, index=X_bln.columns)
TOP = [c for c in imp.sort_values(ascending=False).index if c in num_cols][:15]
VALS = {c: X_bln[c].values.astype(np.float64) for c in TOP}
print("[top15]", TOP, flush=True)

# expression grammar
def rand_expr(depth=3):
    if depth == 0 or PYR.random() < 0.3:
        return ("var", PYR.choice(TOP))
    op = PYR.choice(["+", "-", "*", "/", "min", "max", "absdiff"])
    return (op, rand_expr(depth - 1), rand_expr(depth - 1))

def mutate(e, depth=3):
    if PYR.random() < 0.4: return rand_expr(depth)
    if e[0] == "var": return rand_expr(0)
    return (e[0], mutate(e[1], depth - 1), mutate(e[2], depth - 1))

def crossover(a, b):
    if a[0] != "var" and b[0] != "var" and PYR.random() < 0.7:
        return (a[0], crossover(a[1], b[1]), crossover(a[2], b[2]))
    return b if PYR.random() < 0.5 else a

def show(e):
    if e[0] == "var": return e[1]
    l, r = show(e[1]), show(e[2])
    if e[0] == "absdiff": return f"|{l} - {r}|"
    return f"({l} {e[0]} {r})"

EPS = 1e-9
def evaluate(e):
    if e[0] == "var": return VALS[e[1]]
    a, b = evaluate(e[1]), evaluate(e[2])
    op = e[0]
    with np.errstate(all="ignore"):
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/": v = a / (np.abs(b) + EPS)
        elif op == "min": v = np.minimum(a, b)
        elif op == "max": v = np.maximum(a, b)
        else: v = np.abs(a - b)
    v = np.where(np.isfinite(v), v, np.nan).astype(np.float32)
    return v

try:
    POP, GENS = 20, 4
    population = [rand_expr(3) for _ in range(POP)]
    scored = []
    best = None
    for g in range(GENS):
        newcomers = []
        for e in population:
            if e in [x[0] for x in scored]: continue
            v = evaluate(e)
            if np.nansum(np.isfinite(v)) < n_tr * 0.5: continue
            X2 = X_bln.copy(); X2["sym"] = v
            auc = small_oof(X2)
            newcomers.append((e, auc - base_auc, show(e)))
            print(f"[g{g}] {show(e)[:60]:60s} proxy {auc-base_auc:+.5f} ({(time.time()-t0)/60:.0f}m)", flush=True)
        scored.extend(newcomers)
        scored.sort(key=lambda x: -x[1])
        best = scored[0]
        # next generation: elites + mutation + crossover
        elites = [x[0] for x in scored[:6]]
        children = []
        while len(children) < POP - len(elites):
            if PYR.random() < 0.5:
                children.append(mutate(PYR.choice(elites)))
            else:
                children.append(crossover(PYR.choice(elites), PYR.choice(elites)))
        population = elites + children
    print(f"[evo] best expression: {best[2]} | proxy {best[1]:+.5f}", flush=True)

    # full honest gate on the top-3 expressions bundled
    top3 = scored[:3]
    F = pd.DataFrame({f"sym{i}": evaluate(x[0]) for i, x in enumerate(top3)})
    X2 = pd.concat([X_bln.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    assert X2.shape[0] == n_tr
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X2, y):
        Xa, Xb = cv.add_person(X2.iloc[a], y[a], pid2[0][a], [(X2.iloc[b], pid2[0][b])])
        mm = lgb.LGBMClassifier(n_estimators=6000, random_state=42,
                                **{k: v for k, v in dict(learning_rate=0.015, num_leaves=24, min_child_samples=400,
                                  colsample_bytree=0.15, subsample=0.8, subsample_freq=1, reg_lambda=20.0,
                                  reg_alpha=0.5, min_split_gain=0.0, max_bin=63, objective="binary",
                                  n_jobs=2, verbose=-1).items()})
        mm.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
               callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = mm.predict_proba(Xb)[:, 1]
    np.save("preds/wave14_sym_oof.npy", oof)
    log_result("sym_top3", gate(oof), f"top3: {[x[2] for x in top3]}")
except Exception:
    print("[evo] FAILED:\n" + traceback.format_exc(), flush=True)

print(f"WAVE14 DONE in {(time.time()-t0)/60:.0f} min", flush=True)
