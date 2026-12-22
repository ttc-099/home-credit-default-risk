# wave 4: the two crashed experiments rebuilt with guards
# guards: baseline re-assert before any verdict; shape asserts after every concat;
# per-section try/except so one failure cannot kill the rest of the queue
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
RES = "wave4_results.csv"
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

def gate(new_oof=None):
    cols = [np.array(oof_cache[k]) for k in names] + ([L(np.asarray(new_oof))] if new_oof is not None else [])
    M = np.column_stack(cols)
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

# guard 1: the un-augmented cache must reproduce the baseline or nothing below is trustworthy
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

def quick_oof(X, my_pid, seed=42, params=None):
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xa, Xb = cv.add_person(X.iloc[a], y[a], my_pid[0][a], [(X.iloc[b], my_pid[0][b])])
        m = lgb.LGBMClassifier(n_estimators=6000, random_state=seed, **(params or QUICK))
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(250, verbose=False)])
        oof[b] = m.predict_proba(Xb)[:, 1]
    return oof

def run(name, oof, solo, note=""):
    assert len(oof) == len(y), f"{name}: oof length {len(oof)} != {len(y)}"
    np.save(f"preds/wave4_{name}_oof.npy", oof)
    h = gate(oof)
    log_result(name, solo, h, "KEEP" if h > BASELINE + 0.0002 else "drop", note)

# ---------- 1. digit_fraud (wave2 crash: flags built over train+test, index-aligned concat ballooned rows) ----------
if "digit_fraud" not in done:
    try:
        inc = al["AMT_INCOME_TOTAL"]
        F = pd.DataFrame({
            "inc_round_k": (inc % 1000 == 0).astype(int).values,
            "inc_round_500": (inc % 500 == 0).astype(int).values,
            "age_heap": ((-al.DAYS_BIRTH % 365) < 7).astype(int).values,
            "credit_round_10k": (al.AMT_CREDIT % 10000 == 0).astype(int).values,
            "annuity_round_100": (al.AMT_ANNUITY.fillna(-1) % 100 == 0).astype(int).values,
        })
        X2 = pd.concat([X_bln.reset_index(drop=True), F.iloc[:len(y)].reset_index(drop=True)], axis=1)
        assert X2.shape[0] == len(y) and X2.shape[1] == X_bln.shape[1] + 5, f"concat shape {X2.shape}"
        oof = quick_oof(X2, pid2)
        run("digit_fraud", oof, roc_auc_score(y, oof), "rounding/heaping flags (shape-fixed)")
    except Exception:
        print("[digit_fraud] SECTION FAILED, continuing:\n" + traceback.format_exc(), flush=True)

# ---------- 2. mlp_member (wave3 crash: int8 cat.codes overflow -> negative Linear input dim) ----------
if "mlp_member" not in done:
    try:
        import torch, torch.nn as nn
        class MLP(nn.Module):
            def __init__(self, d, cats_card):
                super().__init__()
                self.emb = nn.ModuleList([nn.Embedding(int(c) + 1, int(min(8, c // 2 + 1))) for c in cats_card])
                e = sum(int(min(8, c // 2 + 1)) for c in cats_card)
                assert d + e > 0, f"mlp input dim {d}+{e} not positive"
                self.net = nn.Sequential(nn.Linear(d + e, 256), nn.ReLU(), nn.Dropout(0.2),
                                         nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
            def forward(self, xnum, xcat):
                e = torch.cat([emb(xcat[:, i]) for i, emb in enumerate(self.emb)], 1)
                return self.net(torch.cat([xnum, e], 1)).squeeze(1)
        cats = [c for c in X_bln.columns if str(X_bln[c].dtype) == "category"]
        nums = [c for c in X_bln.columns if c not in cats]
        med = X_bln[nums].median()
        Xn = ((X_bln[nums].fillna(med) - X_bln[nums].mean()) / (X_bln[nums].std() + 1e-9)).values.astype(np.float32)
        codes = {c: pd.concat([X_bln[c], Xt_bln[c]]).astype("category").cat.codes for c in cats}
        card = {c: int(codes[c].max()) + 2 for c in cats}   # int() cast: cat.codes is int8, numpy2 overflows silently
        Xc = np.column_stack([codes[c].values[:len(y)] for c in cats]).astype(np.int64)
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xn, y):
            torch.manual_seed(42)
            mdl = MLP(len(nums), [card[c] for c in cats])
            opt = torch.optim.Adam(mdl.parameters(), lr=1e-3, weight_decay=1e-5)
            xt = torch.tensor(Xn[a]); yt = torch.tensor(y[a].astype(np.float32)); ct = torch.tensor(Xc[a])
            xb = torch.tensor(Xn[b]); cb = torch.tensor(Xc[b])
            for ep in range(12):
                mdl.train()
                for i in range(0, len(a), 4096):
                    sl = slice(i, i + 4096)
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(mdl(xt[sl], ct[sl]), yt[sl])
                    loss.backward(); opt.step()
            mdl.eval()
            with torch.no_grad():
                oof[b] = torch.sigmoid(mdl(xb, cb)).numpy()
        run("mlp_member", oof, roc_auc_score(y, oof), "torch mlp with embeddings (int8 overflow fixed)")
    except Exception:
        print("[mlp_member] SECTION FAILED, continuing:\n" + traceback.format_exc(), flush=True)

# ---------- 3. final pooled gate over all saved members (LEAK_* excluded by prefix) ----------
try:
    pool = dict(oof_cache)
    for f in os.listdir("preds"):
        if (f.startswith("wave4_") or f.startswith("wave3_") or f.startswith("wave2_") or f.startswith("sweep_")) and f.endswith("_oof.npy"):
            pool[f.split("_oof")[0]] = L(np.load(f"preds/{f}"))
    M = np.column_stack([pool[k] for k in pool])
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    print(f"FINAL pool honest {roc_auc_score(y, out):.5f} | members {M.shape[1]}", flush=True)
except Exception:
    print("[final pool] FAILED:\n" + traceback.format_exc(), flush=True)
print("WAVE4 DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)
