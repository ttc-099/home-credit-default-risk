# wave 8: deep-dive the twin-averaging KEEP - the only live signal
# all label-free transforms on honest scores, judged by the same 2-fold protocol
# 1) per-member denoise (base / phone): average each cache column within twin groups, then gate
# 2) union graph: connected components of base+phone edges, component mean
# 3) sequential key passes: base-then-phone and phone-then-base
# 4) strength sweep 0.75 / 1.25 (blend level, base key)
# 5) stacked: per-member denoise (base) + blend-level denoise (base)
# guards: baseline re-assert, try/except per section, shape asserts
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json, traceback
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
RES = "wave8_results.csv"
t0 = time.time()

y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names = list(oof_cache)
Mraw = np.column_stack([np.array(oof_cache[k]) for k in names])
assert Mraw.shape[0] == len(y)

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

def gate_M(M):
    """honest 2-fold over an (already transformed) member matrix"""
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return roc_auc_score(y, out)

b0 = gate_M(Mraw)
print(f"[guard] baseline honest {b0:.5f} (expect {BASELINE})", flush=True)
assert abs(b0 - BASELINE) < 0.0003, "GATE DRIFT"

def log_result(name, honest, note=""):
    row = pd.DataFrame([dict(name=name, honest=round(honest, 5), delta=round(honest - BASELINE, 5),
                             verdict="KEEP" if honest > BASELINE + 0.0002 else "drop",
                             note=note, mins=round((time.time() - t0) / 60, 1))])
    df = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame()
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(RES, index=False)
    print(f"[{name}] honest {honest:.5f} ({honest-BASELINE:+.5f}) | {note}", flush=True)

def blend_oof(M):
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        out[b] = M[b] @ fit_weights(M[a], y[a])
    return out

# twin keys on train rows
al_len = len(y)
import pickle
cache = pd.read_pickle("feat_cache.pkl"); al = cache["al"]; del cache
K_BASE = ((al["CODE_GENDER"].astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
           + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values[:al_len])
K_PHONE = (K_BASE + "_" + (al["DAYS_BIRTH"] - al["DAYS_LAST_PHONE_CHANGE"]).astype(int).astype(str).values[:al_len])
pid_b = pd.factorize(pd.Series(K_BASE))[0]
pid_p = pd.factorize(pd.Series(K_PHONE))[0]

def group_mean_replace(v, pid, strength=1.0):
    """replace each twin-group member's value with (1-strength)*v + strength*group mean"""
    df = pd.DataFrame({"pid": pid, "v": v})
    gm = df.groupby("pid")["v"].transform("mean")
    sz = df["pid"].map(df["pid"].value_counts())
    out = np.where(sz.values > 1, (1 - strength) * v + strength * gm.values, v)
    assert out.shape == v.shape
    return out

def union_components():
    """connected components over base+phone twin edges"""
    parent = np.arange(al_len)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj: parent[ri] = rj
    for pid in (pid_b, pid_p):
        df = pd.DataFrame({"pid": pid})
        df["row"] = np.arange(al_len)
        for _, grp in df.groupby("pid"):
            if len(grp) > 1:
                rows = grp["row"].values
                for r in rows[1:]:
                    union(rows[0], r)
    return np.array([find(i) for i in range(al_len)])

try:
    # 1. per-member denoise
    for key_name, pid in [("base", pid_b), ("phone", pid_p)]:
        Md = Mraw.copy()
        for j in range(Mraw.shape[1]):
            Md[:, j] = group_mean_replace(Md[:, j], pid, 1.0)
        h = gate_M(Md)
        log_result(f"denoise_members_{key_name}", h, f"all 13 members twin-denoised ({key_name}) then gated")
        # 5. stacked: denoised members + blend-level denoise
        bl = blend_oof(Md)
        bl2 = group_mean_replace(bl, pid, 1.0)
        h2 = roc_auc_score(y, bl2)
        log_result(f"stacked_{key_name}", h2, "denoised members -> blend -> blend-level denoise")
except Exception:
    print(traceback.format_exc(), flush=True)

try:
    # 2. union graph component mean (blend level)
    comp = union_components()
    bl = blend_oof(Mraw)
    blu = group_mean_replace(bl, comp, 1.0)
    log_result("union_blend", roc_auc_score(y, blu), "component mean over base+phone union graph")
    # 3. sequential passes
    bl_bp = group_mean_replace(group_mean_replace(bl, pid_b, 1.0), pid_p, 1.0)
    log_result("seq_base_phone", roc_auc_score(y, bl_bp), "base pass then phone pass")
    bl_pb = group_mean_replace(group_mean_replace(bl, pid_p, 1.0), pid_b, 1.0)
    log_result("seq_phone_base", roc_auc_score(y, bl_pb), "phone pass then base pass")
    # 4. strength sweep
    for s in (0.75, 1.25):
        bls = group_mean_replace(bl, pid_b, s)
        log_result(f"strength_{s}", roc_auc_score(y, bls), f"blend-level base key strength {s}")
except Exception:
    print(traceback.format_exc(), flush=True)

print("WAVE8 DONE in %.1f min" % ((time.time() - t0) / 60), flush=True)
