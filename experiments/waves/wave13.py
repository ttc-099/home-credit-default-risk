# wave 13: break the optimizer norm
# 1) multi-start weight search vs the single greedy climber (honest 5-fold protocol)
# 2) the full extended member pool (cache plus all extra npz OOF files, deduped) under the same selector
# guards: baseline re-assert, dedupe by corr, shape asserts, int casts
import warnings; warnings.filterwarnings("ignore")
import glob, json, os, time
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
BASELINE = 0.77329
t0 = time.time()

y = np.load("y_gate.npy")
cache = json.load(open("oof_cache.json"))
names13 = list(cache)
M13 = np.column_stack([np.array(cache[k]) for k in names13])
n = len(y)

def auc(w, M, yy):
    return roc_auc_score(yy, M @ w)

def climb(M, yy, w0, rounds=4):
    k = M.shape[1]; w = w0.copy(); best = auc(w, M, yy)
    for _ in range(rounds):
        for i in range(k):
            if w[i] == 0 and not np.isfinite(best): break
            for step in [0.2, 0.1, 0.05, 0.02, -0.02, -0.05, -0.1]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + step)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); v = auc(w2, M, yy)
                if v > best: best, w = v, w2
    return w, best

def greedy(M, yy):
    return climb(M, yy, np.ones(M.shape[1]) / M.shape[1])

def multistart(M, yy, restarts=20, seed=0):
    rng = np.random.default_rng(seed)
    best_w, best = greedy(M, yy)
    for r in range(restarts):
        w0 = rng.dirichlet(np.ones(M.shape[1]))
        if M.shape[1] > 6:
            zero = rng.random(M.shape[1]) < 0.5      # sparsify half the members
            w0[zero] = 0.0
            if w0.sum() == 0: continue
            w0 /= w0.sum()
        w, v = climb(M, yy, w0, rounds=3)
        if v > best: best, w0_ = v, w; best_w = w
    return best_w, best

def honest(M, selector):
    out = np.zeros(n)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(M, y):
        w, _ = selector(M[a], y[a])
        out[b] = M[b] @ w
    return roc_auc_score(y, out)

# guard: replicate known baseline with greedy on the 13 members (2-fold legacy protocol check)
def honest2(M, selector):
    out = np.zeros(n)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=0).split(M, y):
        w, _ = selector(M[a], y[a])
        out[b] = M[b] @ w
    return roc_auc_score(y, out)

g2 = honest2(M13, greedy)
print(f"[guard] greedy 2-fold on 13 members: {g2:.5f} (expect {BASELINE})", flush=True)
assert abs(g2 - BASELINE) < 0.0003, "protocol drift"

h_greedy5 = honest(M13, greedy)
h_multi5 = honest(M13, multistart)
print(f"[13-member, 5-fold] greedy {h_greedy5:.5f} | multi-start {h_multi5:.5f} ({h_multi5-h_greedy5:+.5f})", flush=True)

# extended pool: cache + npz oofs, dedupe (corr > 0.999 with existing columns)
pool = {k: np.array(cache[k]) for k in names13}
groups = {}
for f in sorted(glob.glob("preds/*.npz")):
    base = os.path.basename(f)[:-4]
    stem = base.rsplit("_s", 1)[0] if "_s" in base else base
    groups.setdefault(stem, []).append(f)
for stem, files in sorted(groups.items()):
    try:
        oof = np.mean([L(np.load(f)["oof"]) for f in files], 0)
    except Exception:
        continue
    if oof.shape != (n,): continue
    pool[f"npz_{stem}"] = oof

cols = list(pool)
Mall = np.column_stack([pool[c] for c in cols])
keep = list(range(len(names13)))
for j in range(len(names13), len(cols)):
    c = np.corrcoef(Mall[:, j], Mall[:, keep].mean(axis=1))[0, 1] if len(keep) else 0
    # dedupe: skip if corr > 0.999 with ANY kept column
    dup = any(abs(np.corrcoef(Mall[:, j], Mall[:, kk])[0, 1]) > 0.999 for kk in keep)
    if not dup: keep.append(j)
Mext = Mall[:, keep]
print(f"[pool] {len(cols)} candidates -> {Mext.shape[1]} after dedupe (13 cache + {Mext.shape[1]-13} new)", flush=True)

h_ext_g = honest(Mext, greedy)
h_ext_m = honest(Mext, multistart)
print(f"[extended, 5-fold] greedy {h_ext_g:.5f} | multi-start {h_ext_m:.5f} (vs baseline {h_ext_m-BASELINE:+.5f})", flush=True)
best_w, _ = multistart(Mext, y)
top = sorted(zip([cols[k] for k in keep], best_w), key=lambda x: -x[1])[:12]
print("top weights:", [(k, round(float(v), 3)) for k, v in top if v > 0.01], flush=True)
print(f"WAVE13 DONE in {(time.time()-t0)/60:.1f} min", flush=True)
