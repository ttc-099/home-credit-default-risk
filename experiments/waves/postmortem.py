# v14 post-mortem: quantify WHY the twin denoise failed to transfer, and what could still work
# 1. scale mismatch: per member, OOF logit stats (train) vs refit test logit stats (test)
# 2. noise-to-cancel: twin-pair score agreement of the ACTUAL v13 artifacts, test-test vs train-train
# 3. if bridge info is real but scale-broken: quantile-matched bridge simulation potential
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
S = [42, 7, 2024]
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)
W = json.load(open("v13_weights.json"))

def mean_L_npy(files): return np.mean([L(np.load(f)) for f in files], 0)
def mean_L_npz_test(files): return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)

T = {
    "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
    "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
    "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
}
cache = json.load(open("oof_cache.json"))
y = np.load("y_gate.npy")
n_tr = len(y)

# twin keys over [test; train]
te = pd.read_csv("input/test.csv").drop(columns=["SK_ID_CURR"])
tr_df = pd.read_csv("input/train.csv")
al = pd.concat([te, tr_df.drop(columns=["SK_ID_CURR", "TARGET"])], ignore_index=True)
K = ((al["CODE_GENDER"].astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values)
pid = pd.factorize(pd.Series(K))[0]
pid_te, pid_tr = pid[:n_te], pid[n_te:]

print("=== 1. scale mismatch per member (logit space): OOF-train vs refit-test ===", flush=True)
for m in T:
    o, t = np.array(cache[m]), T[m]
    print(f"{m:12s} OOF mu {o.mean():+.3f} sd {o.std():.3f} | TEST mu {t.mean():+.3f} sd {t.std():.3f} | sd ratio {t.std()/o.std():.3f}", flush=True)

print("=== 2. twin-pair agreement of actual artifacts ===", flush=True)
def pair_stats(vals, pid_arr, tag):
    df = pd.DataFrame({"pid": pid_arr, "v": vals})
    sz = df["pid"].value_counts()
    df = df[df["pid"].map(sz) > 1].sort_values("pid")
    v1 = df.groupby("pid")["v"].nth(0)
    v2 = df.groupby("pid")["v"].nth(1)
    v1, v2 = v1.values, v2.values
    # spread between pair members, normalized by overall sd (1/sqrt(2) of noise sd)
    spread = np.abs(v1 - v2).mean() / vals.std()
    r = np.corrcoef(v1, v2)[0, 1]
    print(f"{tag:28s} pairs {len(v1):5d} | mean|diff|/sd {spread:.4f} | corr {r:.4f}", flush=True)

blend_oof = sum(W[k] * np.array(cache[k]) for k in T)      # v13 weights on OOF (proxy)
order = ["v10_lgb", "v10_cat", "v10_xgb", "v8_cat", "v8_xgb", "BLN_lgb", "cat_strong",
         "knn_lgb", "noscore", "nolender", "tuned_xgb", "tuned_lgb", "phone_lgb"]
blend_test = sum(W[k] * T[k] for k in order if W[k] > 0 and k in T)
pair_stats(blend_oof, pid_tr, "v13 blend OOF (train twins)")
pair_stats(blend_test, pid_te, "v13 blend refit (test twins)")
for m in ("tuned_xgb", "phone_lgb"):
    pair_stats(np.array(cache[m]), pid_tr, f"{m} OOF (train twins)")
    pair_stats(T[m], pid_te, f"{m} refit (test twins)")

print("=== 3. how much did v14_s2 actually move bridged rows? ===", flush=True)
v14 = pd.read_csv("ship/v14_s2.csv")["TARGET"].values
v13r = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values
rank_move = np.abs(rankdata(v14) - rankdata(v13r))
cnt_te = pd.Series(pid_te).map(pd.Series(pid_te).value_counts()).fillna(0).values
gm_tr = pd.DataFrame({"pid": pid_tr}).groupby("pid").size()
has_tr = pd.Series(pid_te).map(gm_tr).fillna(0).values > 0
bridged = (cnt_te <= 1) & has_tr
testwin = cnt_te > 1
print(f"test-test twin rows ({int(testwin.sum())}): mean rank move {rank_move[testwin].mean():.0f}", flush=True)
print(f"bridged rows ({int(bridged.sum())}):       mean rank move {rank_move[bridged].mean():.0f}", flush=True)
print(f"untouched rows ({int((~testwin & ~bridged).sum())}):     mean rank move {rank_move[~testwin & ~bridged].mean():.0f}", flush=True)
print("POST-MORTEM DONE", flush=True)
