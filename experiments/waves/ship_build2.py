# v14 ship build: exact v13 replica (verified vs shipped CSV) + per-member twin denoise
# v13 recipe (make_v13.py): T[m] = seed-mean of L(test preds); final = sum(w*T); rankdata/N
import warnings; warnings.filterwarnings("ignore")
import json, os
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
S = [42, 7, 2024]
W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_te = len(sub_ids)

def mean_L_npy(files):
    return np.mean([L(np.load(f)) for f in files], 0)

def mean_L_npz_test(files):
    return np.mean([L(np.load(f"preds/{m}.npz")["test"]) for m in files], 0)

# exact MEM test sources for the 7 nonzero members
T = {
    "v8_cat":     mean_L_npy([f"baseline/v8_refit_cat_s{s}.npy" for s in S]),
    "cat_strong": mean_L_npz_test(["cat_strong_c4_lr0.03_s42"]),
    "knn_lgb":    mean_L_npy([f"baseline/knn_refit_s{s}.npy" for s in S]),
    "noscore":    mean_L_npy([f"baseline/v12_refit_noscore_s{s}.npy" for s in S]),
    "nolender":   mean_L_npy([f"baseline/v12_refit_nolender_s{s}.npy" for s in S]),
    "tuned_xgb":  mean_L_npy([f"baseline/v13_refit_xgb_s{s}.npy" for s in S]),
    "phone_lgb":  mean_L_npz_test([f"lgb_v13_phone_s{s}" for s in S]),
}
for k, v in T.items():
    assert v.shape == (n_te,) and np.isfinite(v).all(), k

order = ["v10_lgb", "v10_cat", "v10_xgb", "v8_cat", "v8_xgb", "BLN_lgb", "cat_strong",
         "knn_lgb", "noscore", "nolender", "tuned_xgb", "tuned_lgb", "phone_lgb"]
final_v13 = sum(W[k] * T[k] for k in order if W[k] > 0 and k in T)
r13 = rankdata(final_v13) / n_te

# verify against the actually-shipped CSV
shipped = pd.read_csv("baseline/submission_v13.csv")
assert (shipped["SK_ID_CURR"].values == sub_ids).all(), "id order mismatch vs shipped"
sp = spearmanr(shipped["TARGET"].values, r13).statistic
mad = float(np.abs(shipped["TARGET"].values - r13).max())
print(f"[verify] rebuild vs shipped v13: spearman {sp:.8f} | max abs diff {mad:.2e}", flush=True)
assert sp > 0.99999, "rebuild does not reproduce shipped v13"

# twin graph (base key) over [test; train]
te = pd.read_csv("input/test.csv").drop(columns=["SK_ID_CURR"])
tr_df = pd.read_csv("input/train.csv")
al = pd.concat([te, tr_df.drop(columns=["SK_ID_CURR", "TARGET"])], ignore_index=True)
K = ((al["CODE_GENDER"].astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values)
pid = pd.factorize(pd.Series(K))[0]
pid_te, pid_tr = pid[:n_te], pid[n_te:]
n_tr = len(tr_df)
assert pid_tr.shape == (n_tr,) and pid_te.shape == (n_te,)

def load_oof_members():
    cache = json.load(open("oof_cache.json"))
    return {k: np.array(cache[k]) for k in ["v8_cat", "cat_strong", "knn_lgb", "noscore", "nolender", "tuned_xgb", "phone_lgb"]}

OOF = load_oof_members()

def denoise(mt, bridge_oof, use_bridge):
    df_te = pd.DataFrame({"pid": pid_te, "v": mt})
    gm = df_te.groupby("pid")["v"].transform("mean")
    cnt = df_te["pid"].map(df_te["pid"].value_counts()).values
    out = np.where(cnt > 1, gm.values, mt)
    n_test_twin = int((cnt > 1).sum())
    n_bridge = 0
    if use_bridge:
        gm_tr = pd.DataFrame({"pid": pid_tr, "v": bridge_oof}).groupby("pid")["v"].mean()
        m = pd.Series(pid_te).map(gm_tr)
        fill = (~m.isna()).values & (cnt <= 1)
        out[fill] = 0.5 * out[fill] + 0.5 * m.values[fill]
        n_bridge = int(fill.sum())
    return out, n_test_twin, n_bridge

for tag, bridge in [("s1", False), ("s2", True)]:
    Td = {}
    tot_twin = tot_bridge = 0
    for k in T:
        Td[k], nt, nb = denoise(T[k], OOF[k], bridge)
        tot_twin = nt; tot_bridge = nb
    final = sum(W[k] * Td[k] for k in order if W[k] > 0 and k in Td)
    r = rankdata(final) / n_te
    assert np.isfinite(r).all()
    changed = int((rankdata(final_v13) != rankdata(final)).sum())
    sp14 = spearmanr(r13, r).statistic
    path = f"ship/v14_{tag}.csv"
    os.makedirs("ship", exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r):
            f.write("%d,%.6f\n" % (sid, p))
    chk = list(pd.read_csv(path).itertuples(index=False))
    assert len(chk) == 61500 and all(0 <= c.TARGET <= 1 for c in chk)
    print(f"[v14_{tag}] test-twin rows {tot_twin} | bridged rows {tot_bridge} | rank changes vs v13 {changed} | spearman vs v13 {sp14:.5f} -> {path}", flush=True)

print("V14 BUILD DONE", flush=True)
