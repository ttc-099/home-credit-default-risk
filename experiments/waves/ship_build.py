# ship build: v14 candidate = v13 blend + per-member twin denoise (base key, logit space)
# steps:
# 1. map each nonzero-weight member to npz files; verify seed-averaged logit OOF == cache column
# 2. rebuild v13 test blend (shipped weights) as sanity base
# 3. S1: denoise member test preds within TEST-TEST twin groups only (clean full-fit scale)
#    S2: S1 + bridge to train twins via member OOF values (full mirror of the sim)
# 4. write CSVs + verify format byte-level
# guards: shape asserts, corr checks, int casts
import warnings; warnings.filterwarnings("ignore")
import json, os
import numpy as np
import pandas as pd
from scipy.special import logit, expit

L = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))

y = np.load("y_gate.npy")
cache = json.load(open("oof_cache.json"))
W = json.load(open("v13_weights.json"))
te = pd.read_csv("input/test.csv")
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values
n_tr, n_te = len(y), len(te)
assert (te["SK_ID_CURR"].values == sub_ids).all(), "test ids must match sample_submission order"

CAND = {
    "v8_cat":     ["v8_cat_s42", "v8_cat_s7", "v8_cat_s2024"],
    "cat_strong": ["cat_strong_c4_lr0.03_s42"],
    "knn_lgb":    ["lgb_v11_knn_s42", "lgb_v11_knn_s7", "lgb_v11_knn_s2024"],
    "noscore":    ["lgb_noscore_s42", "lgb_noscore_s7", "lgb_noscore_s2024"],
    "nolender":   ["lgb_nolender_s42", "lgb_nolender_s7", "lgb_nolender_s2024"],
    "tuned_xgb":  ["tuned_xgb_t9_s42", "tuned_xgb_t9_s7", "tuned_xgb_t9_s2024"],   # t9 vs t14 resolved by corr check
    "phone_lgb":  ["lgb_v13_phone_s42", "lgb_v13_phone_s7", "lgb_v13_phone_s2024"],
}
ALT = {"tuned_xgb": ["tuned_xgb_t14_s42", "tuned_xgb_t14_s7", "tuned_xgb_t14_s2024"]}

def member_arrays(files):
    oofs, tests = [], []
    for f in files:
        z = np.load(f"preds/{f}.npz")
        oofs.append(L(z["oof"])); tests.append(L(z["test"]))
    mo = np.mean(oofs, axis=0); mt = np.mean(tests, axis=0)
    assert mo.shape == (n_tr,) and mt.shape == (n_te,), (f, mo.shape, mt.shape)
    return mo, mt, len(oofs)

print("=== member verification (cache column vs seed-avg logit OOF) ===", flush=True)
members = {}
for m, files in CAND.items():
    mo, mt, k = member_arrays(files if os.path.exists(f"preds/{files[0]}.npz") else ALT.get(m, files))
    c = np.array(cache[m])
    corr = np.corrcoef(mo, c)[0, 1]
    mad = float(np.abs(mo - c).mean())
    print(f"{m:12s} seeds={k} corr={corr:.6f} mad={mad:.5f} weight={W[m]:.4f}", flush=True)
    if corr < 0.999 and m in ALT:
        files = ALT[m]; mo, mt, k = member_arrays(files)
        corr = np.corrcoef(mo, np.array(cache[m]))[0, 1]
        mad = float(np.abs(mo - np.array(cache[m])).mean())
        print(f"  -> switched to alt {files[0]}: corr={corr:.6f} mad={mad:.5f}", flush=True)
    assert corr > 0.999, f"{m}: member mapping failed (corr {corr})"
    members[m] = (mo, mt)

# twin keys over train+test
al = pd.concat([te.drop(columns="SK_ID_CURR"), pd.read_csv("input/train.csv").drop(columns=["SK_ID_CURR", "TARGET"])], ignore_index=True)
# order: test rows first, then train rows (matches mt/mo indexing)
tr_df = pd.read_csv("input/train.csv")
al = pd.concat([te.drop(columns="SK_ID_CURR"), tr_df.drop(columns=["SK_ID_CURR", "TARGET"])], ignore_index=True)
K = ((al["CODE_GENDER"].astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_ID_PUBLISH"]).astype(int).astype(str) + "_"
      + (al["DAYS_BIRTH"] - al["DAYS_REGISTRATION"]).round().astype(int).astype(str)).values)
pid = pd.factorize(pd.Series(K))[0]
pid_te, pid_tr = pid[:n_te], pid[n_te:]
sz_all = pd.Series(pid).value_counts()

def denoise_test(mt, bridge_oof, use_bridge):
    """test-test twin mean; optionally bridge to train twin OOF value"""
    df_te = pd.DataFrame({"pid": pid_te, "v": mt})
    gm = df_te.groupby("pid")["v"].transform("mean")
    cnt_te = df_te["pid"].map(df_te["pid"].value_counts())
    out = np.where(cnt_te.values > 1, gm.values, mt)
    if use_bridge:
        # train twin OOF mean per pid
        df_tr = pd.DataFrame({"pid": pid_tr, "v": bridge_oof})
        gm_tr = df_tr.groupby("pid")["v"].mean()
        m = pd.Series(pid_te).map(gm_tr)
        solo = cnt_te.values <= 1            # only bridge rows with no test twin (avoid double counting)
        fill = (~m.isna()).values & solo
        out[fill] = 0.5 * out[fill] + 0.5 * m.values[fill]
    return out

def blend(denoised_members):
    s = np.zeros(n_te)
    wsum = 0.0
    for m, (mo, mt) in members.items():
        w = W[m]
        if w <= 0: continue
        s += w * denoised_members[m]
        wsum += w
    return expit(s / wsum)

base_members = {m: mt for m, (mo, mt) in members.items()}
S1 = {m: denoise_test(mt, members[m][0], use_bridge=False) for m, (mo, mt) in members.items()}
S2 = {m: denoise_test(mt, members[m][0], use_bridge=True) for m, (mo, mt) in members.items()}

variants = {
    "v14_s1": blend(S1),
    "v14_s2": blend(S2),
    "v13_rebuilt": blend(base_members),
}
os.makedirs("ship", exist_ok=True)
for name, p in variants.items():
    assert len(p) == n_te and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    df = pd.DataFrame({"SK_ID_CURR": sub_ids, "TARGET": p})
    path = f"ship/{name}.csv"
    df.to_csv(path, index=False)
    # verify: reread, exact ids, sorted format match
    chk = pd.read_csv(path)
    assert (chk["SK_ID_CURR"].values == sub_ids).all() and chk["TARGET"].between(0, 1).all()
    print(f"{name}: rows {len(chk)}, mean {p.mean():.5f}, min {p.min():.5f}, max {p.max():.5f}, sha-decimals-ok", flush=True)

# changed rows report
same = np.isclose(variants["v14_s1"], variants["v13_rebuilt"], atol=1e-9)
print(f"S1 vs rebuilt: {int((~same).sum())} of {n_te} test rows changed", flush=True)
same2 = np.isclose(variants["v14_s2"], variants["v14_s1"], atol=1e-9)
print(f"S2 vs S1: {int((~same2).sum())} additional rows changed (bridged)", flush=True)
print("SHIP BUILD DONE", flush=True)
