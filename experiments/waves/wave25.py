# wave25: rank-mix ticket farm around the four best-drawing independent vectors
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import pandas as pd

L = lambda p: logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
y = np.load("y_gate.npy")
oof_cache = json.load(open("oof_cache.json"))
names13 = list(oof_cache); W = json.load(open("v13_weights.json"))
sub_ids = pd.read_csv("input/sample_submission.csv")["SK_ID_CURR"].values; n_te = len(sub_ids)
M13 = np.column_stack([np.array(oof_cache[k]) for k in names13])
wsum = sum(v for v in W.values())
oof_v13 = sum(W[k] * M13[:, names13.index(k)] for k in W) / wsum

# OOF components matching each shipped vector's recipe
f10_o = L(np.load("preds/wave15_fold10_member_oof.npy"))
catA = np.mean([L(np.load(f"preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
catB = np.mean([L(np.load(f"preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
cat_o = (catA + catB) / 2
V14o = [np.mean([L(np.load(f"preds/{g}_s{s}.npz")["oof"]) for s in sd], 0)
        for g, sd in [("tunedxgb_v14",(13,777,99)),("phonelgb_v14",(13,777,99)),("tunedlgb_v14",(13,777,99)),("cat_v14_tuned",(42,7,2024))]]
O7 = [np.array(oof_cache[k]) for k in ("v8_cat","knn_lgb","noscore","nolender","tuned_xgb")]
eq11_o = np.column_stack(O7 + V14o + [np.array(oof_cache["cat_strong"]), np.array(oof_cache["phone_lgb"])]).mean(1)
top8_o = np.column_stack([np.array(oof_cache[k]) for k in ("tuned_xgb","phone_lgb","v8_cat","cat_strong","nolender","noscore")] + [V14o[1], V14o[3]]).mean(1)

# component OOF recipes of the shipped rank vectors
comp = {
  "p13":  (0.85, {"v13": 0.85, "f10": 0.15}),
  "p16":  (0.85, {"v13": 0.85, "cat": 0.15}),
  "p9":   (1.0,  {"eq11": 1.0}),
  "top8": (1.0,  {"top8": 1.0}),
}
OOFC = {"v13": oof_v13, "f10": f10_o, "cat": cat_o, "eq11": eq11_o, "top8": top8_o}
RANK = {"p13": pd.read_csv("ship/p13_anchor85f10.csv")["TARGET"].values * n_te,
        "p16": pd.read_csv("ship/p16_catanchor85.csv")["TARGET"].values * n_te,
        "p9":  pd.read_csv("ship/p9_eq11.csv")["TARGET"].values * n_te,
        "top8": pd.read_csv("ship/p2x_top8.csv")["TARGET"].values * n_te}
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values

def oof_of(ticket, alpha_map):
    o = np.zeros(len(y))
    for tname, a in alpha_map.items():
        for cname, w in comp[tname][1].items():
            o += a * w * OOFC[cname]
    return o

cands = [
  ("p19_1316eq", {"p13": 0.4, "p16": 0.4, "top8": 0.2}),
  ("p19_1316",   {"p13": 0.5, "p16": 0.5}),
  ("p19_13top",  {"p13": 0.5, "top8": 0.5}),
  ("p19_16top",  {"p16": 0.5, "top8": 0.5}),
  ("p19_all4",   {"p13": 0.25, "p16": 0.25, "p9": 0.25, "top8": 0.25}),
  ("p19_139",    {"p13": 0.45, "p16": 0.1, "p9": 0.45}),
  ("p19_16p9",   {"p16": 0.45, "p9": 0.1, "top8": 0.45}),
]
res = []
for name, am in cands:
    o = oof_of(name, am)
    h = roc_auc_score(y, o)
    r = rankdata(sum(a * RANK[t] for t, a in am.items())) / n_te
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp13 = spearmanr(chk.TARGET.values, RANK["p13"] / n_te).statistic
    spv = spearmanr(chk.TARGET.values, v13_ship).statistic
    res.append((h, name, sp13, spv))
    print(f"[ticket] {name}: honest {h:.5f} | sp_p13 {sp13:.6f} | sp_v13 {spv:.6f}", flush=True)
res.sort(reverse=True)
print("TOP3:", [(n, round(h,5)) for h, n, _, _ in res[:3]], flush=True)
