# wave26: combinatorial rank-mix farm - every pair/triple of the best independent vectors
import warnings; warnings.filterwarnings("ignore")
import itertools, json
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
f10_o = L(np.load("preds/wave15_fold10_member_oof.npy"))
catA = np.mean([L(np.load(f"preds/wave21_catA_d6lr03_s{s}_oof.npy")) for s in (13, 777)], 0)
catB = np.mean([L(np.load(f"preds/wave21_catB_d5lr05_s{s}_oof.npy")) for s in (13, 777)], 0)
cat_o = (catA + catB) / 2
V14o = [np.mean([L(np.load(f"preds/{g}_s{s}.npz")["oof"]) for s in sd], 0)
        for g, sd in [("tunedxgb_v14",(13,777,99)),("phonelgb_v14",(13,777,99)),("tunedlgb_v14",(13,777,99)),("cat_v14_tuned",(42,7,2024))]]
O7 = [np.array(oof_cache[k]) for k in ("v8_cat","knn_lgb","noscore","nolender","tuned_xgb")]
eq11_o = np.column_stack(O7 + V14o + [np.array(oof_cache["cat_strong"]), np.array(oof_cache["phone_lgb"])]).mean(1)
top8_o = np.column_stack([np.array(oof_cache[k]) for k in ("tuned_xgb","phone_lgb","v8_cat","cat_strong","nolender","noscore")] + [V14o[1], V14o[3]]).mean(1)
OOFC = {"v13": oof_v13, "f10": f10_o, "cat": cat_o, "eq11": eq11_o, "top8": top8_o}

REC = {  # shipped vector -> logit-space OOF recipe
  "p13":   {"v13": 0.85, "f10": 0.15},
  "p16":   {"v13": 0.85, "cat": 0.15},
  "p9":    {"eq11": 1.0},
  "top8":  {"top8": 1.0},
  "tri30": {"v13": 0.75, "f10": 0.075, "cat": 0.175},
}
RANK = {k: pd.read_csv(f"ship/{f}")["TARGET"].values * n_te for k, f in
        [("p13","p13_anchor85f10.csv"),("p16","p16_catanchor85.csv"),("p9","p9_eq11.csv"),
         ("top8","p2x_top8.csv"),("tri30","p18_tri30.csv")]}
v13_ship = pd.read_csv("baseline/submission_v13.csv")["TARGET"].values

res = []
def build(name, mix):  # mix: {ticket: weight}
    o = np.zeros(len(y))
    for t, a in mix.items():
        for c, w in REC[t].items(): o += a * w * OOFC[c]
    h = roc_auc_score(y, o)
    if h < 0.77340: 
        print(f"[skip] {name} honest {h:.5f}", flush=True); return
    r = rankdata(sum(a * RANK[t] for t, a in mix.items())) / n_te
    path = f"ship/{name}.csv"
    with open(path, "w", newline="") as f:
        f.write("SK_ID_CURR,TARGET\n")
        for sid, p in zip(sub_ids, r): f.write("%d,%.6f\n" % (sid, p))
    chk = pd.read_csv(path)
    assert len(chk) == 61500 and (chk.SK_ID_CURR.values == sub_ids).all() and chk.TARGET.between(0, 1).all()
    sp13 = spearmanr(chk.TARGET.values, RANK["p13"] / n_te).statistic
    res.append((h, name, sp13))
    print(f"[ticket] {name} honest {h:.5f} sp_p13 {sp13:.6f} mix={mix}", flush=True)

ks = list(REC)
for a, b in itertools.combinations(ks, 2):
    for al in (0.35, 0.5, 0.65):
        build(f"p2y_{a[:4]}{b[:4]}{int(al*100)}", {a: al, b: 1 - al})
for combo in itertools.combinations(ks, 3):
    build(f"p2y_t{combo[0][:2]}{combo[1][:2]}{combo[2][:2]}", {t: 1/3 for t in combo})
res.sort(reverse=True)
print("\nTOP5:", [(n, round(h, 5)) for h, n, _ in res[:5]], flush=True)
print(f"WAVE26 DONE ({len(res)} tickets)", flush=True)
