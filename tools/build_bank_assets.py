#!/usr/bin/env python3
# bank-view dashboard assets: stats.json + seaborn/matplotlib PNGs from train.csv + blend OOF
import json, os, sys
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns

sns.set_theme(style="darkgrid", rc={
    "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d", "grid.color": "#21262d",
    "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e", "font.size": 11})
C_GOOD, C_BAD, C_ACC, C_GOLD = "#3fb950", "#f85149", "#58a6ff", "#d29922"
OUT = sys.argv[1] if len(sys.argv) > 1 else "assets"
os.makedirs(OUT, exist_ok=True)

SW = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr = pd.read_csv(f"{SW}/input/train.csv")
y = tr["TARGET"].values

# model scores: the production blend OOF (logit cache @ v13 weights -> prob)
cache = json.load(open(f"{SW}/oof_cache.json"))
W = json.load(open(f"{SW}/v13_weights.json"))
names = list(cache)
M = np.column_stack([np.array(cache[k]) for k in names])
wsum = sum(v for v in W.values())
score = expit(sum(W[k] * M[:, names.index(k)] for k in W) / wsum)

auc = roc_auc_score(y, score)
fpr, tpr, _ = roc_curve(y, score)
# KS
n1, n0 = (y == 1).sum(), (y == 0).sum()
ths = np.quantile(score, np.linspace(0, 1, 201))
ks = max(np.abs((score[y == 1][:, None] <= ths).mean(0) - (score[y == 0][:, None] <= ths).mean(0)))

# ---- stats.json ----
stats = {
    "portfolio": {
        "clients": int(len(tr)),
        "default_rate": round(float(y.mean()), 4),
        "avg_credit": int(tr.AMT_CREDIT.mean()),
        "avg_income": int(tr.AMT_INCOME_TOTAL.mean()),
        "median_age": round(float(-tr.DAYS_BIRTH.median() / 365.25), 1),
    },
    "model": {"auc": round(float(auc), 4), "ks": round(float(ks), 4), "gini": round(float(2 * auc - 1), 4)},
    "generated_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
}

def seg(field, bins=None, labels=None, top=None, mapping=None):
    s = tr[field].replace(mapping) if mapping else tr[field]
    g = tr.groupby(bins if bins is not None else s, observed=True)["TARGET"].agg(["mean", "count"])
    if bins is not None:
        g.index = labels or [str(i) for i in g.index]
    else:
        g = g.sort_values("count", ascending=False).head(top or 10)
    return {"labels": [str(i) for i in g.index],
            "rate": [round(float(v), 4) for v in g["mean"]],
            "n": [int(v) for v in g["count"]]}

stats["segments"] = {
    "income_band": seg("AMT_INCOME_TOTAL",
        pd.cut(tr.AMT_INCOME_TOTAL, [0, 75e3, 112.5e3, 150e3, 225e3, np.inf],
               labels=["<75k", "75-112k", "112-150k", "150-225k", ">225k"])),
    "age_band": seg("DAYS_BIRTH",
        pd.cut(-tr.DAYS_BIRTH / 365.25, [0, 30, 40, 50, 60, 100],
               labels=["<30", "30-40", "40-50", "50-60", "60+"])),
    "education": seg("NAME_EDUCATION_TYPE", top=6),
    "contract": seg("NAME_CONTRACT_TYPE"),
    "family": seg("NAME_FAMILY_STATUS", top=6),
    "occupation": seg("OCCUPATION_TYPE", top=8),
    "ext1_decile": seg("EXT_SOURCE_1",
        pd.qcut(tr.EXT_SOURCE_1, 10, duplicates="drop"), labels=None, top=10),
}

# decile calibration + cutoff table
q = pd.qcut(score, 10, labels=False, duplicates="drop")
cal = pd.DataFrame({"q": q, "y": y, "s": score}).groupby("q").agg(p=("s", "mean"), r=("y", "mean"), n=("y", "size"))
stats["calibration"] = {"pred": [round(float(v), 4) for v in cal.p], "obs": [round(float(v), 4) for v in cal.r]}
cut_rows = []
for c in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30):
    mask = score <= c
    cut_rows.append({"cutoff": c, "approve": round(float(mask.mean()), 3),
                     "default_among_approved": round(float(y[mask].mean()), 4),
                     "defaults_avoided_pct": round(float(1 - y[mask].sum() / max(y.sum(), 1)), 3)})
stats["cutoffs"] = cut_rows

# top numeric drivers (point-biserial via rank corr, robust to skew)
num = tr.select_dtypes(include=[np.number]).drop(columns=["TARGET", "SK_ID_CURR"]).replace(365243, np.nan)
corr = num.corrwith(pd.Series(y)).abs().sort_values(ascending=False).head(12)
stats["drivers"] = [{"feature": f, "corr": round(float(v), 3)} for f, v in corr.items()]

# ---- PNG 1: score distribution by outcome ----
# cut=0 keeps the density inside the range of the scores, a probability never extends below zero
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=140)
sns.kdeplot(score[y == 0], ax=ax, label="Repaid", color=C_GOOD, fill=True, alpha=.3, cut=0)
sns.kdeplot(score[y == 1], ax=ax, label="Defaulted", color=C_BAD, fill=True, alpha=.3, cut=0)
ax.set(xlabel="Model risk score", ylabel="Density", title="Risk score separation", xlim=(0, None))
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/scores.png"); plt.close(fig)

# ---- PNG 2: ROC ----
fig, ax = plt.subplots(figsize=(4.4, 3.9), dpi=140)
ax.plot(fpr, tpr, color=C_ACC, lw=2, label=f"Model, AUC {auc:.4f}")
ax.plot([0, 1], [0, 1], "--", color="#30363d", label="Random score")
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set(xlabel="False positive rate", ylabel="True positive rate",
       title=f"ROC curve (AUC {auc:.4f})")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/roc.png"); plt.close(fig)

# ---- PNG 3: calibration ----
fig, ax = plt.subplots(figsize=(4.4, 3.9), dpi=140)
ax.plot(cal.p, cal.r, "o-", color=C_GOLD, label="Deciles, observed against predicted")
lim = [0, max(cal.p.max(), cal.r.max()) * 1.1]
ax.plot(lim, lim, "--", color="#30363d", label="Perfect calibration")
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set(xlabel="Predicted default rate", ylabel="Observed default rate", title="Calibration by decile")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/calib.png"); plt.close(fig)

# ---- PNG 4: EXT_SOURCE_1 decile risk ----
# qcut drops the clients with no recorded score, so the title says how much of the book is shown
d = stats["segments"]["ext1_decile"]
covered = sum(d["n"])
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=140)
sns.barplot(x=[f"D{i + 1}" for i in range(len(d["rate"]))], y=d["rate"], ax=ax, color=C_ACC, width=.7)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set(xlabel="External score 1 decile, low to high", ylabel="Default rate",
       title="Default rate by external score 1 decile\n"
             f"{covered:,} clients with a recorded score, {covered / len(tr):.1%} of the portfolio")
fig.tight_layout(); fig.savefig(f"{OUT}/ext1.png"); plt.close(fig)

# ---- PNG 5: segment bars (age x income), one shared axis so the heights compare ----
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=140, sharey=True)
for ax, key, title in [(axes[0], "age_band", "By age band"), (axes[1], "income_band", "By income band")]:
    s = stats["segments"][key]
    sns.barplot(x=s["labels"], y=s["rate"], ax=ax, color=C_ACC, width=.65)
    ax.set(title=title, xlabel="", ylabel="Default rate")
    ax.tick_params(axis="x", rotation=30)
axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
fig.tight_layout(); fig.savefig(f"{OUT}/segments.png"); plt.close(fig)

# ---- PNG 6: drivers, strongest at the top ----
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=140)
dr = stats["drivers"][::-1]
sns.barplot(x=[d["corr"] for d in dr], y=[d["feature"] for d in dr], ax=ax, color=C_GOLD, width=.65)
ax.invert_yaxis()
ax.set(xlabel="Association with default", ylabel="", title="Top risk drivers")
fig.tight_layout(); fig.savefig(f"{OUT}/drivers.png"); plt.close(fig)

json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("assets done:", sorted(os.listdir(OUT)), "| AUC", round(auc, 4), "KS", round(float(ks), 4))
