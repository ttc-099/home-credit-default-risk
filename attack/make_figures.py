#!/usr/bin/env python3
"""
figures for the membership-inference audit, drawn from the saved score arrays
of the real v1 run and the positive control. white background, no decoration.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

with open(os.path.join(RES, "v1_results.json")) as f:
    v1 = json.load(f)
with open(os.path.join(RES, "v1_control_results.json")) as f:
    ctl = json.load(f)
S1 = np.load(os.path.join(RES, "v1_scores.npz"))
SC = np.load(os.path.join(RES, "control_scores.npz"))

# ------------------------------------------------------------------ figure 1
# attack score distributions: members vs non-members, tuned target vs overfit twin
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

panels = [
    (axes[0], S1["st_known"], S1["yt_known"],
     f"Tuned model (production config)\nattack AUC {v1['attack_model_label_known']['auc']:.3f}"),
    (axes[1], SC["st"], SC["yt"],
     f"Overfit twin (control)\nattack AUC {ctl['attack_on_overfit_target']['auc']:.3f}"),
]

for ax, scores, labels, title in panels:
    scores = np.asarray(scores); labels = np.asarray(labels)
    member = scores[labels == 1]
    nonmember = scores[labels == 0]
    bins = np.linspace(0, 1, 61)
    ax.hist(nonmember, bins=bins, density=True, alpha=0.55, color="#4c72b0", label="non-member")
    ax.hist(member, bins=bins, density=True, alpha=0.55, color="#dd8452", label="member")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("attack model score (higher = more likely a training row)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False)

axes[0].set_ylabel("density")
fig.suptitle("Can the attack tell training rows apart?", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_attack_scores.png"), dpi=160,
            bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ figure 2
# attack auc by variant, against the chance line
variants = [
    ("confidence threshold, label-free", v1["threshold_conf_pred"]["auc"]),
    ("confidence threshold, labels known", v1["threshold_conf_true"]["auc"]),
    ("attack model, labels known", v1["attack_model_label_known"]["auc"]),
    ("attack model, label-free", v1["attack_model_label_free"]["auc"]),
    ("CONTROL: attack on overfit twin", ctl["attack_on_overfit_target"]["auc"]),
]

fig, ax = plt.subplots(figsize=(8.2, 3.8))
names = [v[0] for v in variants]
vals = [v[1] for v in variants]
colors = ["#8fb2d6"] * 4 + ["#d94f45"]
bars = ax.barh(range(len(vals)), vals, color=colors, height=0.62)
ax.set_yticks(range(len(vals)))
ax.set_yticklabels(names, fontsize=10)
ax.axvline(0.5, color="#333333", linestyle="--", linewidth=1.2)
ax.text(0.502, -0.62, "chance (0.50)", fontsize=9, color="#333333")
for i, v in enumerate(vals):
    ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=10)
ax.set_xlim(0, 0.75)
ax.set_xlabel("attack AUC on the target model")
ax.set_title("Attack performance: tuned model vs overfit control", fontsize=12)
ax.grid(axis="x", alpha=0.25)
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_attack_auc.png"), dpi=160,
            bbox_inches="tight", facecolor="white")
plt.close(fig)

print("wrote fig_attack_scores.png and fig_attack_auc.png")
