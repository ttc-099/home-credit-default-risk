#!/usr/bin/env python3
"""
positive control for the ml-leaks v1 attack: prove the pipeline CAN detect
membership leakage when it exists, so the negative result on the regularized
target means "no leakage", not "broken detector".

method: same attack as v1, but the target and shadows are deliberately
overfit (deep trees, no regularization, no early stopping, full fitting).
an overfit model memorizes its training rows, so its confidence on members
should separate from non-members and the attack auc should jump well above
0.5. if it does, the v1 negative result stands as a property of the model,
not of the code.
"""

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_leaks_v1 import conf_true, conf_pred, metrics

# deliberately overfit config: the opposite of the campaign's tuned one
OVERFIT_PARAMS = dict(
    objective="binary",
    learning_rate=0.1,
    num_leaves=255,
    min_child_samples=1,
    colsample_bytree=1.0,
    subsample=1.0,
    subsample_freq=0,
    reg_lambda=0.0,
    reg_alpha=0.0,
    max_bin=255,
    n_estimators=1200,
    verbose=-1,
    n_jobs=4,
)


def fit(X, y, seed):
    m = lgb.LGBMClassifier(random_state=seed, **OVERFIT_PARAMS)
    m.fit(X, y)
    return m


def main():
    data_dir = "/opt/data/workspace/gci-sweep"
    rng = np.random.RandomState(42)
    t0 = time.time()

    # same data, same seed, same split as v1
    with open(os.path.join(data_dir, "bag22_cache.pkl"), "rb") as f:
        cache = pickle.load(f)
    Xtr = cache["Xtr"].reset_index(drop=True)
    Xte = cache["Xte"].reset_index(drop=True)
    tr_csv = pd.read_csv(os.path.join(data_dir, "input", "train.csv"))
    y = tr_csv["TARGET"].values.astype(np.int8)

    perm = rng.permutation(len(Xtr))
    n1, n2 = int(len(perm) * 0.6), int(len(perm) * 0.2)
    target_idx, eval_idx, shadow_idx = perm[:n1], perm[n1:n1 + n2], perm[n1 + n2:]

    # overfit target
    print("[control] training overfit target ...")
    tgt = fit(Xtr.iloc[target_idx], y[target_idx], seed=31)
    p_member = tgt.predict_proba(Xtr.iloc[target_idx])[:, 1]
    train_auc = roc_auc_score(y[target_idx], p_member)
    print(f"[control] target auc on its OWN members: {train_auc:.5f} "
          f"(v1 regularized target scored 0.75968 on non-members)")

    # overfit shadows on disjoint halves (attack training pairs)
    h = len(shadow_idx) // 2
    att_ct, att_y = [], []
    for i, (a, b) in enumerate([(shadow_idx[:h], shadow_idx[h:]),
                                (shadow_idx[h:], shadow_idx[:h])], 1):
        print(f"[control] shadow {i} ...")
        s = fit(Xtr.iloc[a], y[a], seed=200 + i)
        p_in = s.predict_proba(Xtr.iloc[a])[:, 1]
        p_out = s.predict_proba(Xtr.iloc[b])[:, 1]
        att_ct.append(np.concatenate([conf_true(p_in, y[a]), conf_true(p_out, y[b])]))
        att_y.append(np.concatenate([np.ones(len(p_in)), np.zeros(len(p_out))]))
    A = np.concatenate(att_ct).reshape(-1, 1)
    Ay = np.concatenate(att_y)

    # attack model, evaluated on the overfit target
    sc = StandardScaler().fit(A)
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(A), Ay)
    n_eval = 20000
    member_sample = rng.choice(target_idx, size=n_eval, replace=False)
    eval_sample = rng.choice(eval_idx, size=n_eval, replace=False)
    m_ct = conf_true(tgt.predict_proba(Xtr.iloc[member_sample])[:, 1],
                     y[member_sample]).reshape(-1, 1)
    nm_ct = conf_true(tgt.predict_proba(Xtr.iloc[eval_sample])[:, 1],
                      y[eval_sample]).reshape(-1, 1)
    yt = np.concatenate([np.ones(len(m_ct)), np.zeros(len(nm_ct))])
    st = lr.predict_proba(sc.transform(np.vstack([m_ct, nm_ct])))[:, 1]

    results = dict(
        run="ml-leaks v1 positive control",
        target="overfit lightgbm (num_leaves 255, min_child 1, no reg, 1200 iters)",
        target_auc_on_own_members=float(train_auc),
        shadow_auc=float(roc_auc_score(Ay, lr.predict_proba(sc.transform(A))[:, 1])),
        attack_on_overfit_target=metrics(yt, st),
        elapsed_s=round(time.time() - t0, 1),
    )
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", "v1_control_results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # per-row attack scores for the control panel of the figures
    np.savez(os.path.join(os.path.dirname(out), "control_scores.npz"), st=st, yt=yt)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
