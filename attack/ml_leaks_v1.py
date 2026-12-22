#!/usr/bin/env python3
"""
ml-leaks v1: membership inference against the credit-default gradient-boosting model.

method: Salem, Zhang, Humbert, Fritz, Backes — "ML-Leaks: Model and Data
Independent Membership Inference Attacks and Defenses on Machine Learning
Models" (NDSS 2019), attack 2 (shadow training) + attack 1 (threshold).

threat model: black-box attacker who can query the deployed model for its
predicted default probability, knows the feature space, and has some data
from the same distribution (no access to the model's actual training set).

what v1 covers:
- target: one lightgbm with the repo's own tuned config, trained on a 60%
  slice of the train set. its members and non-members are known, so the
  attack is scored against ground truth.
- shadows: 4 lightgbms on disjoint data slices (same config) provide
  (prediction -> member?) training pairs for the attack classifier.
- attacks: (a) threshold on confidence, (b) logistic attack model using
  true-class confidence (labels known), (c) logistic attack model using
  predicted-class confidence only (labels unknown).

v1 is a single-model target. the full 13-member blend is the next step.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

# ---------------------------------------------------------------- config

# the repo's tuned lightgbm family config (wave22 spec, incl. exp_final's
# categorical smoothing), used for target and shadows alike. using the
# target's own config for shadows is the strongest attacker assumption;
# weaker shadows are a later ablation. categoricals stay as object columns;
# lightgbm handles them natively, exactly like the campaign's own runners.
LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=31,
    subsample=0.7,
    subsample_freq=1,
    min_child_samples=400,
    colsample_bytree=0.15,
    reg_lambda=20.0,
    reg_alpha=0.5,
    min_split_gain=0.0,
    max_bin=63,
    cat_smooth=50,
    min_data_per_group=100,
    n_estimators=6000,
    verbose=-1,
    n_jobs=4,
)


def train_lgb(X, y, seed, valid_frac=0.1):
    """train one lightgbm with early stopping on a stratified slice."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    n_valid = int(len(idx) * valid_frac)
    vi, ti = idx[:n_valid], idx[n_valid:]
    model = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS)
    model.fit(
        X.iloc[ti], y[ti],
        eval_set=[(X.iloc[vi], y[vi])],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    return model


def conf_true(p, y):
    """confidence assigned to the true class (needs the label)."""
    return np.where(y == 1, p, 1.0 - p)


def conf_pred(p):
    """confidence assigned to the predicted class (label-free)."""
    return np.maximum(p, 1.0 - p)


def metrics(y_true, scores):
    """attack metrics: auc, accuracy, tpr at low fpr, membership advantage."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    acc = accuracy_score(y_true, (scores >= 0.5).astype(int))
    # tpr at the lowest threshold meeting the fpr budget
    def tpr_at(fpr_budget):
        ok = fpr <= fpr_budget
        return float(tpr[ok][-1]) if ok.any() else 0.0
    return dict(
        auc=float(roc_auc_score(y_true, scores)),
        acc=float(acc),
        tpr_at_fpr_001=tpr_at(0.01),
        tpr_at_fpr_10=tpr_at(0.10),
        advantage=float(tpr[np.argmin(np.abs(fpr - 0.5))] - fpr[np.argmin(np.abs(fpr - 0.5))]),
        n=int(len(y_true)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/data/workspace/gci-sweep",
                    help="directory holding bag22_cache.pkl and input/train.csv")
    ap.add_argument("--out", default=None, help="results json path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "results", "v1_results.json")

    t0 = time.time()
    rng = np.random.RandomState(args.seed)

    # ---------------------------------------------------------------- data
    # bag22_cache.pkl holds the campaign's lean 115-feature frames, already
    # aligned row-for-row with input/train.csv (171,202) and test.csv (61,500).
    # keep them as dataframes: object columns are categoricals lightgbm uses
    # natively, same as the campaign's own runners.
    with open(os.path.join(args.data_dir, "bag22_cache.pkl"), "rb") as f:
        cache = pickle.load(f)
    Xtr = cache["Xtr"].reset_index(drop=True)
    Xte = cache["Xte"].reset_index(drop=True)

    tr_csv = pd.read_csv(os.path.join(args.data_dir, "input", "train.csv"))
    assert len(tr_csv) == len(Xtr), "train.csv / Xtr row mismatch"
    tcol = [c for c in tr_csv.columns if str(c).lower() == "target"][0]
    y = tr_csv[tcol].values.astype(np.int8)
    print(f"[data] train {Xtr.shape} default rate {y.mean():.5f} | test {Xte.shape}")

    # ---------------------------------------------------------------- splits
    # role of each train row for this run (fixed seed, disjoint):
    #   target_train  60%  -> the target model's members
    #   eval_pool     20%  -> non-members from the train distribution
    #   shadow_pool   20%  -> source of shadow training pairs
    perm = rng.permutation(len(Xtr))
    n1, n2 = int(len(perm) * 0.6), int(len(perm) * 0.2)
    target_idx, eval_idx, shadow_idx = perm[:n1], perm[n1:n1 + n2], perm[n1 + n2:]

    # test rows: extra non-members, disjoint distribution slice
    te_perm = rng.permutation(len(Xte))
    te_shadow_idx, te_eval_idx = te_perm[: len(te_perm) // 2], te_perm[len(te_perm) // 2:]

    # ---------------------------------------------------------------- target
    print("[target] training lightgbm on member slice ...")
    t_target = train_lgb(Xtr.iloc[target_idx], y[target_idx], seed=31)
    print(f"[target] best_iter {t_target.best_iteration_} "
          f"({time.time() - t0:.0f}s elapsed)")

    # target predictions on the rows the attack will be judged on
    n_eval_sample = min(20000, len(eval_idx))
    member_sample = rng.choice(target_idx, size=n_eval_sample, replace=False)
    eval_sample = rng.choice(eval_idx, size=n_eval_sample, replace=False)

    p_member = t_target.predict_proba(Xtr.iloc[member_sample])[:, 1]
    p_nonmember = t_target.predict_proba(Xtr.iloc[eval_sample])[:, 1]
    p_nonmember_test = t_target.predict_proba(Xte.iloc[te_eval_idx])[:, 1]

    # target sanity: auc on its own held-out slice (want ~0.77 like the campaign)
    target_auc = roc_auc_score(y[eval_sample], p_nonmember)
    print(f"[target] auc on non-member slice: {target_auc:.5f}")

    # ---------------------------------------------------------------- shadows
    # 4 shadow models, each with its own members and holdout:
    #   s1: trains on shadow H1, holdout H2     (train distribution)
    #   s2: trains on shadow H2, holdout H1     (train distribution)
    #   s3: trains on test half 1, holdout half 2 (test distribution)
    #   s4: trains on test half 2, holdout half 1 (test distribution)
    h = len(shadow_idx) // 2
    shadow_specs = [
        (shadow_idx[:h], shadow_idx[h:], Xtr, y),
        (shadow_idx[h:], shadow_idx[:h], Xtr, y),
        (te_shadow_idx[: len(te_shadow_idx) // 2], te_shadow_idx[len(te_shadow_idx) // 2:], Xte, None),
        (te_shadow_idx[len(te_shadow_idx) // 2:], te_shadow_idx[: len(te_shadow_idx) // 2], Xte, None),
    ]

    att_p, att_istrue, att_ct, att_cp = [], [], [], []
    for i, (fit_idx, hold_idx, Xmat, ymat) in enumerate(shadow_specs, 1):
        print(f"[shadow {i}] fit {len(fit_idx)} hold {len(hold_idx)} ...")
        ys = ymat[fit_idx] if ymat is not None else None
        if ys is None:
            # test rows carry no labels: pseudo-label from the target model so
            # shadows still learn the task (attacker's stand-in, noted in results)
            ys = (t_target.predict_proba(Xmat.iloc[fit_idx])[:, 1] >= 0.5).astype(np.int8)
        s = train_lgb(Xmat.iloc[fit_idx], ys, seed=100 + i)

        # member rows: what the shadow saw. holdout: what it did not.
        p_in = s.predict_proba(Xmat.iloc[fit_idx])[:, 1]
        p_out = s.predict_proba(Xmat.iloc[hold_idx])[:, 1]
        y_in = ys
        y_out = ymat[hold_idx] if ymat is not None else (
            t_target.predict_proba(Xmat.iloc[hold_idx])[:, 1] >= 0.5).astype(np.int8)

        att_p.append(np.concatenate([p_in, p_out]))
        att_istrue.append(np.concatenate([np.ones(len(p_in)), np.zeros(len(p_out))]))
        att_ct.append(np.concatenate([conf_true(p_in, y_in), conf_true(p_out, y_out)]))
        att_cp.append(np.concatenate([conf_pred(p_in), conf_pred(p_out)]))
        print(f"[shadow {i}] done ({time.time() - t0:.0f}s elapsed)")

    A_p = np.concatenate(att_p); A_y = np.concatenate(att_istrue)
    A_ct = np.concatenate(att_ct).reshape(-1, 1); A_cp = np.concatenate(att_cp).reshape(-1, 1)
    print(f"[attack-train] {len(A_y)} rows, member share {A_y.mean():.3f}")

    # ---------------------------------------------------------------- attacks
    results = dict(
        run="ml-leaks v1",
        target="lightgbm (wave22 config), single model, seed 31",
        target_auc_on_nonmembers=float(target_auc),
        data=dict(train_rows=int(len(Xtr)), test_rows=int(len(Xte)),
                  features=int(Xtr.shape[1]),
                  members=int(len(target_idx)), nonmembers_eval=int(n_eval_sample)),
        seed=args.seed,
        method="Salem et al., ML-Leaks (NDSS 2019): shadow training + threshold",
    )

    # attack 1: threshold on confidence (no learning at all)
    for name, feat in [("threshold_conf_pred", A_cp[:, 0]), ("threshold_conf_true", A_ct[:, 0])]:
        # pick the best threshold on shadow data, then apply it to the target
        fpr, tpr, thr = roc_curve(A_y, feat)
        j = np.argmax(tpr - fpr)
        best_t = thr[j]
        if name == "threshold_conf_pred":
            m_scores = conf_pred(p_member); nm_scores = conf_pred(p_nonmember)
        else:
            m_scores = conf_true(p_member, y[member_sample])
            nm_scores = conf_true(p_nonmember, y[eval_sample])
        yt = np.concatenate([np.ones(len(m_scores)), np.zeros(len(nm_scores))])
        st = np.concatenate([m_scores, nm_scores])
        results[name] = dict(shadow_auc=float(roc_auc_score(A_y, feat)),
                             threshold=float(best_t),
                             **metrics(yt, st))

    def fit_attack(train_X, train_y):
        sc = StandardScaler().fit(train_X)
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(train_X), train_y)
        return sc, lr

    # attack 2: learned attack model, labels known (true-class confidence)
    sc, lr = fit_attack(A_ct, A_y)
    m_ct = conf_true(p_member, y[member_sample]).reshape(-1, 1)
    nm_ct = conf_true(p_nonmember, y[eval_sample]).reshape(-1, 1)
    yt = np.concatenate([np.ones(len(m_ct)), np.zeros(len(nm_ct))])
    st = lr.predict_proba(sc.transform(np.vstack([m_ct, nm_ct])))[:, 1]
    results["attack_model_label_known"] = dict(
        shadow_auc=float(roc_auc_score(A_y, lr.predict_proba(sc.transform(A_ct))[:, 1])),
        **metrics(yt, st))

    # attack 3: learned attack model, label-free (predicted-class confidence)
    sc2, lr2 = fit_attack(A_cp, A_y)
    m_cp = conf_pred(p_member).reshape(-1, 1)
    nm_cp = conf_pred(p_nonmember).reshape(-1, 1)
    yt2 = np.concatenate([np.ones(len(m_cp)), np.zeros(len(nm_cp))])
    st2 = lr2.predict_proba(sc2.transform(np.vstack([m_cp, nm_cp])))[:, 1]
    results["attack_model_label_free"] = dict(
        shadow_auc=float(roc_auc_score(A_y, lr2.predict_proba(sc2.transform(A_cp))[:, 1])),
        **metrics(yt2, st2))

    # label-free attack against test rows as non-members (the deployed setting)
    nm_te = conf_pred(p_nonmember_test).reshape(-1, 1)
    yt3 = np.concatenate([np.ones(len(m_cp)), np.zeros(len(nm_te))])
    st3 = lr2.predict_proba(sc2.transform(np.vstack([m_cp, nm_te])))[:, 1]
    results["attack_model_label_free_vs_test"] = dict(**metrics(yt3, st3))

    # ---------------------------------------------------------------- scores
    # per-row attack scores for the figures (real data, not resampled)
    np.savez(os.path.join(os.path.dirname(out_path), "v1_scores.npz"),
             st_known=st, yt_known=yt, st_free=st2, yt_free=yt2,
             st_test=st3, yt_test=yt3)
    print("[scores] saved attack score arrays for figures")

    # ---------------------------------------------------------------- save
    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"[done] results -> {out_path}")


if __name__ == "__main__":
    main()
