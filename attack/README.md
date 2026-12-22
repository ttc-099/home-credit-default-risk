# Membership-Inference Audit (ML-Leaks)

This branch runs a standalone privacy audit on the credit-default risk model. It tests whether an external attacker with query-only access to predicted probabilities can tell if a specific loan application was present in the model's training set.

The implementation follows Salem, Zhang, Humbert, Fritz and Backes, *"ML-Leaks, Model and Data Independent Membership Inference Attacks and Defenses on Machine Learning Models"* (NDSS 2019). Both Attack 1 (confidence thresholding) and Attack 2 (shadow-model training) are implemented, alongside a positive control that verifies the harness detects leakage when it is genuinely present.

Membership inference matters for credit scoring because every training row belongs to a real applicant. Learning that a specific record appeared in the training set exposes sensitive financial history even when no raw training data is released.

## Plain-Language Overview

While the `main` branch focuses on predicting loan defaults as accurately as possible, this branch checks whether the trained model accidentally reveals who appeared in its training set. If a model memorises training rows and outputs noticeably sharper confidence on them than on unseen rows, an attacker with black-box query access can run a **membership inference attack**. Standard accuracy and ROC-AUC metrics cannot detect this privacy leak.

The audit runs in four steps.

1. Train surrogate ("shadow") copies of the model on separate data where training membership is known.
2. Compare how each shadow model behaves on rows it trained on ("members") versus rows it never saw ("non-members").
3. Train a lightweight classifier (the "attack model") to distinguish members from non-members using only prediction outputs.
4. Evaluate that attack classifier against the real target model to see whether it performs above random chance (0.50 AUC).

Against the campaign's tuned LightGBM configuration, every attack variant scored near 0.50 AUC, indistinguishable from a coin flip. Running the exact same harness against a deliberately overfit twin scored 0.647 AUC, confirming that the detector catches real memorisation. The heavy regularisation chosen for generalisation also made the model resistant to confidence-channel membership inference.

## Pipeline Overview

![ML-Leaks v1 pipeline](pipeline.png)

*Diagram source is in [`pipeline.mmd`](pipeline.mmd), rendered with a white background for consistent readability across GitHub themes.*

## Threat Model

- The attacker has black-box query access, submitting a feature row and observing the predicted default probability.
- The attacker knows the feature schema and holds auxiliary data from the same distribution, without access to the target's actual training rows.
- The attacker trains shadow models on that auxiliary data and fits an attack classifier on the resulting member versus non-member outputs.

## v1 Experimental Setup

- **Target model** One LightGBM member using the campaign's tuned wave 22 configuration (`lr 0.02`, 31 leaves, `min_child 400`, `colsample 0.15`, `lambda 20`, `max_bin 63`), trained on a 60% member slice (102,721 rows) of the training set.
- **Shadow models** Four LightGBM models using the same configuration on disjoint slices (two from the held-out training split and two from the test split), each supplying member and holdout pairs.
- **Evaluation split** 20,000 target members against 20,000 non-members drawn from the same distribution.
- **Attack variants** Confidence threshold on predicted class, learned attack model with labels known (true-class confidence) and learned attack model without labels.

## v1 Results

The target model achieved 0.75968 solo ROC-AUC on non-members, matching a typical single member from the competition blend.

| Attack Variant | Shadow AUC | Attack AUC on Target |
|---|---|---|
| Threshold, label-free | 0.5003 | 0.5016 |
| Threshold, labels known | 0.5017 | 0.5065 |
| Attack model, labels known | 0.5017 | **0.5065** |
| Attack model, label-free | 0.4997 | 0.4984 |
| Attack model, label-free, test rows as non-members | - | 0.4727 |

Every attack landed on the 0.50 chance line, true positive rate at 10% false positive rate was approximately 0.10, and even the shadow models showed 0.50 separation between their own members and holdout rows. Strong regularisation (`min_child 400`, `lambda 20`, heavy column subsampling and `max_bin 63`) kept member and non-member confidence distributions statistically indistinguishable.

## Positive Control (`attack/positive_control.py`)

A negative privacy finding is only trustworthy if the detector catches leakage when it exists. The positive control reruns the identical shadow attack against an intentionally overfit LightGBM twin (255 leaves, `min_child 1`, no regularisation, 1,200 rounds).

- The overfit target memorised its training slice with 1.000 AUC on its own members.
- The same shadow attack rose to **0.647 AUC**, 0.578 accuracy and 0.254 membership advantage.

This confirms the harness detects memorisation reliably and the v1 negative result comes from the regularised model rather than a broken script.

## Limitations

- The target is a single LightGBM member rather than the full 13-member blend, which still needs its own audit once full-fit member artefacts are persisted.
- Only confidence-channel features were tested, leaving per-row loss and offline LiRA-style attacks (Carlini et al. 2021) for future work.
- Matching the target architecture in the shadow models tests a strong attacker, while mismatched-architecture transfer remains untested.
- Results come from a single split and seed without confidence intervals yet.

## Next Steps

1. Audit the full 13-member ensemble once persisted full-fit member models are available.
2. Add per-row loss features and an offline LiRA-style attack.
3. Measure seed and split variance to report confidence intervals on the headline AUC values.
4. Ablate individual regularisation knobs (`min_child`, `lambda`, `colsample` and `max_bin`) to isolate which parameter drives resistance most strongly.

## Reproduction

```bash
# Requires bag22_cache.pkl and input/train.csv on disk (dataset stays out of git)
python3 attack/ml_leaks_v1.py --data-dir /path/to/data
python3 attack/positive_control.py
```

Outputs are written as JSON to `attack/results/v1_results.json` and `attack/results/v1_control_results.json`. Typical runtime is about 35 seconds for v1 and 2.5 minutes for the positive control on 4 CPU cores.
