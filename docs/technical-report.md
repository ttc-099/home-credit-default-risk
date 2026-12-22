# Credit Default Risk Model Technical Report

**Author** Sheri Anne Chong  
**Repository** `ttc-099/home-credit-default-risk`  
**Competition** GCI World 2026 September (University of Tokyo, Matsuo-Iwasawa Lab)  
**Locked Public ROC-AUC** 0.77719 (`p27_tri30refit3`, 9 November 2026)

## Summary

I built this credit default risk model for the GCI World 2026 competition on the Home Credit dataset, accompanied by a full experiment ledger, a membership-inference privacy audit and an interactive static dashboard. The model is a weighted ensemble of 13 gradient-boosted decision trees trained on the application table and controlled by a strict cross-validation gate that only accepts candidates beating the 0.77329 honest baseline by more than 0.0002 ROC-AUC. Across more than 200 judged experiments, four twin-denoising variants cleared the CV gate (and failed on the public board), one target leak was quarantined, and the final entry locked at 0.77719 public ROC-AUC on 9 November 2026. This report covers the problem setup, related literature, ensemble architecture, honest gate, failed experiment families, refit progression, privacy audit, dashboard and remaining limitations.

## Problem and Scope

The competition required predicting default probabilities for 61,500 loan applications scored by ROC-AUC. The training table contains 171,202 rows and 34 columns (33 features plus the binary default label), with an 8.07 percent default rate. Only the single application table was supplied. Because the original Kaggle 2018 competition also released six auxiliary relational tables [13], and every public solution above 0.79 relies on joining those tables, the achievable ceiling on this single-table subset sits much lower. I set three goals for the project. First, reach the strongest honest score supported by the available columns. Second, keep an auditable ledger of every experiment, including drops and leaks. Third, test whether the trained model leaks training-set membership through its confidence scores.

| Property | Value |
|---|---|
| Training rows | 171,202 |
| Test rows | 61,500 |
| Columns in training table | 34 (33 features plus target) |
| Default rate | 8.07 percent |
| Evaluation metric | ROC-AUC on public leaderboard (no private result recorded) |
| Strongest individual features | External credit scores `EXT_SOURCE_3`, `EXT_SOURCE_2` and `EXT_SOURCE_1` |
| Average credit amount | 599,129 in dataset currency units |
| Median applicant age | 43.2 years |

The three external credit scores dominate every feature importance ranking, with label correlations of 0.178, 0.163 and 0.154. The next strongest raw features, applicant age (0.080) and days employed (0.074), carry less than half that linear signal. The single most valuable engineered feature was not an arithmetic ratio, instead it was a person key built from phone and contact fields that allowed one LightGBM member (`phone_lgb`) to group repeat applications from the same borrower.

## Literature Review

Gradient-boosted decision trees remain the standard baseline for tabular credit scoring. LightGBM [1], XGBoost [2] and CatBoost [3] bring distinct design strengths, namely histogram-based leaf-wise growth, regularised sparse-aware splitting and ordered boosting with native categorical encoding. Lessmann and colleagues benchmarked 41 classifiers across credit scoring datasets and showed that ensemble learners, especially gradient boosting and random forests, outperform individual models [4]. That benchmark motivated committing to a tree-ensemble core before running wide sweeps.

Blending across three boosting libraries follows Dietterich's result that combining diverse, accurate learners improves generalisation over any single model [14]. Diversity in my pool came both from algorithm differences and from members trained with specific feature groups removed so their out-of-fold logits stayed decorrelated. Selecting and weighting members also reflects Kuhn and Johnson's emphasis on representation over learner novelty [15], visible here in how two of thirteen members carry nearly half the final weight.

Two validation hazards shaped the pipeline directly. Kaufman, Rosset and Perlich define data leakage as introducing information unavailable at prediction time, creating deceptively high validation scores [5]. I encountered this exact failure when a `label_spread` feature leaked row labels and hit 1.0000 in the gate. Second, Cawley and Talbot showed that selecting over many candidates using the same validation split introduces optimistic selection bias, which requires nesting selection inside cross-validation [6]. My 2-fold weight-refit gate applies that safeguard by scoring every weight fit strictly on held-out rows.

Even honest cross-validation does not guarantee public leaderboard transfer. Recht and colleagues demonstrated that repeated evaluation against a fixed test set can still overfit subtle quirks [8]. The campaign saw that pattern first-hand when twin score denoising delivered the largest honest CV gain (+0.00118) yet lost ground on the public board. Because credit approval cutoffs rely on well-calibrated probabilities, I followed Niculescu-Mizil and Caruana [7] and tracked decile-level calibration directly in the dashboard.

I also tested two newer tabular approaches and rejected both under the gate. TabPFN is a transformer pre-trained on synthetic tabular tasks that excels on small tables [10], and FLAML performs budgeted AutoML search [11]. At 171,202 rows, TabPFN peaked at 0.7434 solo AUC and FLAML moved the gate by +0.00012, both under the +0.0002 keep bar. For risk drivers on the dashboard, I reported plain correlations rather than SHAP attributions [12] so non-technical reviewers can audit each driver directly. Finally, the privacy audit on the `ml-leaks` branch implements the shadow-model membership-inference attacks of Salem and colleagues [9].

| Research Area | Key Takeaway Applied | Where It Appears |
|---|---|---|
| Boosting libraries [1], [2], [3] and benchmarks [4] | Gradient-boosted trees on tabular credit data | 13-member core blend |
| Ensembles [14] and feature selection [15] | Diverse members with fitted weights, zero weights retained | `v13_weights.json` |
| Data leakage [5] | Treat suspiciously high scores as leaks until disproved | LEAK verdict and wave 43c audit |
| Selection bias [6] | Refit blend weights on held-out folds | 2-fold honest gate |
| Test-set generalisation [8] | Do not equate a CV keep with a public board gain | Twin-denoising post-mortem |
| Probability calibration [7] | Track predicted vs observed rates by decile | Dashboard Model Quality view |
| Membership inference [9] | Evaluate black-box confidence leakage with shadow models | `attack/` on `ml-leaks` branch |

## System Overview

The project consists of four tightly coupled components plus the standalone privacy audit. A fixed 13-member blend serves as the baseline system, a 2-fold gate adjudicates every candidate against it, a structured ledger logs every result wave by wave, and a static dashboard renders those records alongside portfolio analytics.

![System overview showing how candidates pass through the honest gate into the blend, ledger and dashboard alongside the privacy audit](figures/cdrm-overview.png)

| Component | Implementation | Role |
|---|---|---|
| Core blend | 13 tree models combined in logit space, rank-transformed | Competition submission pipeline |
| Honest gate | 2-fold weight refit over the out-of-fold matrix | Sole entry check for new candidates |
| Experiment ledger | `CAMPAIGN_LOG.md`, `docs/session-8nov.md` and `results/*.csv` | Full record of solo AUC, honest AUC, delta and verdict |
| Core package and CI | `src/credit_risk/`, `tests/`, `.github/workflows/ci.yml` | Typed gate, feature, blend and audit modules tested by `ruff`, `pytest` and Playwright |
| Guarded experiment archive | `experiments/waves/*.py` | Archived per-wave scripts that re-asserted baseline 0.77329 before running candidates |
| Portfolio dashboard | Static HTML and JavaScript over `data.json` and `assets/stats.json` | Public analytics interface and development log |
| Privacy audit | `attack/` on the `ml-leaks` branch | Confidence-channel membership-inference test |

## The Ensemble

Every member trains with 5-fold cross-validation and stores out-of-fold predictions in logit space. The 13 members span LightGBM, XGBoost and CatBoost across three seeds per primary family, alongside feature-ablated variants (`nolender` and `noscore`) that reduce correlation across columns of the out-of-fold matrix. Blend weights are fitted on that matrix and test logits are rank-transformed into final probabilities.

Seven of the thirteen members hold non-zero weight in `v13_weights.json`, with two models carrying nearly half of the total weight.

| Member | Family | Fitted Weight |
|---|---|---|
| `tuned_xgb` | Tuned XGBoost | 0.245 |
| `phone_lgb` | LightGBM with phone person key | 0.215 |
| `cat_strong` | Deeper CatBoost | 0.160 |
| `v8_cat` | CatBoost baseline | 0.136 |
| `nolender` | LightGBM without lender columns | 0.104 |
| `noscore` | LightGBM without external credit scores | 0.091 |
| `knn_lgb` | LightGBM with nearest-neighbour features | 0.049 |
| Six remaining members | Various | 0.000 |

Zero-weight members remain in the out-of-fold cache because removing columns alters the matrix used during gate refits. Keeping the 13-column baseline immutable ensured every wave was measured against the exact same yardstick.

## The Honest Gate

No candidate enters the blend on solo validation score alone. The gate appends a candidate's 5-fold out-of-fold logit column to the clean 13-member matrix, splits the rows into two halves, fits blend weights on one half and scores the other, then swaps halves and averages both AUC scores. A KEEP requires beating the 0.77329 baseline by strictly more than 0.0002, and every runner verifies the baseline score at startup before evaluating new runs.

![Honest gate diagram showing the 2-fold weight refit and +0.0002 keep threshold over 0.77329](figures/cdrm-gate.png)

Splitting the weight fit from the scoring fold prevents the optimism caused by tuning blend weights on the same rows used to judge them [6]. The +0.0002 bar was set before the campaign began and never relaxed. When a post-run audit in wave 40 uncovered a probability-vs-logit scaling bug in the temporary helper used during waves 31, 35 and 40, re-evaluating every affected candidate in consistent logit space confirmed that every drop verdict still stood.

The gate also caught two leakage bugs cleanly. First, `label_spread` carried each row's own label into the feature matrix, hit 1.0000 in the gate and was immediately quarantined as LEAK [5]. Second, a late-campaign attempt to impute missing external credit scores hit 1.0000 correlation even after dropping the target column, because the base feature frame already held product features such as `EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3` that allowed exact algebraic inversion whenever the other two scores were non-null.

## Campaign Record

More than 200 candidates were judged between 27 October and 9 November 2026. The dashboard snapshot built on 1 November displays the first 120 runs through wave 19, while `CAMPAIGN_LOG.md` and `docs/session-8nov.md` document waves 20 through 43c in full.

| Experiment Family | Best Measured Result | Verdict |
|---|---|---|
| Alternative learners (kNN, Random Forest, linear, TabPFN, PyTorch MLP, Khiops) | FLAML member at +0.00012 | All below keep bar |
| Feature engineering (crossings, target encoding, K-Means, quantile rebuilds, digit heaping) | Flat | Dropped |
| Hyperparameter search (random search, coordinate descent, FLAML) | Flat | Dropped |
| In-gate calibration (Platt scaling and isotonic regression) | Flat to -0.00022 | Dropped |
| Weighting schemes (NNLS, rank blending, multi-start) | Flat to degenerate | Dropped |
| Stacking (raw-feature restack, random subspaces) | Negative | Dropped |
| Training adjustments (pseudo-labelling, adversarial weights, monotone constraints) | Flat | Dropped |
| Twin score denoising | +0.00118 honest CV | Kept in CV, failed public LB |
| Bagged LightGBM, fold rotation, symbolic regression, SMOTE | Flat or crashed | Dropped |

All four nominal CV keeps were twin score denoising variants. When shipped as `v14_s2` and `v14_s1`, they scored 0.77479 and 0.77641 on the public board, both below the standing `v13` entry at 0.77688 [8]. That failure showed the CV gain came from cancelling out-of-fold variance rather than amplifying borrower signal. Across two independent audits and the full campaign, the honest CV ceiling for these 33 columns sits around 0.7733 to 0.7735, with the highest honest score reaching 0.77347.

## Progression From v13 to the Locked Entry

Transfer from honest CV to the public board averaged about +0.0036 and held within 0.003 across same-family blends. After `p13_anchor85f10` edged `v13` from 0.77688 to 0.77691 on 31 October, the decisive gain came from inspecting the training-data budget rather than adding a new model family. `phone_lgb` (weight 0.215) and `cat_strong` (weight 0.160) were still predicting test rows from 5-fold averaged models trained on 80 percent of rows, while every other member used full-data refits. Refitting both members on 100 percent of the training set pushed `p22_v13refit` to 0.77714 and `p22_p13refit` to 0.77716 on 8 November.

Deepening `cat_strong` from one seed to three full-data refit seeds inside the `tri30` structure produced `p27_tri30refit3`, which locked at **0.77719** on 9 November 2026. Every upload in the final session was pre-registered with an expected centre and prediction band before submission, and all six draws landed inside their bands.

| Ticket | Honest AUC | Spearman Correlation vs v13 | Shipped |
|---|---|---|---|
| `p8_fit11` | 0.77330 | 0.999971 | Yes |
| `p9_eq11` | 0.77333 | 0.999844 | Yes |
| `p10_fit12` | 0.77324 | 0.999968 | Yes |
| `p11_anchor80` | 0.77338 | 0.999994 | Yes |
| `p12_anchor90` | 0.77338 | 0.999980 | Yes |
| `p13_anchor85f10` | 0.77334 | 0.999827 | Yes |
| `p16_catanchor85` | 0.77346 | 0.999710 | Yes |

| Submission | Public Score | Date |
|---|---|---|
| `v13` standing baseline | 0.77688 | Late October |
| `v13` replica restore | 0.77688 | 28 October |
| `v14_s1` twin denoise | 0.77641 | 28 October |
| `v14_s2` twin denoise | 0.77479 | 28 October |
| `p7` v13 and v14 rank mix | 0.77674 | 28 October |
| `p13_anchor85f10` | 0.77691 | 31 October |
| `p16_catanchor85` | 0.77683 | 31 October |
| `p23_tri30khi05` | 0.77676 | 8 November |
| `p22_v13refit` | 0.77714 | 8 November |
| `p22_p13refit` | 0.77716 | 8 November |
| `p24_tri30refit` | 0.77717 | 8 November |
| `p28_eq7tri30refit` | 0.77708 | 8 November |
| `p27_tri30refit3` (locked entry) | 0.77719 | 9 November |

## Techniques Checked From Published Kaggle Solutions

I tested three prominent patterns from the 2018 Kaggle top solutions and closed all three on this single-table dataset. Adversarial validation between train and test scored 0.5404, below the 0.55 action threshold, showing no exploitable shift for sample reweighting. A raw-feature ExtraTrees restack over seven member logits plus log income scored 0.77261 solo and 0.77312 blended, losing to the 0.77337 plain mix because the original Kaggle L3 stack relied on 90 base predictions across seven relational tables. An annuity auxiliary-task residual model reached 0.9283 annuity correlation yet only moved the gate by +0.00001.

## Engineering and Infrastructure Fixes

Four practical defects cost more debugging time than any model change, and each received a permanent fix. First, NumPy 2 integer promotion caused `int8` categorical code sums to overflow silently, so every boundary casts through `int`. Second, `pandas.concat(axis=1)` silently expanded 171k rows to 232k rows when indices disagreed, so every concat slices and asserts shape immediately. Third, temporary directory cleanup removed packages mid-run, leading me to relocate the Python environment inside the workspace. Fourth, TabPFN's quadratic attention requested 7.7 GB on 44k rows, so inference switched to the lean checkpoint in 4,000-row chunks. Wrapping every script from wave 4 onward in a guarded runner template prevented further silent failures.

## Privacy Audit

Because every training row represents a real borrower's loan application, revealing whether a record belonged to the training set is itself a privacy risk. On the `ml-leaks` branch, I implemented the confidence-threshold and shadow-model membership-inference attacks of Salem and colleagues [9] against a single tuned LightGBM member (`lr 0.02`, 31 leaves, `min_child 400`, `colsample 0.15`, `lambda 20`, `max_bin 63`) trained on a 60 percent slice (102,721 rows) and evaluated across 20,000 members versus 20,000 non-members.

| Attack Variant | Shadow AUC | Attack AUC on Target |
|---|---|---|
| Confidence threshold, label-free | 0.5003 | 0.5016 |
| Confidence threshold, labels known | 0.5017 | 0.5065 |
| Attack model, labels known | 0.5017 | 0.5065 |
| Attack model, label-free | 0.4997 | 0.4984 |
| Attack model, label-free, test rows as non-members | Not applicable | 0.4727 |

The target scored 0.75968 ROC-AUC on non-members, confirming it was a realistic member model. Every attack sat at the 0.50 chance baseline, with true positive rate near 0.10 at 10 percent false positive rate. To verify that the harness actually catches leakage when present, I ran an identical positive control against a deliberately overfit twin (255 leaves, `min_child 1`, no regularisation, 1,200 rounds). The overfit model memorised its training slice (1.000 AUC on members) and the shadow attack jumped to **0.647 AUC** (membership advantage 0.254). The heavy regularisation chosen for generalisation also prevented measurable confidence-channel leakage.

## Portfolio Dashboard and Verification

The static dashboard publishes five portfolio views alongside the development log (`index.html` and `hunt.html`), reading `data.json` and `assets/stats.json` at runtime with a vendored copy of Chart.js so charts render cleanly without external CDNs. An Analyst toggle switches wording into plain language and stores the preference in the browser.

![Overview dashboard showing five portfolio cards and score separation between repaid and defaulted clients](screenshots/1-overview.png)

On the Model Quality page, out-of-fold metrics read 0.7734 AUC, 0.5467 Gini and 0.4072 KS. Calibration across score deciles stays within roughly one percentage point of observed default rates from the lowest-risk tenth to the highest-risk tenth [7].

| Decile | Predicted Default Rate | Observed Default Rate |
|---|---|---|
| Lowest scores | 0.0113 | 0.0086 |
| 2 | 0.0193 | 0.0173 |
| 3 | 0.0267 | 0.0252 |
| 4 | 0.0350 | 0.0312 |
| 5 | 0.0450 | 0.0431 |
| 6 | 0.0580 | 0.0616 |
| 7 | 0.0754 | 0.0782 |
| 8 | 0.1009 | 0.1067 |
| 9 | 0.1443 | 0.1529 |
| Highest scores | 0.2700 | 0.2825 |

![Model Quality view displaying out-of-fold metrics, decile calibration and ROC curve](screenshots/2-model-quality.png)

The Segments view breaks default rates down by income, age, education, contract type, family status, occupation and external credit score. Age shows the clearest demographic gradient.

| Age Band | Clients | Default Rate |
|---|---|---|
| Under 30 | 25,125 | 0.1151 |
| 30 to 40 | 45,673 | 0.0957 |
| 40 to 50 | 42,732 | 0.0774 |
| 50 to 60 | 37,981 | 0.0601 |
| Over 60 | 19,691 | 0.0492 |

The Approval Policy view evaluates seven score cutoffs. At a 0.05 cutoff, the model approves 49.4 percent of applicants with a 2.47 percent default rate among approved loans while avoiding 84.9 percent of defaults. At 0.08, approval rises to 67.4 percent with a 3.59 percent default rate among approved loans.

![Development log showing leaderboard draws, honest CV timeline, ticket map and verdict table](screenshots/3-dev-log.png)

A 46-check Playwright test suite (`e2e/`) verifies both desktop (1280 px) and mobile (Pixel 5) layouts directly against `assets/stats.json` and `data.json`, ensuring displayed values never drift from generated data, mobile touch targets meet 44 px minimums, wide tables scroll horizontally without page overflow, and wave summaries never list a leaked run as a wave's best score.

## Limitations

First, the model only has access to the application table, so the 0.7735 honest CV ceiling reflects the available data rather than untapped model complexity. Second, no private leaderboard score is recorded in this repository, so 0.77719 is strictly a public-board result. Third, the dashboard data snapshot stops at wave 19 (1 November 2026) and displays the `p13_anchor85f10` 0.77691 standing card rather than the 9 November lock. Fourth, the privacy audit evaluates a single member model through the confidence channel and does not yet test the full 13-member blend or offline LiRA-style per-row loss attacks.

## References

1. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). LightGBM. A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30, 3146-3154.
2. Chen, T., Guestrin, C. (2016). XGBoost. A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794.
3. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost. Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31, 6638-6648.
4. Lessmann, S., Baesens, B., Seow, H.-V., Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring. An update of research. European Journal of Operational Research, 247(1), 124-136.
5. Kaufman, S., Rosset, S., Perlich, C. (2011). Leakage in data mining. Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 5(4), 1-21.
6. Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11, 2079-2107.
7. Niculescu-Mizil, A., Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 625-632.
8. Recht, B., Roelofs, R., Schmidt, L., Shankar, V. (2019). Do ImageNet classifiers generalize to ImageNet? Proceedings of the 36th International Conference on Machine Learning, 5389-5400.
9. Salem, A., Zhang, Y., Humbert, M., Fritz, M., Backes, M. (2019). ML-Leaks. Model and data independent membership inference attacks and defenses on machine learning models. Proceedings of the Network and Distributed System Security Symposium.
10. Hollmann, N., Muller, S., Purucker, L., Krishnakumar, A., Korfer, M., Hoo, S. B., Schirrmeister, R. T., Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. Nature, 637, 319-326.
11. Wang, C., Wu, Q., Weimer, M., Zhu, E. (2021). FLAML. A fast and lightweight AutoML library. Proceedings of MLSys 2021.
12. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30, 4765-4774.
13. Kaggle (2018). Home Credit Default Risk competition. https://www.kaggle.com/c/home-credit-default-risk.
14. Dietterich, T. G. (2000). Ensemble methods in machine learning. Multiple Classifier Systems, Lecture Notes in Computer Science 1857, 1-15.
15. Kuhn, M., Johnson, K. (2019). Feature Engineering and Selection. A Practical Approach for Predictive Models. Chapman and Hall/CRC.

## Repository Map

| Path | Contents |
|---|---|
| `README.md`, `00-INDEX.md` | Project overview and numbered reading guide |
| `src/credit_risk/`, `tests/`, `pyproject.toml`, `.github/workflows/ci.yml` | Typed Python library, `pytest` unit tests and GitHub Actions CI |
| `docs/technical-report.pdf`, `docs/technical-report.md` | Technical report, figures, diagrams and screenshots |
| `CAMPAIGN_LOG.md`, `docs/session-8nov.md` | Full wave-by-wave ledger and 8 November session record |
| `results/`, `experiments/waves/`, `ship/` | Per-wave verdict CSVs, archived wave scripts and locked submission |
| `baseline/`, `v13_weights.json` | v13 rebuild recipe, replica CSV and fitted blend weights |
| `index.html`, `hunt.html`, `assets/`, `data.json`, `tools/`, `e2e/` | Static dashboard, data builders and Playwright test suite |
| `attack/` on `ml-leaks` | Membership-inference privacy audit and positive control |
