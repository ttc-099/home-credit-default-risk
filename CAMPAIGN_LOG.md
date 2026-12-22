# GCI Competition Campaign Log

- **Course** GCI World 2026 September (University of Tokyo, Matsuo-Iwasawa Lab)
- **Competition** Home Credit default prediction scored by ROC-AUC on 171,202 training rows (34 columns) and 61,500 test rows (33 columns)
- **Campaign window** 27 October to 9 November 2026
- **Final locked entry** `p27_tri30refit3` at **0.77719 public LB** (locked 9 November 2026), improving on the earlier standing v13 baseline of 0.77688 (rank 86 of 2,786, top 3.1%)
- **Honest baseline** 0.77329 CV on the 2-fold gate over the 13-member blend, which mapped to 0.77688 public LB (+0.0036 transfer)

## 1. The System Under Improvement

- **Blend** 13 gradient-boosted tree members across LightGBM, XGBoost and CatBoost (three seeds per core family), combined in logit space and rank-transformed before submission.
- **Dominant members** `tuned_xgb` (weight 0.245) and `phone_lgb` (weight 0.215), where `phone_lgb` uses the phone-based person key.
- **Validation gate** Every candidate generates 5-fold out-of-fold predictions that are appended to the clean 13-member logit matrix and judged by a 2-fold weight-refit ROC-AUC. A KEEP requires more than +0.0002 over 0.77329, and every runner re-asserts that baseline before evaluating any candidate.
- **Leaderboard evidence** Early probes established that honest CV to public LB transfer stayed within plus or minus 0.003 for same-family blends.

## 2. Everything Tried (Verdicts Against 0.77329)

### A. New members and model families

| Idea | Result | Verdict |
|---|---|---|
| KNN classifier (k=400) | Solo 0.713, blend +0.000 | drop |
| Random Forest (leaf 20) | Solo 0.757 | drop |
| ElasticNet / Ridge / Lasso members | Solo ~0.766, first misjudged by a logit-scale bug (-0.06), clean rerun -0.00005 | drop |
| Tuned CatBoost (v14) + 6-seed expansion | +0.00003 (noise) | drop |
| DART boosting member | -0.00001 | drop |
| GOSS boosting member | -0.00001 | drop |
| ExtraTrees splits member | -0.00000 | drop |
| Interaction-limited trees (depth 1 and 2) | +0.00000 | drop |
| scikit-learn HistGradientBoosting member | -0.00001 | drop |
| PyTorch MLP with embeddings | +0.00001 after fixing an int8-overflow crash | drop |
| Random-subspace stack (6 models) | -0.00001 | drop |
| Fold-diversity member (10-fold, new seed lineage) | Best quick solo (0.77102) yet blend -0.00012 | drop |
| **FLAML auto-ML member** (7 min per fold auto-search) | **+0.00012**, strongest new-member delta of the campaign | drop (under bar) |
| **TabPFN foundation model** (lean v2 checkpoint, chunked inference, 5k subsample) | Solo 0.7389, blend +0.00001 | drop |
| TabPFN ensemble of two models | Solo 0.7434, blend +0.00001 | drop |
| TabPFN probabilities as a LightGBM feature | -0.00000 | drop |

### B. Feature engineering

| Idea | Result | Verdict |
|---|---|---|
| 11 person-key variants (car, occupation, education, organisation, income and kids combinations) | All between -0.00001 and 0.00000 | drop |
| Recency-weighted person prior | 0.000 | drop |
| Monotone constraints on external credit scores | -0.00001 | drop |
| Target-encoding family (5 smoothed TEs plus interaction) | -0.00002 | drop |
| Quantile rebuilds of external credit scores (p10, p50, p90 plus spreads) | -0.00000 | drop |
| Rounding and digit-heaping flags | -0.00000 | drop |
| Class imbalance tuning (`scale_pos_weight` 3, 5 and natural) | Solo drops to 0.738 at natural weight | drop |
| K-Means cluster features (k=12 and 30) | -0.00001 | drop |
| Pseudo-labelling on confident test rows | -0.00001 | drop |
| Adversarial sample weighting toward the test distribution | -0.00001 (drift AUC only 0.519) | drop |
| Domain features (bureau inquiries, credit-to-goods ratio, income z-scores by occupation and education, EXT trajectories, burden margins) | All between -0.00001 and +0.00001 | drop |
| Exhaustive pairwise crossings of top-20 features (567 built, top-50, top-100 and products-50 bundles tested) | -0.00000 to -0.00001 | drop |
| Symbolic evolution (genetic search, 33 expressions, 4 generations) | Proxy +0.0012, full gate -0.00002 | drop |
| Raw-feature restacking (member predictions plus raw columns) | +0.00000 | drop |

### C. The person-twin front

I measured roughly 2,700 twin pairs inside the training set where income and occupation match far above chance, indicating repeat applications from the same borrower. While twin labels agree 90.6 to 93.5 percent of the time, their predicted risk scores correlate at only 0.31 to 0.37, showing that repeat applications behave as distinct risk events.

- **Label anchoring** Overriding predictions with twin training labels scored -0.0009 to -0.010 in simulation and was dropped immediately.
- **Score denoising** Averaging member scores within twin groups produced **+0.00118 honest CV**, the largest CV jump of the whole campaign, peaking at rate `r=0.5`.
- **Board test `v14_s2`** Shipping 703 test-test pairs plus 1,767 train-twin bridges drew **0.77479 LB (-0.0021)** because out-of-fold and full-refit score scales did not match and full-refit twins already agreed closely.
- **Board test `v14_s1`** A cleaner test-test-only variant drew **0.77641 LB (-0.00047)** and also failed.

The post-mortem showed that the CV gain was out-of-fold noise cancellation rather than real borrower-level signal amplification, so I closed the twin front cleanly.

### D. Blend and optimiser space

| Idea | Result | Verdict |
|---|---|---|
| 24-point coordinate descent over 6 hyperparameter axes | Flat plateau, best +0.00001 | drop |
| 10-point random search (learning rate, leaves, colsample, lambda, bin, subsample) | All within plus or minus 0.00002 | drop |
| Multi-start weight optimiser (20 restarts plus sparsification) | +0.00001 over greedy | drop |
| Extended member pool (33 candidates deduplicated to 20) | -0.00004 | drop |
| Mega-pool (13 core members plus TabPFN and TabPFN feature member) | -0.00004 | drop |
| Platt calibration inside the gate | +0.00000 | drop |
| Isotonic calibration inside the gate | -0.00022 | drop |
| Rank-space blending | -0.00017 | drop |
| NNLS weight fit | 0.500 (degenerate weights) | drop |
| Person-grouped folds member | -0.00000 | drop |
| Segment specialist (62,701 weak-segment rows) and segment interactions | +0.00001 and -0.00000 | drop |

### E. Early leaderboard probes

| Submission | Public LB | Delta vs v13 |
|---|---|---|
| `v13` (standing baseline) | 0.77688 | 0.00000 |
| `p7` (v13 and v14 rank-mix) | 0.77674 | -0.00014 |
| `v14_s1` (twin denoise, clean) | 0.77641 | -0.00047 |
| `v14_s2` (twin denoise, bridged) | 0.77479 | -0.00210 |

Every early deviation from `v13` scored lower on the public board, confirming that the full-fit weights in `v13` generalised well to the public subset.

### F. Leaderboard forensics

Checking 2,812 leaderboard entries showed 21 scores at or above 0.789 forming a sparse leak cluster, including three 1.0 scores and others exceeding the 0.806 original Kaggle winner that relied on seven relational tables. An empty gap between 0.781 and 0.789 separated that cluster from the legitimate mass, where two entries sat at 0.780 and 57 sat between 0.777 and 0.780. Data checks confirmed no ordering leak in `SK_ID_CURR` and only mild external-score drift of about 0.05 standard deviations between train and test (adversarial AUC 0.519).

## 3. Infrastructure Lessons

- **NumPy 2 integer promotion** Adding categorical codes silently overflowed `int8` (`106 + 46 -> -104`), so I cast categorical codes through `int` at every boundary.
- **Silent index alignment in `pd.concat(axis=1)`** Mismatched indices expanded 171k rows into 232k rows without raising an error, so every horizontal concat now slices and asserts row count immediately.
- **Persistent Python environment** Temporary-directory cleanup stripped installed packages mid-run, so I moved the Python environment inside the workspace directory.
- **TabPFN memory spikes** Quadratic attention requested 7.7 GB on 44k rows, so inference switched to the 28 MB lean checkpoint in 4,000-row chunks.
- **Guarded runner template** From wave 4 onward, every runner asserts the 0.77329 baseline first, isolates sections with `try`/`except` blocks and verifies array shapes before writing outputs.

## 4. Wave 20 (31 October) Draw-Probe Tickets

The baseline guard matched 0.77329 exact and every section completed in 11 minutes. Six format-verified tickets (61,500 rows each) were generated for board testing.

| Ticket | Honest CV | Spearman vs v13 |
|---|---|---|
| `p11_anchor80` | 0.77338 | 0.999994 |
| `p12_anchor90` | 0.77338 | 0.999980 |
| `p13_anchor85f10` | 0.77334 | 0.999827 |
| `p9_eq11` | 0.77333 | 0.999844 |
| `p8_fit11` | 0.77330 | 0.999971 |
| `p10_fit12` | 0.77324 | 0.999968 |

`p11` and `p12` reached +0.00009 honest CV, the best shippable honest score up to that point. A 10-fold refit (`fold10`, `best_iter 1206 -> 1386`) was saved for `p13`. Meanwhile, kNN-50 score smoothing of `v13` dropped OOF AUC from 0.77337 to 0.76448 (-0.0089) and was closed without shipping.

## 5. Wave 21 (31 October) Anchor Sweeps and CatBoost Family Expansion

Fast anchor-ratio sweeps (0.60 to 0.95 across three families), meta-gate weight fitting over `[v13, eq11, v14lean, fold10]` (0.77328, collinear) and 3-component 0.1-step mixes all topped out at 0.77338, matching `p11` and `p12`.

Section B expanded the CatBoost family with two fresh configurations (`catA_d6lr03` and `catB_d5lr05`, two seeds each), which became the first new family to move the 13-member gate meaningfully since the mid-campaign waves.

- `catA_d6lr03` solos were 0.77066 (seed 13) and 0.77019 (seed 777), adding +0.00014 on the gate (0.77343).
- `catB_d5lr05` solos were 0.77011 (seed 13) and 0.77032 (seed 777), adding +0.00015 on the gate (0.77344).
- Combining both configs reached +0.00016 (0.77345), and anchoring `0.85 v13 + 0.15 catfam` hit **0.77346 honest CV**, producing ticket `p16_catanchor85` (Spearman 0.999710 vs `v13`) with all four CatBoost full refits completed in 79 minutes.

## 6. Wave 22 (31 October) Bagged 6-Seed LightGBM Family

I built a 6-seed bagged LightGBM family (`lr 0.02`, 31 leaves, subsample 0.7, `min_child 400`, `colsample 0.15`, seeds 31, 181, 331, 481, 631 and 811 on 5-fold `rs42`) to test whether extra LightGBM variance reduction could push past 0.77348. Early launches hit memory limits when unpickling the full 592 MB `feat_cache.pkl` under an 8 GB RAM ceiling, and a wrapper script also deadlocked on a self-matching `pgrep` check.

Extracting just the `bln` feature pair and person-key arrays into a 119 MB float32 cache (`bag22_cache.pkl`), freeing fold matrices with `gc.collect()` after each fold, and caching per-seed OOF vectors resolved the crashes. Seeds 31 and 481 scored 0.76960 and 0.76967 solo, and the bagged family stayed below the 0.77348 ticket threshold.

## 7. Late-October Leaderboard Draw Update

`p16_catanchor85` drew 0.77683 on the public board, and three `p2y` variants drew slightly below `p13_anchor85f10`'s 0.77691. Across nine deviations from `v13`, eight drew below 0.77688 and only `p13` edged past it (+0.00003). The empirical draw centre for 0.7734x honest blends sat near 0.7768 rather than 0.7770, so I paused uploads until I could find a real structural improvement.

## 8. Session of 8 November (Waves 29 to 40)

Full per-wave details are in [`docs/session-8nov.md`](docs/session-8nov.md). Below are the key verdicts and outcomes.

### 5x2 Audit, Ranking Objectives and Residue Features (Waves 29, 29a, 30)

- **5x2 half-sample audit (20 halves)** Both `p16` and `p18_tri30` beat `p13` and `v13` on all 20 halves (mean +0.0001), proving `p13` had simply been a favourable draw rather than the strongest CV structure. Refitting member weights under 5x2 added +0.00000.
- **Wave 29 and 29a** Extra `fold10` seeds (2026 and 2027) added +0.00001 (drop), and a third `fold10` family dropped -0.00308 due to fit instability. Pairwise ranking in XGBoost scored 0.760 solo (-0.00005 gate) and LightGBM LambdaRank scored 0.732 solo (+0.00000 gate), closing the ranking-objective front.
- **Wave 30** Calendar mod-7 residues (-0.00009), quantisation residuals (-0.00003) and off-grid segment flags (+0.00001) all missed the reference `fold10` score of 0.77102 and were dropped.

### Khiops, SMOTE and the Full-Data Refit Swap (Waves 31 to 35)

- **Wave 31 (Khiops Selective Naive Bayes)** Pure SNB (`n_trees=0`) on the `bln` plus person-key frame scored 0.76325 solo. Adding it as a 5% leg on `tri30` nudged honest CV to 0.77351 (+0.00004 over 0.77347), built as `p23_tri30khi05`, which drew low on the public board at 0.77676.
- **Wave 32 and 35 (SMOTE)** Hit repeated crashes from NaN values in neighbour lookup and categorical dtype breakage after synthetic row concatenation, and its expected blend upside sat below the gate noise floor, so I closed SMOTE permanently.
- **Wave 33 and 33v2 (the refit swap to 0.77716)** Auditing the training budget showed that `phone_lgb` (weight 0.215) and `cat_strong` (weight 0.160), together representing 37.5% of the blend, were still using 5-fold averaged test predictions (80% of rows per model) while every other member used full-data refits. Refitting `phone_lgb` across 3 seeds (1523, 1431 and 1523 trees) and `cat_strong` (1741 trees) on 100% of the training data produced `p22_v13refit` (**0.77714 LB**) and `p22_p13refit` (**0.77716 LB**), a clean +0.00025 jump over `p13`.

### Seed Completion and Final Lock at 0.77719 (Waves 36 and 37)

I completed full-data refits for `catA` (1871 and 1325 trees), `catB` (1276 and 1250 trees) and two additional `cat_strong` seeds (1820 and 1726 trees), producing five verified tickets (`p24` through `p28`).

- `p24_tri30refit` drew **0.77717**
- `p27_tri30refit3` (all-refit `tri30` plus 3-seed `cat_strong`) drew **0.77719**
- `p28_eq7tri30refit` drew **0.77708**

All six public draws from the 8 November session landed inside their pre-registered prediction bands, and the five structurally distinct refit tickets clustered tightly between 0.77708 and 0.77719.

### Neural Network Re-Test and Audits (Waves 38, 39 and 40)

- **Wave 38 (fast MLP)** Single seed with class weighting and target-encoded columns scored 0.76031 solo and -0.00031 on the gate (drop).
- **Wave 39 (regularised 3-seed MLP)** Dropped target-encoded columns, added 29 missingness indicators for numeric columns above 1% NA, used learned embeddings plus GELU 512-256-64 layers, AdamW with cosine decay and weight cap 0.10. Seeds scored 0.75642, 0.75597 and 0.75641 (3-seed average 0.76144). A post-verdict audit showed the initial -0.00061 came from a capped-optimiser local minimum, while a clean capped refit gave -0.00005 and an oracle fixed weight of 0.08 gave +0.00008, still below the +0.0002 bar. Uncapped fitting collapsed to 0.76711 due to coordinate-ascent overfitting. Neural networks were closed.
- **Composite sweep (`tri30` + Khiops + NN)** Peaked at 0.77353 (+0.00006 over 0.77347), inside sweep noise with a weak parent draw (`p23`), so no ticket was built.
- **Wave 40 (Khiops pairs and raw frame)** Pair construction (`n_pairs=100`, 405 minutes) scored 0.76304 solo (no improvement over plain SNB's 0.76325), and raw 33-column SNB plus ratios scored 0.75511. A post-run audit caught a bug in the wave 31/35/40 gate helper that appended probability-space predictions to the logit-space OOF cache instead of applying `L(oof)`. Recomputing in consistent logit space against `tri30` (0.77346) gave +0.00001 for `khiops_pairs`, -0.00001 for `khiops_raw` and +0.00005 for plain SNB, all below the bar. None of the shipped tickets or historical waves were affected because ticket assembly and earlier waves applied `L()` properly.

## 9. Lock Confirmation and Final Adjudications (9 November, Waves 41 to 43c)

- **Final lock confirmed** On 9 November 2026, the competition submission page confirmed `p27_tri30refit3` as both the latest and highest-scoring entry at **0.77719 public LB**.
- **Wave 41 (5-seed deepening)** Added seeds 13 and 777 full refits for `phone_lgb` (1426 and 1416 trees) and `tuned_xgb` (1786 and 1772 trees) to build `p29_tri30refit5seed` (Spearman 0.999956 vs `p27`), confirming negligible remaining seed variance.
- **Wave 42 (public-record Kaggle techniques)**
  - Adversarial validation between train and test scored 0.5404, below the 0.55 action threshold, confirming no exploitable distribution shift.
  - Raw-feature restacking with ExtraTrees (`depth=4`, `min_leaf=1000`) over 7 member logits plus log income scored 0.77261 solo and 0.77312 blended against the 0.77337 plain mix (drop).
  - An annuity auxiliary-task residual model reached 0.9283 correlation on annuity prediction, 0.77072 solo AUC and +0.00001 on the gate (drop).
- **Wave 43 and 43c (external-score rebuild probe and algebraic leak)** Deepened `catA` and `catB` to a third seed (`p30_full5seed`, Spearman 0.999926 vs `p27`). Testing a stronger regressor to rebuild missing external scores produced correlation 1.0000 even after dropping the raw target column. The root cause was algebraic because the base frame already holds products such as `EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3`, allowing exact inversion whenever the other two scores are present. Without products, even an ideal imputer can move one 0.16-weight member by roughly +0.0002 solo (+0.00001 on the gate), so the front was closed on arithmetic.
