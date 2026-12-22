# Session Log for 8 November (Waves 29 to 40)

This file records one intensive working session on the competition entry in full detail, covering each experiment's hypothesis, setup, metrics and verdict. The higher-level campaign summary lives in [`CAMPAIGN_LOG.md`](../CAMPAIGN_LOG.md). All numbers below were copied directly from run outputs as the experiments finished.

## Starting State

At the start of the session, the standing entry was `p13_anchor85f10.csv` at 0.77691 public LB (uploaded 31 October). The honest CV baseline stood at 0.77329 on the 13-member 2-fold weight-refit gate with a +0.0002 keep threshold. Every same-centre ticket had been drawing between 0.7767 and 0.7769, while course discussion threads shared ideas from other high-scoring participants covering loan segments, repeat-client aggregates, external-score regression fill, Khiops Selective Naive Bayes, SMOTE and neural-network blends.

Mapping those ideas against my existing pipeline showed that loan segments (+0.0031), repeat-applicant history (+0.0012), transductive external-score regression fill, product-group target encoding and log-odds blending were already built. Two families were genuinely untested (Khiops and SMOTE), and neural networks had not yet been retried on the latest feature frame.

## Waves 29, 29a and 30 (Ranking Objectives, Seed Expansions and Residue Features)

- **XGBoost pairwise ranking** Scored 0.760 solo and -0.00005 on the gate after fixing a first-run group/qid formatting crash in wave 29a (drop).
- **LightGBM LambdaRank** Crashed initially on categorical dtypes in the ranking interface, then scored 0.732 solo and +0.00000 on the gate on rerun (drop).
- **Extra `fold10` seeds (2026 and 2027)** Added +0.00001 on the gate, while a third `fold10` family dropped -0.00308 due to honest-fit instability (drop).
- **Calendar mod-7 residues, quantisation residuals and off-grid segment flags** Against the 0.77102 `fold10` reference, calendar residues scored 0.77093 (-0.00009), quantisation residuals lost -0.00003 and off-grid flags moved +0.00001 (all drop).
- **5x2 half-sample audit (20 halves)** Both `tri30` and `p16` beat `p13` on all 20 halves, while 5x2-robust weight refitting added +0.00000.

## Wave 31 (Khiops Selective Naive Bayes)

Installing Khiops required a micromamba `conda-forge` environment and clearing conflicting `OPAL_PREFIX`, `LD_LIBRARY_PATH` and `OMPI_*` variables so OpenMPI loaded cleanly. I ran pure Selective Naive Bayes (`n_trees=0`) with 5-fold out-of-fold predictions on the `bln` feature frame plus person-key columns.

Khiops scored **0.76325 solo OOF**, well below the standalone keep threshold. In a 63-combination anchor sweep, placing Khiops as a 5% leg on top of the `tri30` structure moved honest CV from 0.77347 to 0.77351 (+0.00004), which I flagged as thin and exposed to selection noise before building `p23_tri30khi05`.

## Waves 32 and 35 (SMOTE, Closed Permanently)

SMOTE hit three crashes in sequence, first from NaN values during nearest-neighbour lookup and then from categorical dtype breakage inside LightGBM after concatenating synthetic rows. Because even a full multi-member SMOTE blend adds at most +0.0003 to +0.0006 and a single member sits below the gate measurement floor, I dropped SMOTE without pursuing further workarounds.

## Identifying the Fold-Budget Gap

Reviewing every member's training recipe exposed a concrete gap in the v13 build. `phone_lgb` (weight 0.215) and `cat_strong` (weight 0.160), which together account for 37.5% of the blend, were the only members still predicting test rows from 5-fold averaged models trained on 80% of the data. Every other member had already been converted to full-data refits, and an earlier fold-to-refit switch between v6 and v8 had added roughly +0.0006 on the public board.

## Waves 33 and 33v2 (Full-Data Refit Swap to 0.77716)

I refit `phone_lgb` across 3 seeds on 100% of the training data (using early-stopping iterations scaled by 1.1x to 1523, 1431 and 1523 trees) and rebuilt the v10 frame to refit `cat_strong` at 1741 trees. Three tickets went to the public board.

- `p22_v13refit` (v13 mix with full-refit vectors) drew **0.77714** against a pre-registered centre of 0.7770.
- `p22_p13refit` (0.85/0.15 anchor with `fold10`) drew **0.77716** against a centre of 0.7771.
- `p23_tri30khi05` (`tri30` plus 5% Khiops leg) drew **0.77676** against a centre of 0.7769.

The refit swap delivered +0.00025 over `p13`, and all three draws landed inside their pre-registered bands.

## Waves 36 and 37 (Seed Completion and `tri30` Refit to 0.77719)

Checking remaining seed variance showed that `cat_strong` was still running on a single seed while other heavy members already ran three seeds. I completed full-data refits for `catA` (seeds 13 and 777 at 1871 and 1325 trees), `catB` (seeds 13 and 777 at 1276 and 1250 trees) and two new `cat_strong` seeds (7 and 2024 at 1820 and 1726 trees).

- `p24_tri30refit` drew **0.77717** (centre 0.7772).
- `p27_tri30refit3` drew **0.77719** (centre 0.7773).
- `p28_eq7tri30refit` drew **0.77708** (centre 0.7770, widest variance band).

All three again landed inside their bands (6 of 6 for the session). Across five structurally distinct refit tickets, public scores spanned only 0.77708 to 0.77719, clustering within roughly plus or minus 0.0001.

## Waves 38 and 39 (Neural Network Re-Test and Audit)

Wave 38 ran a fast single-seed MLP with class weighting, target-encoded columns, batch size 2048 and learning rate `2e-3`. It scored 0.76031 solo (fold validation AUCs 0.761 to 0.770) and -0.00031 on the gate (drop).

Wave 39 tested a stricter 3-seed specification designed to avoid tree-redundant leakage. Target-encoded columns (`pid_prior_rate` and `pid_prior_n`) were dropped, 29 missingness indicators were added for numeric columns with over 1% missing values, categorical features used embeddings of dimension `min(8, card // 2 + 1)`, and the network used GELU 512-256-64 layers with no class weighting, AdamW at `1e-3` with cosine decay, batch size 512 for 15 epochs and a blend weight cap of 0.10.

Seeds scored 0.75642, 0.75597 and 0.75641 for a 3-seed average solo AUC of **0.76144**. The initial capped gate reported 0.77268 (-0.00061). A follow-up audit found that zeroing the NN weight recovered the baseline cleanly, proving the gate machinery was intact, while the -0.00061 dip came from a capped-optimiser local minimum. A clean capped refit gave -0.00005, and an oracle fixed weight of 0.08 gave +0.00008, still below the +0.0002 bar. Uncapped fitting was unusable because coordinate ascent stacked 0.19 to 0.32 weight on the correlated NN column and collapsed honest AUC to 0.76711. I closed the neural network family.

A composite sweep combining `tri30`, a 5% Khiops leg and a 4% NN leg peaked at 0.77353 (+0.00006 over 0.77347), inside sweep noise with a weak parent draw (`p23`), so no ticket was built.

## Wave 40 (Khiops Pairs, Raw-Frame SNB and Gate Audit)

Wave 40 tested the final two unmeasured Khiops variants. Pair construction (`n_pairs=100`) on the `bln` plus person-key frame ran for 405 minutes and scored 0.76304 solo, adding nothing over plain SNB's 0.76325. Pure SNB on the raw 33-column application table plus three credit, annuity and income ratios scored 0.75511 solo.

A post-run audit caught a bug in the wave 31, 35 and 40 gate helper, which had appended raw probability-space predictions to the logit-space OOF cache instead of applying `L(oof)` as waves 21 and 29 had done. That mismatch caused coordinate ascent to assign 0.37 to 0.50 weight to the unscaled column and crash the reported wave 40 gate scores (-0.00993 and -0.02107). Re-evaluating every Khiops candidate in consistent logit space against `tri30` (0.77346) gave +0.00001 for `khiops_pairs`, -0.00001 for `khiops_raw` and +0.00005 for plain SNB. All three remained well below the +0.0002 bar, closing Khiops cleanly. Shipped tickets were unaffected because every ticket builder and anchor sweep used logit space properly.

## Session Draw Ledger

| Ticket | Public Draw | Pre-Registered Centre | In Band |
|---|---|---|---|
| `p22_v13refit` | 0.77714 | 0.7770 | Yes |
| `p22_p13refit` | 0.77716 | 0.7771 | Yes |
| `p23_tri30khi05` | 0.77676 | 0.7769 | Yes |
| `p24_tri30refit` | 0.77717 | 0.7772 | Yes |
| `p25_dualp13refit` | Not drawn | 0.7771 | - |
| `p26_dualtri30refit` | Not drawn | 0.7771 | - |
| `p27_tri30refit3` | 0.77719 | 0.7773 | Yes |
| `p28_eq7tri30refit` | 0.77708 | 0.7770 | Yes |

At session close, `p27_tri30refit3.csv` stood at **0.77719** and was subsequently confirmed as the locked final entry on 9 November 2026.
