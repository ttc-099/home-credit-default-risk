# Home Credit Default Risk Model

I built this credit default risk model for the GCI World 2026 competition on the Home Credit dataset and packaged the core ensemble, validation gate, leakage detectors, privacy audit and interactive dashboard in one tested repository. The model is a 13-member ensemble of LightGBM, XGBoost and CatBoost gradient-boosted trees trained on the application-table subset of the Kaggle 2018 Home Credit data (171,202 training rows, 34 columns and 61,500 test rows scored by ROC-AUC). Every candidate had to pass a 2-fold out-of-fold validation gate requiring gains above 0.0002 over the 0.77329 honest baseline. My final submission locked at a public ROC-AUC of **0.77719** on 9 November 2026.

Start with [`00-INDEX.md`](00-INDEX.md) for a numbered map of the repository, inspect the typed Python library in [`src/credit_risk/`](src/credit_risk/), or read the [technical report PDF](docs/technical-report.pdf) and its [Markdown source](docs/technical-report.md).

## Quick links

| Resource | Details |
|---|---|
| **Core Python package** | [`src/credit_risk/`](src/credit_risk/) with typed modules for the 2-fold honest gate, feature builders, logit blending, leakage guards and CLI verification |
| **Automated tests and CI** | [`tests/`](tests/) (`pytest`), [`e2e/`](e2e/) (46-check Playwright suite) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) running `ruff`, `pytest` and Playwright |
| **Technical report** | Full writeup in [docs/technical-report.pdf](docs/technical-report.pdf) and [docs/technical-report.md](docs/technical-report.md) covering the data, literature, ensemble, gate, failed experiments, privacy audit and dashboard |
| **Live dashboard** | [ttc-099.github.io/home-credit-default-risk](https://ttc-099.github.io/home-credit-default-risk/) with five portfolio views and a [development log](https://ttc-099.github.io/home-credit-default-risk/hunt.html) |
| **Experiment ledger** | [`CAMPAIGN_LOG.md`](CAMPAIGN_LOG.md) and [`docs/session-8nov.md`](docs/session-8nov.md) recording every wave, hypothesis, score and drop verdict |
| **Privacy audit** | [`attack/README.md`](../../tree/ml-leaks/attack/README.md) on the `ml-leaks` branch implementing confidence and shadow-model membership inference with a positive control |

## Quick start and verification

Every offline check runs without the private Kaggle CSV files.

```bash
# Install the package and dev tools
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Lint, format check, unit tests and shipped-artefact verification
ruff check src tests
ruff format --check src tests
pytest -v
python -m credit_risk verify-repo

# Serve the static dashboard locally and run the 46-check Playwright suite
npm ci
npx playwright install chromium
python3 -m http.server 8000 &
CDRM_BASE_URL="http://127.0.0.1:8000/" npx playwright test
```

![Overview](docs/screenshots/1-overview.png)

The Overview page shows five portfolio cards and the score-separation chart comparing repaid and defaulted clients. The Analyst toggle at the top right switches every page to plain wording and remembers the choice per visitor, while the sidebar moves between Model Quality, Segments, Risk Drivers and Approval Policy.

## Architecture and engineering highlights

- **Honest 2-fold validation gate (`src/credit_risk/gate.py`)** Appends each candidate's out-of-fold logits to the clean 13-member matrix, fits simplex blend weights on one half and scores the held-out half, then swaps halves. Rejects probability-vs-logit scale mismatches structurally, asserts the baseline before scoring, supports capped weight fitting and automatically quarantines `LEAK` runs.
- **Leakage-safe feature builders (`src/credit_risk/features.py`)** Masks the `DAYS_EMPLOYED == 365243` sentinel, builds birth-relative phone person keys with overflow-safe 64-bit integer casting, computes leave-one-out training-fold person priors so rows never see their own label, and enforces index and row-count equality on horizontal joins.
- **Blending and submission verification (`src/credit_risk/blend.py`)** Combines active logit members using fitted weights (`v13_weights.json`), applies percentile rank normalisation and validates every submission CSV for header, 61,500-row count, unique IDs, finite `[0, 1]` bounds and non-degenerate variance.
- **Leakage and data-contract audits (`src/credit_risk/audit.py`)** Encodes both real failure modes encountered in the campaign (univariate target leakage like `label_spread` and algebraic external-score recovery through product features) alongside contract checks shared by `data.json` and `assets/stats.json`.

## Dashboard views

| | |
|---|---|
| ![Model quality](docs/screenshots/2-model-quality.png) **Model quality.** Out-of-fold AUC, Gini and KS, the calibration-by-decile chart with its table, and the ROC curve. | ![Development log](docs/screenshots/3-dev-log.png) **Development log** ([hunt.html](https://ttc-099.github.io/home-credit-default-risk/hunt.html)). Leaderboard draws, the honest-CV timeline against the baseline, the ticket map, wave summaries and the verdict table with its KEEP, drop and LEAK rows. The standing-entry card reads 0.77691 for `p13_anchor85f10` because the dashboard snapshot was generated on 1 November, before the 9 November lock. |

## Repository layout

- `src/credit_risk/` holds the typed, linted Python package (`gate.py`, `features.py`, `blend.py`, `audit.py`, `cli.py`).
- `tests/` holds the `pytest` unit and artefact-contract suite covering synthetic datasets plus the shipped weights, submissions and dashboard JSON.
- `.github/workflows/ci.yml` runs `ruff`, `pytest`, `credit-risk verify-repo` and the Playwright E2E suite on push and pull request.
- `docs/technical-report.pdf` and `docs/technical-report.md` hold the full technical report, supported by `docs/figures/`, `docs/diagrams/` and `docs/screenshots/`.
- `CAMPAIGN_LOG.md`, `docs/session-8nov.md` and `results/` record the full 235-experiment ledger wave by wave.
- `experiments/waves/` archives the 78 historical competition runner scripts behind the ledger.
- `baseline/` and `v13_weights.json` hold the v13 rebuild recipe, replica CSV and fitted blend weights.
- `ship/` holds the final locked submission `p27_tri30refit3.csv`, rank-transformed and verified at 61,500 rows.
- `index.html`, `hunt.html`, `assets/`, `data.json`, `tools/` and `e2e/` hold the static dashboard, its data builders and its 46-check Playwright suite.
- `attack/` on the `ml-leaks` branch holds the membership-inference privacy audit and its positive control.

Competition CSVs stay out of the repository so the dataset is never redistributed, and large caches stay out to keep the repository lightweight. Set `CDRM_WORKSPACE` if you run the archived scripts or asset builders against a local data directory containing `input/`, `feat_cache.pkl`, `oof_cache.json` and `preds/`.

## Tried and dropped

Every family below was tested on the honest gate and came out flat or negative. Each verdict and score is recorded in `CAMPAIGN_LOG.md`.

- Feature engineering including pairwise crossings, domain features, quantile rebuilds, target encoding, K-Means clusters and digit heaping
- Hyperparameter tuning via random search, coordinate descent and FLAML auto-ML
- Calibration inside the gate with Platt scaling and isotonic regression
- Alternative weighting via NNLS, rank-space blending and multi-start optimisation
- Stacking via raw-feature restacking and random subspaces
- Pseudo-labelling, adversarial sample weighting, monotone constraints and `scale_pos_weight`
- Twin label-anchoring, twin score-denoising (kept in CV, negative on the public board) and kNN score smoothing
- TabPFN as a solo member, as a feature generator and as a small ensemble
- Bagged LightGBM families, fold-rotated members, symbolic regression, Khiops Selective Naive Bayes, neural networks and mega-pooling

## Honest limits

The honest cross-validation ceiling for these 33 feature columns sits around 0.7733 to 0.7735. Two independent audits and more than 200 experiments agree on that range, and the highest honest score any blend reached was 0.77347. Public leaderboard scores ran about 0.0036 higher, and transfer held within 0.003 for blends from the same family.

The largest honest CV gain I measured did not transfer to the public board. Twin score denoising added 0.00118 inside the gate, yet shipping it as `v14_s2` and `v14_s1` scored 0.77479 and 0.77641, both below the standing v13 score of 0.77688. All four nominal CV keeps in the ledger were twin-denoise variants and all four failed on the board, so I stopped treating a CV keep as an automatic leaderboard win.

One early keep turned out to be a target leak. The `label_spread` feature leaked each row's own label, scored a perfect 1.0 in the gate and was quarantined under a LEAK verdict. The development log keeps that row at the top of its verdict table so the false keep stays visible.

Because this competition only supplied the application table, the ceiling sits far below the 0.806 Kaggle winning solutions that joined six additional relational tables. Finally, the dashboard data snapshot was generated on 1 November 2026 at wave 19, so its standing card reads 0.77691 for `p13_anchor85f10` rather than the final 0.77719 lock from 9 November, and no private-board score is recorded in the repo.
