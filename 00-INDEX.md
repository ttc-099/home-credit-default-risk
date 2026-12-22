# 00 - Repository Index

Start here. This repository holds my Home Credit default-risk ensemble library, unit and Playwright tests, technical report, experiment ledger from September to November 2026, privacy audit and static portfolio dashboard.

Choose your reading order based on what you want to inspect.

## If you want to review the engineering code and tests

1. Typed core Python package in [`src/credit_risk/`](src/credit_risk/) (`gate.py`, `features.py`, `blend.py`, `audit.py`, `cli.py`).
2. Unit and artefact-contract tests in [`tests/`](tests/) plus CI configuration in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
3. Playwright E2E and data-contract tests in [`e2e/`](e2e/).

## If you want the finished deliverable

1. Technical report in [docs/technical-report.pdf](docs/technical-report.pdf) or [docs/technical-report.md](docs/technical-report.md).
2. Live dashboard at [ttc-099.github.io/home-credit-default-risk](https://ttc-099.github.io/home-credit-default-risk/).

## If you want the experiment history

1. [`CAMPAIGN_LOG.md`](CAMPAIGN_LOG.md) for the full wave-by-wave ledger across roughly 235 judged experiments, plus [`docs/session-8nov.md`](docs/session-8nov.md) for detailed notes on waves 29 to 40.
2. [`results/`](results/) for per-wave verdict CSV files.
3. [`experiments/waves/`](experiments/waves/) for the archived historical runner scripts.
4. [`baseline/`](baseline/) and [`v13_weights.json`](v13_weights.json) for the v13 rebuild recipe and fitted weights.
5. [`ship/`](ship/) for the final locked submission `p27_tri30refit3.csv`.

## If you want the privacy audit

- `attack/README.md` on the `ml-leaks` branch covers the membership-inference audit, positive control and results.

## Numbered map

| # | Area | Location | Description |
|---|---|---|---|
| 00 | Index | `00-INDEX.md` | This file |
| 01 | Core library and CI | `src/credit_risk/`, `tests/`, `pyproject.toml`, `.github/workflows/ci.yml` | Typed ensemble, gate, feature and audit package with automated checks |
| 02 | Technical report | `docs/technical-report.pdf`, `docs/technical-report.md` | Full project writeup, literature review, figures and screenshots |
| 03 | Experiment ledger | `CAMPAIGN_LOG.md`, `docs/session-8nov.md`, `results/`, `experiments/waves/`, `baseline/`, `ship/` | 235-experiment ledger, archived wave scripts, baseline replica and locked submission |
| 04 | Privacy audit | `attack/` (`ml-leaks` branch) | Membership-inference harness, positive control and writeup |
| 05 | Dashboard | `index.html`, `hunt.html`, `assets/`, `data.json`, `tools/`, `e2e/` | Static portfolio analytics site, data builders and 46-check Playwright suite |

## One-paragraph summary

The model is a 13-member blend of LightGBM, XGBoost, CatBoost and kNN-feature trees built over engineered application-table features and a phone-based person key, with blend weights fitted in logit space and outputs rank-transformed for submission. The final locked public leaderboard score is **0.77719** (`p27_tri30refit3`, 9 November 2026), built on an honest 2-fold cross-validation baseline of 0.77329 with a strict +0.0002 keep threshold for any new member.

## Conventions

- Numbers in the ledger are honest-gate CV scores unless explicitly labelled `LB` for public leaderboard draws.
- Random seeds are fixed across all code, and submission files are verified at 61,500 rows.
- Competition data stays out of the repository and must not be redistributed.
