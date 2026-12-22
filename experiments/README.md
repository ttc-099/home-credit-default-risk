# Historical Experiment Archive

The `waves/` directory preserves the original 78 wave scripts run during the GCI World 2026 competition between 27 October and 9 November 2026, matching the wave-by-wave verdicts recorded in [`CAMPAIGN_LOG.md`](../CAMPAIGN_LOG.md) and [`results/`](../results/).

For clean, modular, typed and unit-tested implementations of the core modelling architecture, see [`src/credit_risk/`](../src/credit_risk/) and [`tests/`](../tests/).

- `src/credit_risk/gate.py` implements the 2-fold honest validation gate, baseline guard, probability-vs-logit check and capped weight fitting.
- `src/credit_risk/features.py` implements sentinel-safe base and extended feature builders, phone person-key encoding, leave-one-out person priors and index-checked column concatenation.
- `src/credit_risk/blend.py` implements logit blending, percentile rank normalisation and submission format validation.
- `src/credit_risk/audit.py` implements target leakage detection, algebraic external-score recovery checks and dashboard JSON contract audits.
