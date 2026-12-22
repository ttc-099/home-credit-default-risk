# Dashboard Tests

Playwright reads the published site the way a visitor does and checks every number on both pages against the JSON files the pages are built from. Nothing is typed in from memory, so a regenerated `assets/stats.json` or `data.json` that drifts from the pages fails here first.

## Run

```bash
npm install
npx playwright install chromium
python3 -m http.server 8000 &
CDRM_BASE_URL="http://127.0.0.1:8000/" npx playwright test
```

Without `CDRM_BASE_URL`, the suite targets `https://ttc-099.github.io/home-credit-default-risk/`.

## What is covered

- `dashboard.spec.ts` checks overview cards, model quality cards and the ten decile rows of the calibration table with a real `table` display inside its scroll wrapper, every segment button against its own rows and the portfolio gap plus the external-score coverage note, segment persistence across a mode toggle, the ranked driver table, every cutoff row with the highlighted best one, section switching with the URL hash and back button, keyboard focus rings and contrast, the simple mode toggle and persistence across reload, failed load retry behaviour, 44 px touch targets on mobile, horizontal overflow on every section in both modes, and reduced motion.
- `hunt.spec.ts` checks the seven headline cards with the full verdict breakdown, the wave table (summing to the experiment count and never naming a leak run as a wave best), the top 25 experiments with full names, deltas, verdicts and notes, leak row markings, the three Chart.js charts through dataset shapes, axis bounds and accessible labels, zero external CDN requests, failed load retry behaviour, the Chart.js fallback, console errors, and overflow.
- `data.spec.ts` checks the shape and internal consistency of `assets/stats.json` and `data.json`, including monotone default rates as approval tightens, complete verdict accounting, the `current_best` flag, wave bests matching actual rows, and matching build timestamps.

Two Playwright projects run (`desktop` at 1280 px and `phone` using Pixel 5 metrics). The 44 px touch-target check runs on `phone` and skips on `desktop`.
