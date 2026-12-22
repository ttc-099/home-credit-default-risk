import { test, expect } from "@playwright/test";
import { ROOT } from "../paths";

// the two data files are a contract between the python build and the two pages.
// a regenerated file that loses a key or changes an array length breaks a page silently,
// so the shape is pinned here without a browser
test("stats.json carries everything the dashboard reads", async ({ request, baseURL }) => {
  const res = await request.get(ROOT + "assets/stats.json");
  expect(res.status()).toBe(200);
  const s = await res.json();
  for (const key of ["clients", "default_rate", "avg_credit", "avg_income", "median_age"]) {
    expect(typeof s.portfolio[key], key).toBe("number");
    expect(Number.isFinite(s.portfolio[key]), key).toBe(true);
  }
  expect(s.portfolio.clients).toBeGreaterThan(0);
  expect(s.portfolio.default_rate).toBeGreaterThan(0);
  expect(s.portfolio.default_rate).toBeLessThan(0.5);
  for (const key of ["auc", "ks", "gini"]) expect(typeof s.model[key], key).toBe("number");
  expect(s.model.auc).toBeGreaterThan(0.5);
  expect(s.model.auc).toBeLessThan(1);
  expect(s.calibration.pred.length).toBe(10);
  expect(s.calibration.obs.length).toBe(10);
  for (const v of [...s.calibration.pred, ...s.calibration.obs]) {
    expect(v).toBeGreaterThanOrEqual(0);
    expect(v).toBeLessThanOrEqual(1);
  }
  // every segment the nav offers must exist. the complete ones partition the portfolio,
  // occupation leaves out clients with no occupation recorded
  const complete = ["age_band", "income_band", "education", "contract", "family"];
  for (const key of [...complete, "occupation"]) {
    const d = s.segments[key];
    expect(d, key).toBeTruthy();
    expect(d.labels.length, key).toBeGreaterThan(1);
    expect(d.rate.length, key).toBe(d.labels.length);
    expect(d.n.length, key).toBe(d.labels.length);
    for (const r of d.rate) expect(r, key).toBeLessThanOrEqual(s.portfolio.default_rate * 5);
    const total = d.n.reduce((a: number, b: number) => a + b, 0);
    expect(total, key).toBeLessThanOrEqual(s.portfolio.clients);
    if (complete.includes(key)) expect(total, key).toBe(s.portfolio.clients);
  }
  expect(s.drivers.length).toBeGreaterThanOrEqual(5);
  for (const d of s.drivers) {
    expect(typeof d.feature).toBe("string");
    expect(typeof d.corr).toBe("number");
  }
  expect(s.cutoffs.length).toBeGreaterThanOrEqual(3);
  for (const c of s.cutoffs) {
    expect(c.approve).toBeGreaterThan(0);
    expect(c.approve).toBeLessThanOrEqual(1);
    expect(c.default_among_approved).toBeGreaterThanOrEqual(0);
    expect(c.defaults_avoided_pct).toBeGreaterThanOrEqual(0);
    expect(c.defaults_avoided_pct).toBeLessThanOrEqual(1);
  }
  // approving fewer people cannot admit a higher share of defaulters
  const byApprove = [...s.cutoffs].sort((a: any, b: any) => a.approve - b.approve);
  for (let i = 1; i < byApprove.length; i++) {
    expect(byApprove[i].default_among_approved).toBeGreaterThanOrEqual(byApprove[i - 1].default_among_approved - 1e-9);
  }
  expect(typeof s.generated_utc).toBe("string");
  expect(s.generated_utc).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC$/);
});

test("data.json carries everything the log reads, and agrees with stats.json on the build time", async ({ request, baseURL }) => {
  const res = await request.get(ROOT + "data.json");
  expect(res.status()).toBe(200);
  const d = await res.json();
  const s = await (await request.get(ROOT + "assets/stats.json")).json();
  for (const key of ["standing_lb", "honest_baseline", "honest_peak", "target_lb", "stretch_lb"]) {
    expect(typeof d.headline[key], key).toBe("number");
  }
  for (const key of ["our_rank", "leaderboard_entries", "days_to_competition_close", "days_to_final_assignment"]) {
    expect(typeof d.headline[key], key).toBe("number");
  }
  expect(d.headline.our_rank).toBeLessThanOrEqual(d.headline.leaderboard_entries);
  expect(d.headline.honest_peak).toBeGreaterThanOrEqual(d.headline.honest_baseline);
  expect(d.headline.stretch_lb).toBeGreaterThanOrEqual(d.headline.target_lb);
  expect(d.experiments.length).toBe(d.n_experiments);
  expect(d.timeline.length).toBe(d.n_experiments);
  expect(d.tickets.length).toBe(d.n_tickets);
  expect(d.lb_draws.length).toBeGreaterThanOrEqual(3);
  const verdicts = d.experiments.map((e: any) => e.verdict);
  expect(verdicts.filter((v: string) => v === "KEEP").length).toBe(d.n_keep);
  expect(verdicts.filter((v: string) => v.toLowerCase() === "drop").length).toBe(d.n_drop);
  // keep, drop, eval, report and leak together account for every run, nothing is left out
  const byVerdict: Record<string, number> = {};
  for (const v of verdicts) byVerdict[v] = (byVerdict[v] || 0) + 1;
  expect(Object.values(byVerdict).reduce((a: number, b: number) => a + b, 0)).toBe(d.n_experiments);
  for (const key of ["KEEP", "drop", "eval", "report", "LEAK"]) {
    if (byVerdict[key]) expect(byVerdict[key]).toBe(verdicts.filter((v: string) => v === key).length);
  }
  // the current best draw is a flag, not a marker hidden in a name string
  const flagged = d.lb_draws.filter((x: any) => x.current_best !== undefined);
  for (const x of flagged) expect(typeof x.current_best, `${x.name} current_best`).toBe("boolean");
  const best = flagged.filter((x: any) => x.current_best === true);
  if (best.length) {
    expect(best).toHaveLength(1);
    expect(best[0].score).toBe(Math.max(...d.lb_draws.map((x: any) => x.score)));
  }
  // the recorded wave best is the top honest score of that wave's rows. when a leak run tops
  // a wave the page shows the best non-leak run instead, which hunt.spec.ts checks
  for (const w of d.waves) {
    const rows = d.experiments.filter((e: any) => e.wave === w.wave);
    expect(rows.length, `${w.wave} rows`).toBe(w.n);
    const top = rows.filter((e: any) => e.honest === w.best);
    expect(top.length, `${w.wave} best`).toBeGreaterThan(0);
    expect(top.map((e: any) => e.name)).toContain(w.best_name);
  }
  for (const e of d.experiments) {
    expect(typeof e.honest).toBe("number");
    expect(e.honest).toBeGreaterThanOrEqual(0.5);
    // a leak experiment scores a perfect 1.0, which is the point of logging it
    expect(e.honest).toBeLessThanOrEqual(1);
    expect(typeof e.name).toBe("string");
    expect(typeof e.verdict).toBe("string");
  }
  expect(d.headline.generated_utc).toBe(s.generated_utc);
});
