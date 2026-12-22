import { test, expect, type Page } from "@playwright/test";
import { ROOT } from "../paths";

// the page is only as right as the numbers it prints, so every assertion is computed from
// assets/stats.json at run time, never typed in from memory
const pct = (v: number) => (v * 100).toFixed(2) + "%";
// a rate of zero has no "1 in N" form and the page must say so instead of printing Infinity
const oneIn = (v: number) => (v > 0 ? "1 in " + Math.max(2, Math.round(1 / v)) : "none recorded");
const num = (v: number) => Math.round(v).toLocaleString("en-US");
const gapPoints = (s: any) => Math.ceil(Math.max(...s.calibration.pred.map((p: number, i: number) => Math.abs(s.calibration.obs[i] - p))) * 1000) / 10;
const SEGNAMES: Record<string, string> = {
  age_band: "Age band", income_band: "Income band", education: "Education",
  contract: "Contract type", family: "Family status", occupation: "Occupation",
};
const NAVLBL: Record<string, [string, string]> = {
  ov: ["Overview", "The big picture"], mq: ["Model Quality", "How good is the score?"],
  sg: ["Segments", "Who misses payments more?"], dr: ["Risk Drivers", "What pushes risk up?"],
  ap: ["Approval Policy", "What if we approve only safer applications?"],
};
const NAVKEYS = Object.keys(NAVLBL);

async function stats(baseURL: string) {
  const res = await fetch(new URL(ROOT + "assets/stats.json", baseURL).href);
  expect(res.status).toBe(200);
  return res.json();
}

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
async function cardValue(page: Page, container: string, label: string) {
  const card = page.locator(`${container} .card`, { has: page.locator(".k", { hasText: new RegExp(`^${escapeRe(label)}$`) }) });
  await expect(card).toHaveCount(1);
  return card.locator(".v");
}
async function cardSub(page: Page, container: string, label: string) {
  const card = page.locator(`${container} .card`, { has: page.locator(".k", { hasText: new RegExp(`^${escapeRe(label)}$`) }) });
  await expect(card).toHaveCount(1);
  return card.locator(".s");
}

// WCAG contrast of two rgb() strings, for the two colours the review measured as too faint
function contrast(a: string, b: string) {
  const lum = (c: string) => {
    const [r, g, bl] = c.match(/\d+(\.\d+)?/g)!.slice(0, 3).map(Number).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl;
  };
  const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

test.describe("dashboard, analyst mode", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto(ROOT);
  });

  test("overview cards match the data file, charts load from this site, nothing errors", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    const p = s.portfolio, m = s.model;
    const errors: string[] = [];
    const origins = new Set<string>();
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (msg) => { if (msg.type() === "error") errors.push(msg.text()); });
    page.on("requestfailed", (r) => errors.push(`failed ${r.url()}`));
    page.on("request", (r) => origins.add(new URL(r.url()).origin));
    await page.goto(ROOT);

    await expect(page).toHaveTitle(/Client Default Risk/);
    await expect(page.locator("#cards .card")).toHaveCount(5);
    await expect(await cardValue(page, "#cards", "Clients")).toHaveText(p.clients.toLocaleString("en-US"));
    await expect(await cardValue(page, "#cards", "Observed default rate")).toHaveText(pct(p.default_rate));
    await expect(await cardSub(page, "#cards", "Observed default rate")).toHaveText(`1 in ${(1 / p.default_rate).toFixed(1)} clients`);
    await expect(await cardValue(page, "#cards", "Model AUC")).toHaveText(m.auc.toFixed(4));
    await expect(await cardSub(page, "#cards", "Model AUC")).toHaveText(`Gini ${m.gini.toFixed(3)}, KS ${m.ks.toFixed(3)}`);
    // amounts are not in a known currency, so they carry no dollar sign
    await expect(await cardValue(page, "#cards", "Average loan size")).toHaveText(num(p.avg_credit));
    await expect(await cardSub(page, "#cards", "Average loan size")).toHaveText(`amounts in dataset currency units, mean income ${num(p.avg_income)}`);
    await expect(await cardValue(page, "#cards", "Median age")).toHaveText(`${p.median_age} years`);
    await expect(page.locator("#stamp")).toHaveText("data as of " + s.generated_utc);
    expect(await page.locator("#cards").innerText()).not.toContain("$");

    const chart = page.locator('img.chart[src="assets/scores.png"]');
    await expect(chart).toBeVisible();
    expect(await chart.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBeGreaterThan(100);
    expect(await chart.getAttribute("alt"), "alt describes the chart").toMatch(/repaid/i);
    // everything the page loads comes from the site itself, no CDN
    expect([...origins]).toEqual([new URL(baseURL!).origin]);
    expect(errors).toEqual([]);
  });

  test("gini is twice the auc minus one, and every decile row is predicted against observed", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    expect(Math.abs(s.model.gini - (2 * s.model.auc - 1))).toBeLessThan(0.002);
    await page.locator('#nav button[data-s="mq"]').click();
    await expect(page.locator("#title")).toHaveText("Model Quality");
    await expect(page.locator("#mq")).toHaveClass(/on/);
    await expect(page.locator("#ov")).not.toHaveClass(/on/);
    await expect(page.locator("#mqcards .card")).toHaveCount(3);
    await expect(await cardValue(page, "#mqcards", "AUC (out-of-fold)")).toHaveText(s.model.auc.toFixed(4));
    await expect(await cardValue(page, "#mqcards", "Gini")).toHaveText(s.model.gini.toFixed(3));
    await expect(await cardSub(page, "#mqcards", "Gini")).toHaveText("twice the AUC minus 1");
    await expect(await cardValue(page, "#mqcards", "KS statistic")).toHaveText(s.model.ks.toFixed(3));
    const table = page.locator("#caltab");
    // a table is still a table, scrolling is left to its wrapper
    expect(await table.evaluate((el) => getComputedStyle(el).display)).toBe("table");
    await expect(page.locator("#mq_table .twrap")).toHaveCount(1);
    await expect(table.locator("th")).toHaveText(["Score decile", "Predicted default rate", "Observed default rate", "Observed minus predicted"]);
    const rows = table.locator("tr");
    await expect(rows).toHaveCount(s.calibration.pred.length + 1);
    for (let i = 0; i < s.calibration.pred.length; i++) {
      const cells = rows.nth(i + 1).locator("td");
      await expect(cells.nth(0)).toHaveText(`D${i + 1}`);
      await expect(cells.nth(1)).toHaveText(pct(s.calibration.pred[i]));
      await expect(cells.nth(2)).toHaveText(pct(s.calibration.obs[i]));
      const gap = (s.calibration.obs[i] - s.calibration.pred[i]) * 100;
      await expect(cells.nth(3)).toHaveText(`${gap >= 0 ? "+" : ""}${gap.toFixed(2)}pp`);
    }
    // calibration and discrimination sit in one two-column row of equal panels
    const panels = page.locator("#mq_charts > .panel");
    await expect(panels).toHaveCount(2);
    const widths = await panels.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().width));
    if (test.info().project.name === "desktop") expect(Math.abs(widths[0] - widths[1])).toBeLessThan(2);
    for (const src of ["calib.png", "roc.png"]) {
      const img = page.locator(`img.chart[src="assets/${src}"]`);
      expect(await img.evaluate((el: HTMLImageElement) => el.naturalWidth), src).toBeGreaterThan(100);
    }
  });

  test("every segment button redraws the table with its own rows and the portfolio gap", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    await page.locator('#nav button[data-s="sg"]').click();
    await expect(page.locator("#title")).toHaveText("Segments");
    const buttons = page.locator("#segbtns button");
    await expect(buttons).toHaveCount(Object.keys(SEGNAMES).length);
    await expect(buttons.first()).toHaveAttribute("type", "button");
    for (const [key, name] of Object.entries(SEGNAMES)) {
      const d = s.segments[key];
      expect(d.labels.length, key).toBe(d.rate.length);
      expect(d.labels.length, key).toBe(d.n.length);
      await page.locator(`#segbtns button[data-k="${key}"]`).click();
      await expect(page.locator(`#segbtns button[data-k="${key}"]`)).toHaveClass(/on/);
      await expect(page.locator(`#segbtns button[data-k="${key}"]`)).toHaveAttribute("aria-pressed", "true");
      await expect(page.locator('#segbtns button[aria-pressed="true"]')).toHaveCount(1);
      await expect(page.locator("#segtitle")).toHaveText(name);
      const rows = page.locator("#segtab tr");
      await expect(rows).toHaveCount(d.labels.length + 1);
      for (let i = 0; i < d.labels.length; i++) {
        const cells = rows.nth(i + 1).locator("td");
        await expect(cells.nth(0)).toHaveText(d.labels[i]);
        await expect(cells.nth(1)).toHaveText(pct(d.rate[i]));
        await expect(cells.nth(2)).toHaveText(d.n[i].toLocaleString("en-US"));
        const diff = (d.rate[i] - s.portfolio.default_rate) * 100;
        await expect(cells.nth(3)).toHaveText(`${diff >= 0 ? "+" : ""}${diff.toFixed(1)}pp`);
      }
    }
    const totalClients = s.segments.age_band.n.reduce((a: number, b: number) => a + b, 0);
    expect(totalClients).toBe(s.portfolio.clients);
    // the external score deciles cover only part of the book, and the page says how much
    const covered = s.segments.ext1_decile.n.reduce((a: number, b: number) => a + b, 0);
    await expect(page.locator("#extnote")).toHaveText(
      `${num(covered)} clients have a recorded external score 1, that is ${((covered / s.portfolio.clients) * 100).toFixed(1)}% of the portfolio.`);
  });

  test("the chosen segment survives a mode toggle because the buttons are bound once", async ({ page }) => {
    await page.locator('#nav button[data-s="sg"]').click();
    await page.locator('#segbtns button[data-k="income_band"]').click();
    await expect(page.locator("#segtitle")).toHaveText("Income band");
    await page.locator("#modebtn").click();
    await expect(page.locator("#segtitle")).toHaveText("Income group");
    await page.locator("#modebtn").click();
    await expect(page.locator("#segtitle")).toHaveText("Income band");
    await expect(page.locator('#segbtns button[data-k="income_band"]')).toHaveClass(/on/);
    await expect(page.locator('#segbtns button[data-k="age_band"]')).not.toHaveClass(/on/);
  });

  test("risk drivers are listed strongest first and the table follows the ranking", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    const corrs = s.drivers.map((d: any) => d.corr);
    expect([...corrs].sort((a: number, b: number) => b - a)).toEqual(corrs);
    expect(new Set(s.drivers.map((d: any) => d.feature)).size).toBe(s.drivers.length);
    await page.locator('#nav button[data-s="dr"]').click();
    await expect(page.locator("#title")).toHaveText("Risk Drivers");
    await expect(page.locator("#drtab th")).toHaveText(["#", "Feature", "Association with default"]);
    const rows = page.locator("#drtab tr");
    await expect(rows).toHaveCount(s.drivers.length + 1);
    for (let i = 0; i < s.drivers.length; i++) {
      const cells = rows.nth(i + 1).locator("td");
      await expect(cells.nth(0)).toHaveText(String(i + 1));
      await expect(cells.nth(1)).toHaveText(s.drivers[i].feature);
      await expect(cells.nth(2)).toHaveText(s.drivers[i].corr.toFixed(3));
    }
  });

  test("approval policy shows every cutoff and highlights the one with the fewest defaults among approved", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    const best = s.cutoffs.reduce((a: any, b: any) => (b.default_among_approved < a.default_among_approved ? b : a));
    for (const c of s.cutoffs) {
      expect(c.approve, "approval share").toBeGreaterThan(0);
      expect(c.approve).toBeLessThanOrEqual(1);
      expect(c.default_among_approved).toBeLessThanOrEqual(s.portfolio.default_rate + 1e-9);
    }
    await page.locator('#nav button[data-s="ap"]').click();
    await expect(page.locator("#title")).toHaveText("Approval Policy");
    await expect(page.locator("#apcards .card")).toHaveCount(3);
    await expect(await cardValue(page, "#apcards", "Portfolio baseline")).toHaveText(pct(s.portfolio.default_rate));
    await expect(await cardValue(page, "#apcards", "Tightest cutoff shown")).toHaveText(pct(best.default_among_approved));
    await expect(await cardSub(page, "#apcards", "Tightest cutoff shown")).toHaveText(`approving the ${(best.approve * 100).toFixed(1)}% safest applications`);
    await expect(await cardValue(page, "#apcards", "Defaults avoidable")).toHaveText((best.defaults_avoided_pct * 100).toFixed(0) + "%");
    const rows = page.locator("#cut tr");
    await expect(rows).toHaveCount(s.cutoffs.length + 1);
    await expect(page.locator("#cut tr.hl")).toHaveCount(1);
    await expect(page.locator("#cut tr.hl td").first()).toHaveText(`${(best.cutoff * 100).toFixed(0)}% score`);
    for (let i = 0; i < s.cutoffs.length; i++) {
      const cells = rows.nth(i + 1).locator("td");
      const c = s.cutoffs[i];
      await expect(cells.nth(0)).toHaveText(`${(c.cutoff * 100).toFixed(0)}% score`);
      await expect(cells.nth(1)).toHaveText(`${(c.approve * 100).toFixed(1)}%`);
      await expect(cells.nth(2)).toHaveText(pct(c.default_among_approved));
      await expect(cells.nth(3)).toHaveText(`${(c.defaults_avoided_pct * 100).toFixed(0)}%`);
    }
  });

  test("navigation switches exactly one section on, names it, and puts it in the URL hash", async ({ page }) => {
    await expect(page.locator("#nav button")).toHaveCount(5);
    await expect(page.locator("#nav button.on")).toHaveCount(1);
    await expect(page.locator('#nav button[data-s="ov"]')).toHaveAttribute("aria-current", "page");
    await expect(page.locator("#nav button[aria-current]")).toHaveCount(1);
    for (const key of NAVKEYS) {
      await page.locator(`#nav button[data-s="${key}"]`).click();
      await expect(page.locator(`#nav button[data-s="${key}"]`)).toHaveClass(/on/);
      await expect(page.locator(`#nav button[data-s="${key}"]`)).toHaveAttribute("aria-current", "page");
      await expect(page.locator("#nav button.on")).toHaveCount(1);
      await expect(page.locator("section.on")).toHaveCount(1);
      await expect(page.locator("section.on")).toHaveAttribute("id", key);
      await expect(page.locator("#title")).toHaveText(NAVLBL[key][0]);
      await expect(page).toHaveURL(new RegExp(`#${key}$`));
    }
    // the back button walks the history, and a shared link with a hash opens that section
    await page.goBack();
    await expect(page.locator("section.on")).toHaveAttribute("id", "dr");
    await expect(page.locator("#title")).toHaveText("Risk Drivers");
    await page.goto(ROOT + "#dr");
    await expect(page.locator("section.on")).toHaveAttribute("id", "dr");
    await expect(page.locator("#title")).toHaveText("Risk Drivers");
  });

  test("buttons are typed, keep a visible keyboard focus ring, and the faint colours now pass contrast", async ({ page }) => {
    expect(await page.locator("button:not([type='button'])").count()).toBe(0);
    await expect(page.locator("#modebtn")).toHaveAttribute("aria-pressed", "false");
    await expect(page.locator("#modebtn .knob")).toHaveText("Off");
    await page.keyboard.press("Tab");
    const focused = await page.evaluate(() => {
      const el = document.activeElement as HTMLElement;
      const cs = getComputedStyle(el);
      return { id: el.id || el.dataset.s, style: cs.outlineStyle, width: cs.outlineWidth };
    });
    expect(focused).toEqual({ id: "ov", style: "solid", width: "2px" });
    const colours = await page.evaluate(() => {
      const c = (sel: string, prop: string) => getComputedStyle(document.querySelector(sel)!)[prop as any];
      return {
        sep: c(".nav .sep", "color"), aside: c("aside", "backgroundColor"),
        mode: c("#modebtn", "borderTopColor"), bg: c("body", "backgroundColor"),
        cardLabel: c(".card .k", "color"), panel: c(".card", "backgroundColor"),
      };
    });
    expect(contrast(colours.sep, colours.aside), "nav group label").toBeGreaterThanOrEqual(4.5);
    expect(contrast(colours.mode, colours.bg), "mode button border").toBeGreaterThanOrEqual(3);
    expect(contrast(colours.cardLabel, colours.panel), "card label").toBeGreaterThanOrEqual(4.5);
    await page.locator('#nav button[data-s="sg"]').click();
    const seg = await page.evaluate(() => {
      const c = (sel: string, prop: string) => getComputedStyle(document.querySelector(sel)!)[prop as any];
      return { border: c("#segbtns button", "borderTopColor"), bg: c("body", "backgroundColor") };
    });
    expect(contrast(seg.border, seg.bg), "segment button border").toBeGreaterThanOrEqual(3);
  });

  test("a failed load says so and Try again recovers", async ({ page }) => {
    await page.route("**/assets/stats.json*", (r) => r.fulfill({ status: 500, body: "nope" }));
    await page.goto(ROOT);
    await expect(page.locator("#state.err")).toBeVisible();
    await expect(page.locator("#state.err")).toContainText("The figures could not be loaded, stats.json answered HTTP 500");
    await expect(page.locator("#cards .card")).toHaveCount(0);
    await expect(page.locator("section.on")).toHaveCount(0);
    await page.unroute("**/assets/stats.json*");
    await page.locator("#retry").click();
    await expect(page.locator("#cards .card")).toHaveCount(5);
    await expect(page.locator("#state")).toBeHidden();
    // a dropped connection is handled the same way
    await page.route("**/assets/stats.json*", (r) => r.abort());
    await page.reload();
    await expect(page.locator("#state.err")).toBeVisible();
    await expect(page.locator("#retry")).toBeVisible();
  });
});

test.describe("simple mode", () => {
  test("the toggle swaps every label and explanation, hides the technical charts with a note, keeps the choice across reloads, and swaps back", async ({ page, baseURL }) => {
    const s = await stats(baseURL);
    const aucPct = `${Math.round(s.model.auc * 100)}%`;
    await page.goto(ROOT);
    await expect(page.locator("#knob")).toHaveText("Off");
    await expect(page.locator(".tech:visible")).not.toHaveCount(0);
    await expect(page.locator("#simplenote")).toBeHidden();
    await page.locator("#modebtn").click();
    await expect(page.locator("#knob")).toHaveText("On");
    await expect(page.locator("#modebtn")).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("#subtitle")).toHaveText("A plain-language look at who repays their loans and who does not");
    await expect(page.locator("#title")).toHaveText("The big picture");
    for (const [key, labels] of Object.entries(NAVLBL)) {
      await expect(page.locator(`#nav button[data-s="${key}"]`)).toHaveText(labels[1]);
    }
    await expect(page.locator(".tech:visible")).toHaveCount(0);
    await expect(page.locator("#simplenote")).toBeVisible();
    await expect(page.locator("#simplenote")).toHaveText("Charts are shown with the Simple view switched off.");
    await expect(page.locator("#cards .card")).toHaveCount(5);
    await expect(await cardValue(page, "#cards", "People in this study")).toHaveText(s.portfolio.clients.toLocaleString("en-US"));
    await expect(await cardValue(page, "#cards", "Loans not repaid")).toHaveText(oneIn(s.portfolio.default_rate));
    await expect(await cardSub(page, "#cards", "Loans not repaid")).toHaveText(pct(s.portfolio.default_rate) + " of all loans");
    await expect(await cardValue(page, "#cards", "Score accuracy")).toHaveText(aucPct);
    await expect(await cardValue(page, "#cards", "Typical loan size")).toHaveText(num(s.portfolio.avg_credit));
    await expect(await cardValue(page, "#cards", "Typical borrower")).toHaveText(s.portfolio.median_age + " years old");
    await expect(page.locator("#h_scores")).toHaveText("Higher score, more missed payments");

    await page.locator('#nav button[data-s="mq"]').click();
    await expect(page.locator("#mq_charts")).toBeHidden();
    await expect(page.locator("#mq_table")).toBeHidden();
    await expect(page.locator("#mqplain")).toBeVisible();
    await expect(page.locator("#mqplain")).toContainText(`${Math.round(s.calibration.pred[9] * 100)}%`);
    await expect(page.locator("#mqplain")).toContainText(`${Math.round(s.calibration.obs[9] * 100)}`);
    await expect(page.locator("#mqplain")).toContainText(`within ${gapPoints(s).toFixed(1)} points`);
    // the numbers that matter are not greyed out, and the copy has no em dash
    expect(await page.locator("#mqplain .dim").count()).toBe(0);
    expect(await page.locator("#mqplain").innerText()).not.toContain("—");
    await expect(await cardValue(page, "#mqcards", "Ranking ability")).toHaveText(aucPct);
    await expect(await cardValue(page, "#mqcards", "Prediction honesty")).toHaveText(`${gapPoints(s).toFixed(1)} points`);

    await page.locator('#nav button[data-s="sg"]').click();
    await expect(page.locator('#segbtns button[data-k="age_band"]')).toHaveText("Age group");
    // a zero rate reads as words, never as 1 in Infinity
    for (const [key, d] of Object.entries<any>(s.segments)) {
      if (!SEGNAMES[key]) continue;
      await page.locator(`#segbtns button[data-k="${key}"]`).click();
      const rows = page.locator("#segtab tr");
      for (let i = 0; i < d.labels.length; i++) {
        await expect(rows.nth(i + 1).locator("td").nth(1)).toHaveText(oneIn(d.rate[i]));
      }
    }
    expect(await page.locator("#segtab").innerText()).not.toContain("Infinity");

    await page.locator('#nav button[data-s="dr"]').click();
    const signs = page.locator("#drtab tr td:nth-child(2)");
    await expect(signs).toHaveCount(s.drivers.length);
    // every driver has a plain name, none falls through to a lowercased column name
    for (let i = 0; i < s.drivers.length; i++) {
      const text = await signs.nth(i).innerText();
      expect(text, s.drivers[i].feature).not.toBe(s.drivers[i].feature.replace(/_/g, " ").toLowerCase());
      expect(text, s.drivers[i].feature).not.toContain("_");
    }
    for (const feature of ["REGION_RATING_CLIENT", "FLAG_EMP_PHONE", "AMT_GOODS_PRICE", "DAYS_REGISTRATION"]) {
      expect(s.drivers.map((d: any) => d.feature)).toContain(feature);
      const index = s.drivers.findIndex((d: any) => d.feature === feature);
      expect((await signs.nth(index).innerText())[0]).toMatch(/[A-Z]/);
    }

    await page.reload();
    await expect(page.locator("#knob")).toHaveText("On");
    await page.locator("#modebtn").click();
    await expect(page.locator("#knob")).toHaveText("Off");
    await expect(page.locator("#modebtn")).toHaveAttribute("aria-pressed", "false");
    await expect(page.locator('#nav button[data-s="ov"]')).toHaveText("Overview");
    await expect(page.locator(".tech:visible").first()).toBeVisible();
  });
});

test.describe("layout and copy", () => {
  test("no horizontal overflow on any section, in either mode", async ({ page }) => {
    await page.goto(ROOT);
    for (const key of NAVKEYS) {
      await page.locator(`#nav button[data-s="${key}"]`).click();
      const [scrollW, clientW] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
      expect(scrollW, `section ${key}`).toBeLessThanOrEqual(clientW + 1);
    }
    await page.locator("#modebtn").click();
    for (const key of NAVKEYS) {
      await page.locator(`#nav button[data-s="${key}"]`).click();
      const [scrollW, clientW] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
      expect(scrollW, `simple ${key}`).toBeLessThanOrEqual(clientW + 1);
    }
  });

  test("controls are at least 44px tall on a phone and the footer fits", async ({ page }, testInfo) => {
    test.skip(testInfo.project.name !== "phone", "44px applies to touch layouts");
    await page.goto(ROOT);
    await page.locator('#nav button[data-s="sg"]').click();
    const heights = await page.evaluate(() =>
      [...document.querySelectorAll("#nav button, #modebtn, #segbtns button")].map((el) => el.getBoundingClientRect().height));
    expect(heights.length).toBeGreaterThan(10);
    for (const h of heights) expect(h).toBeGreaterThanOrEqual(44);
    const footer = await page.evaluate(() => {
      const f = document.querySelector("footer")!;
      return { wrap: getComputedStyle(f).flexWrap, right: f.getBoundingClientRect().right, client: document.documentElement.clientWidth };
    });
    expect(footer.wrap).toBe("wrap");
    expect(footer.right).toBeLessThanOrEqual(footer.client + 1);
  });

  test("no middle dots or em dashes in the page copy", async ({ page }) => {
    await page.goto(ROOT);
    await expect(page.locator("#cards .card")).toHaveCount(5);
    const text = await page.evaluate(() => document.body.innerText);
    for (const mark of ["·", "—", "–", ";"]) expect(text).not.toContain(mark);
  });

  test("section fades are removed when the visitor asks for reduced motion", async ({ browser }) => {
    const reduced = await browser.newContext({ reducedMotion: "reduce" });
    const page = await reduced.newPage();
    await page.goto(ROOT);
    await expect(page.locator("#cards .card")).toHaveCount(5);
    await page.locator('#nav button[data-s="mq"]').click();
    expect(await page.locator("#mq").evaluate((el) => getComputedStyle(el).animationName)).toBe("none");
    await reduced.close();
  });
});
