import { test, expect, type Page } from "@playwright/test";
import { ROOT } from "../paths";

// the development log reads data.json. every number and row on the page is checked
// against that file, and the three Chart.js charts against their datasets
async function data(baseURL: string) {
  const res = await fetch(new URL(ROOT + "data.json", baseURL).href);
  expect(res.status).toBe(200);
  return res.json();
}
const isLeak = (e: any) => String(e.verdict || "").toUpperCase() === "LEAK";
const cleanName = (n: string) => n.replace(/\s*<--\s*CURRENT BEST\s*$/i, "");

test.describe("model-development log", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto(ROOT + "hunt.html");
  });

  test("headline cards, wave table and experiment table match data.json", async ({ page, baseURL }) => {
    const d = await data(baseURL);
    const h = d.headline;
    await expect(page).toHaveTitle("Model Development Log");
    await expect(page.locator("#cards .card")).toHaveCount(7);
    const card = (label: string) => page.locator("#cards .card", { has: page.locator(".k", { hasText: new RegExp(`^${label}$`) }) });
    await expect(card("Standing entry").locator(".v")).toHaveText(h.standing_lb.toFixed(5));
    await expect(card("Standing entry").locator(".s")).toHaveText(`${h.standing_entry}, rank ${h.our_rank} of ${h.leaderboard_entries} on the public board`);
    await expect(card("Honest CV peak").locator(".v")).toHaveText(h.honest_peak.toFixed(5));
    await expect(card("Honest CV peak").locator(".s")).toHaveText(`best staged blend ${h.honest_peak_ticket}, baseline ${h.honest_baseline.toFixed(5)}`);
    await expect(card("Target and stretch").locator(".v")).toHaveText(`${h.target_lb.toFixed(4)} / ${h.stretch_lb.toFixed(4)}`);
    // every run is accounted for, the breakdown adds up to the count on the card
    await expect(card("Judged experiments").locator(".v")).toHaveText(String(d.experiments.length));
    const counts: Record<string, number> = {};
    for (const e of d.experiments) counts[e.verdict] = (counts[e.verdict] || 0) + 1;
    const parts = ["KEEP", "drop", "eval", "report", "LEAK"].filter((v) => counts[v]).map((v) => `${counts[v]} ${v === "KEEP" ? "keep" : v.toLowerCase()}`);
    expect(parts.reduce((a, p) => a + Number(p.split(" ")[0]), 0)).toBe(d.experiments.length);
    await expect(card("Judged experiments").locator(".s")).toHaveText(parts.join(", "));
    await expect(card("Staged blends").locator(".v")).toHaveText(String(d.tickets.length));
    await expect(card("Days to competition close").locator(".v")).toHaveText(String(h.days_to_competition_close));
    await expect(card("Days to competition close").locator(".s")).toContainText("counted from the snapshot");
    await expect(card("Days to final assignment").locator(".v")).toHaveText(String(h.days_to_final_assignment));
    // the page says when the data was frozen and that it does not refresh itself
    await expect(page.locator("#subtitle")).toContainText(`Snapshot generated ${h.generated_utc}`);
    await expect(page.locator("#subtitle")).toContainText("It does not update by itself.");
    await expect(page.locator("#subtitle")).toContainText(`covering ${d.waves[0].wave} to ${d.waves[d.waves.length - 1].wave}`);

    // a leak run is never the best score of its wave, the best comes from the other rows
    const best: Record<string, any> = {};
    for (const e of d.experiments) {
      if (isLeak(e)) continue;
      if (!best[e.wave] || e.honest > best[e.wave].honest) best[e.wave] = e;
    }
    const waves = page.locator("#wv tr");
    await expect(waves).toHaveCount(d.waves.length + 1);
    for (let i = 0; i < d.waves.length; i++) {
      const w = d.waves[i];
      const cells = waves.nth(i + 1).locator("td");
      await expect(cells.nth(0)).toHaveText(String(w.wave));
      await expect(cells.nth(1)).toHaveText(String(w.n));
      await expect(cells.nth(2)).toHaveText(best[w.wave] ? best[w.wave].honest.toFixed(5) : "");
      await expect(cells.nth(3)).toHaveText(best[w.wave] ? best[w.wave].name : "");
    }
    expect(d.waves.reduce((a: number, w: any) => a + w.n, 0)).toBe(d.n_experiments);

    const top = page.locator("#top tr");
    const shown = Math.min(25, d.experiments.length);
    await expect(top).toHaveCount(shown + 1);
    for (let i = 0; i < shown; i++) {
      const e = d.experiments[i];
      const cells = top.nth(i + 1).locator("td");
      await expect(cells.nth(0)).toHaveText(String(e.wave));
      // names and notes are shown whole, not cut to a fixed width
      await expect(cells.nth(1)).toHaveText(e.name);
      await expect(cells.nth(2)).toHaveText(e.honest.toFixed(5));
      await expect(cells.nth(3)).toHaveText(`${e.delta >= 0 ? "+" : ""}${(e.delta ?? 0).toFixed(5)}`);
      await expect(cells.nth(4)).toHaveText(e.verdict);
      await expect(cells.nth(5)).toHaveText(e.note ?? "");
    }
    // leak rows are marked and never shown as a gain
    const leaks = d.experiments.filter(isLeak);
    await expect(page.locator("#top tr.leak")).toHaveCount(Math.min(leaks.length, shown));
    for (let i = 0; i < shown; i++) {
      const e = d.experiments[i];
      const row = top.nth(i + 1);
      if (isLeak(e)) {
        await expect(row).toHaveClass(/leak/);
        await expect(row.locator("td.delta")).not.toHaveClass(/up/);
      } else {
        await expect(row).not.toHaveClass(/leak/);
      }
    }
    await expect(page.locator("#topnote")).toContainText(`Shows ${shown} of ${d.experiments.length} experiments`);
    if (leaks.length) await expect(page.locator("#topnote")).toContainText("Rows marked LEAK scored through target leakage");
    await expect(page.locator("#stamp")).toContainText(h.generated_utc);
    await expect(page.locator("#stamp")).toContainText("Snapshot generated");
  });

  test("the three charts are drawn from the same data with bounds that fit it", async ({ page, baseURL }) => {
    const d = await data(baseURL);
    const h = d.headline;
    await expect(page.locator('script[src="assets/chart.umd.min.js"]')).toHaveCount(1);
    await expect(page.locator("canvas#lb")).toBeVisible();
    await expect(page.locator("canvas#tl")).toBeVisible();
    await expect(page.locator("canvas#tk")).toBeVisible();
    for (const id of ["lb", "tl", "tk"]) {
      await expect(page.locator(`canvas#${id}`)).toHaveAttribute("role", "img");
      expect((await page.locator(`canvas#${id}`).getAttribute("aria-label"))!.length).toBeGreaterThan(20);
    }
    await page.waitForFunction(() => (window as any).Chart && (window as any).Chart.getChart("lb") && (window as any).Chart.getChart("tl") && (window as any).Chart.getChart("tk"));
    const shapes = await page.evaluate(() => {
      const g = (id: string) => (window as any).Chart.getChart(id);
      const lb = g("lb"), tl = g("tl"), tk = g("tk");
      const tipTitle = tl.options.plugins.tooltip.callbacks.title;
      const keep = tl.data.datasets[1].data;
      return {
        lbType: lb.config.type, lbAxis: lb.options.indexAxis, lbAnimation: lb.options.animation,
        lbLabels: lb.data.labels as string[], lbColors: lb.data.datasets[0].backgroundColor as string[],
        lbX: [lb.scales.x.min, lb.scales.x.max], lbXTitle: lb.scales.x.options.title,
        tl: tl.data.datasets.map((s: any) => s.data.length), tlY: [tl.scales.y.min, tl.scales.y.max],
        tlKeep: keep, tlPeak: tl.data.datasets[3].data[0].y, tlTitles: [tl.scales.x.options.title, tl.scales.y.options.title],
        tlTip: tipTitle([{ raw: keep[0] }]), tlVerdicts: [...new Set(tl.data.datasets.slice(0, 2).flatMap((s: any) => s.data.map((p: any) => p.verdict)))],
        tk: tk.data.datasets.map((s: any) => s.data.length), tkX: [tk.scales.x.min, tk.scales.x.max],
        tkTitles: [tk.scales.x.options.title, tk.scales.y.options.title],
      };
    });
    expect(shapes.lbType).toBe("bar");
    expect(shapes.lbAxis).toBe("y");
    expect(shapes.lbAnimation).toBe(false);
    // every draw has its own full label, the two v13 entries included
    expect(shapes.lbLabels).toEqual(d.lb_draws.map((x: any) => cleanName(x.name)));
    expect(new Set(shapes.lbLabels).size).toBe(d.lb_draws.length);
    expect(shapes.lbX[0]).toBeLessThan(Math.min(...d.lb_draws.map((x: any) => x.score)));
    expect(shapes.lbX[1]).toBeGreaterThan(Math.max(...d.lb_draws.map((x: any) => x.score)));
    expect(shapes.lbXTitle.display).toBe(true);
    const bestIndex = d.lb_draws.findIndex((x: any) => x.current_best === true || /CURRENT BEST/i.test(x.name));
    expect(shapes.lbColors[bestIndex]).toBe("#d29922");
    expect(shapes.lbColors.filter((c: string) => c === "#d29922")).toHaveLength(1);

    const keeps = d.timeline.filter((x: any) => x.verdict === "KEEP");
    const nonKeep = d.timeline.filter((x: any) => x.verdict !== "KEEP" && !isLeak(x));
    expect(shapes.tl[1]).toBe(keeps.length);
    expect(shapes.tl.slice(2)).toEqual([2, 2]);
    expect(shapes.tl[0]).toBeLessThanOrEqual(nonKeep.length);
    // every keep point sits inside the axis and carries its own wave and name
    const keepYs = keeps.map((x: any) => x.honest);
    expect(shapes.tlY[0]).toBeLessThan(Math.min(...keepYs));
    expect(shapes.tlY[1]).toBeGreaterThan(Math.max(...keepYs));
    expect(shapes.tlY[0]).toBeLessThan(h.honest_baseline);
    expect(shapes.tlPeak).toBe(h.honest_peak);
    expect(shapes.tlTitles.map((t: any) => t.display && t.text)).toEqual(["Experiment, in run order", "Honest CV ROC-AUC"]);
    expect(shapes.tlKeep).toHaveLength(keeps.length);
    for (const p of shapes.tlKeep) {
      const row = d.timeline.find((x: any) => x.i === p.x);
      expect([p.wave, p.name, p.verdict, p.y]).toEqual([row.wave, row.name, row.verdict, row.honest]);
    }
    // the tooltip reads the hovered point, not the unfiltered row at that index
    expect(shapes.tlTip).toBe(`${keeps[0].wave} ${keeps[0].name}`);
    expect(shapes.tlVerdicts).not.toContain("LEAK");
    for (const v of shapes.tlVerdicts) expect([...new Set(nonKeep.map((x: any) => x.verdict)), "KEEP"]).toContain(v);
    await expect(page.locator("#tlnote")).toContainText(`${keeps.length} keep runs, all inside the band`);
    await expect(page.locator("#tlnote")).toContainText("leak run");
    await expect(page.locator("#tlnote")).toContainText("fall outside this axis");

    const tickets = d.tickets.filter((x: any) => x.sp_v13);
    expect(shapes.tk).toEqual([tickets.length, 2]);
    expect(shapes.tkX[0]).toBeLessThan(Math.min(...tickets.map((x: any) => x.sp_v13)));
    expect(shapes.tkX[1]).toBeGreaterThan(Math.max(...tickets.map((x: any) => x.sp_v13)));
    expect(shapes.tkTitles.map((t: any) => t.display && t.text)).toEqual(["Spearman correlation with the v13 entry", "Honest CV ROC-AUC"]);
    // a canvas with only its background has a tiny png. a drawn chart is far bigger
    const drawn = await page.evaluate(() => ["lb", "tl", "tk"].map((id) => (document.getElementById(id) as HTMLCanvasElement).toDataURL().length));
    for (const size of drawn) expect(size).toBeGreaterThan(5000);
  });

  test("the way back to the dashboard is at the top and works, and the page loads without errors", async ({ page }) => {
    const errors: string[] = [];
    const origins = new Set<string>();
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    page.on("requestfailed", (r) => errors.push(`failed ${r.url()}`));
    page.on("request", (r) => origins.add(new URL(r.url()).origin));
    await page.goto(ROOT + "hunt.html");
    const back = page.locator("a[href='index.html']").first();
    await expect(back).toHaveText("Back to portfolio analytics");
    const box = (await back.boundingBox())!;
    expect(box.y).toBeLessThan(100);
    expect(box.height).toBeGreaterThanOrEqual(16);
    // nothing is fetched from a CDN
    expect([...origins]).toEqual([new URL(page.url()).origin]);
    await back.click();
    await expect(page).toHaveURL(new RegExp(ROOT.replace(/\//g, "\\/") + "(index\\.html)?$"));
    await expect(page.locator("#cards .card")).toHaveCount(5);
    expect(errors).toEqual([]);
  });

  test("the page does not reload itself and carries no middle dots", async ({ page, request, baseURL }) => {
    const html = await (await request.get(ROOT + "hunt.html")).text();
    expect(html).not.toContain("location.reload");
    expect(html).not.toContain("setTimeout");
    expect(html).not.toContain("cdn.jsdelivr.net");
    await expect(page.locator("#cards .card")).toHaveCount(7);
    const text = await page.evaluate(() => document.body.innerText);
    for (const mark of ["·", "—", "–"]) expect(text).not.toContain(mark);
  });

  test("a failed load says so and Try again recovers", async ({ page }) => {
    await page.route("**/data.json*", (r) => r.fulfill({ status: 500, body: "nope" }));
    await page.goto(ROOT + "hunt.html");
    await expect(page.locator("#state.err")).toBeVisible();
    await expect(page.locator("#state.err")).toContainText("The log could not be loaded, data.json answered HTTP 500");
    await expect(page.locator("#cards .card")).toHaveCount(0);
    await page.unroute("**/data.json*");
    await page.locator("#retry").click();
    await expect(page.locator("#cards .card")).toHaveCount(7);
    await expect(page.locator("#state")).toBeHidden();
  });

  test("without Chart.js the numbers and tables still render and the charts say why they are empty", async ({ page }) => {
    await page.route("**/assets/chart.umd.min.js", (r) => r.abort());
    await page.goto(ROOT + "hunt.html");
    await expect(page.locator("#cards .card")).toHaveCount(7);
    await expect(page.locator("#top tr")).toHaveCount(26);
    await expect(page.locator(".chart .note")).toHaveCount(3);
    await expect(page.locator(".chart .note").first()).toContainText("assets/chart.umd.min.js");
  });

  test("the log fits the viewport", async ({ page }) => {
    const [scrollW, clientW] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
    expect(scrollW).toBeLessThanOrEqual(clientW + 1);
    // tables scroll inside their wrapper instead of widening the page or nesting scroll areas
    const nested = await page.evaluate(() =>
      [...document.querySelectorAll("table")].map((t) => ({ display: getComputedStyle(t).display, wrapper: t.parentElement!.classList.contains("twrap"), overflow: getComputedStyle(t).overflowX })));
    for (const t of nested) {
      expect(t.display).toBe("table");
      expect(t.wrapper).toBe(true);
      expect(t.overflow).toBe("visible");
    }
  });
});
