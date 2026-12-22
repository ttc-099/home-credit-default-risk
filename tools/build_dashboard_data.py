#!/usr/bin/env python3
# builds dashboard data (data.json) from the hunt workspace: results CSVs, ship tickets, logs
import csv, glob, json, os, re, subprocess, sys
from datetime import datetime, timezone

SW = os.environ.get("CDRM_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = {}

# 1) experiment verdicts from all results CSVs
exps = []
for f in sorted(glob.glob(f"{SW}/*_results.csv")):
    wave = os.path.basename(f).replace("_results.csv", "")
    try:
        with open(f) as fh:
            for row in csv.DictReader(fh):
                try:
                    exps.append({
                        "wave": wave, "name": row.get("name", "?"),
                        "solo": float(row["solo_auc"]) if row.get("solo_auc") else None,
                        "honest": float(row["honest"]),
                        "delta": float(row["delta"]) if row.get("delta") else None,
                        "verdict": row.get("verdict", ""),
                        "note": row.get("note", ""),
                        "mins": float(row["mins"]) if row.get("mins") else None,
                    })
                except (ValueError, KeyError, TypeError):
                    continue
    except Exception:
        continue
# dedupe by (wave, name)
seen = set(); e2 = []
for e in exps:
    k = (e["wave"], e["name"])
    if k in seen: continue
    seen.add(k); e2.append(e)
exps = e2
exps.sort(key=lambda e: e["honest"] if e["honest"] else 0, reverse=True)
OUT["experiments"] = exps
OUT["n_experiments"] = len(exps)
OUT["n_keep"] = sum(1 for e in exps if e["verdict"] == "KEEP")
OUT["n_drop"] = sum(1 for e in exps if e["verdict"] == "drop")

# 2) honest-CV timeline (sorted by wave number where possible)
def wnum(e):
    m = re.match(r"[a-z]+(\d+)", e["wave"])
    return int(m.group(1)) if m else 0
timeline = sorted(exps, key=lambda e: (wnum(e), e["name"]))
OUT["timeline"] = [
    {"i": i, "wave": e["wave"], "name": e["name"], "honest": e["honest"],
     "verdict": e["verdict"], "delta": e["delta"]}
    for i, e in enumerate(timeline) if e["honest"]]

# 3) LB draw ledger (exact where known, approx flagged). the current best entry is a
#    boolean flag, the name stays a plain name
OUT["lb_draws"] = [
    {"name": "v13 (standing baseline)", "score": 0.77688, "exact": True, "date": "2026-10-2x"},
    {"name": "p7 v13/v14 rank-mix", "score": 0.77674, "exact": True, "date": "2026-10-28"},
    {"name": "v14_s2 twin denoise (bridged)", "score": 0.77479, "exact": True, "date": "2026-10-28"},
    {"name": "v14_s1 twin denoise (clean)", "score": 0.77641, "exact": True, "date": "2026-10-28"},
    {"name": "v13 replica restore", "score": 0.77688, "exact": True, "date": "2026-10-28"},
    {"name": "p13 anchor85 fold10", "score": 0.77691, "exact": True, "date": "2026-10-31", "current_best": True},
    {"name": "p16 cat-anchor 85", "score": 0.77683, "exact": True, "date": "2026-10-31"},
    {"name": "p2y_p9tri335", "score": 0.77686, "exact": False, "date": "2026-10-31"},
    {"name": "p2y_tp1p9tr", "score": 0.77686, "exact": False, "date": "2026-10-31"},
    {"name": "p2y_tp1totr", "score": 0.77686, "exact": False, "date": "2026-10-31"},
]

# 4) ticket pool: honest vs spearman from wave20_tickets.csv + [ticket] log lines
tickets = []
tf = f"{SW}/wave20_tickets.csv"
if os.path.exists(tf):
    with open(tf) as fh:
        for row in csv.DictReader(fh):
            try:
                tickets.append({"name": row["name"], "honest": float(row["honest"]),
                                "sp_v13": float(row["sp_v13"]), "shipped": row.get("ship", "").lower() == "true"})
            except (ValueError, KeyError):
                continue
for lg in sorted(glob.glob(f"{SW}/wave*.log")):
    for line in open(lg, errors="ignore"):
        m = re.search(r"\[ticket\] (\S+): honest ([\d.]+)(?: \| sp_v13 ([\d.]+)| sp_v13 ([\d.]+)| sp_p13 ([\d.]+))?", line)
        if m:
            name = m.group(1); h = float(m.group(2))
            sp = m.group(3) or m.group(4)
            sp13 = m.group(5)
            tickets.append({"name": name, "honest": h,
                            "sp_v13": float(sp) if sp else None,
                            "sp_p13": float(sp13) if sp13 else None,
                            "shipped": "SHIP-READY" in line or "SHIPPED" in line or "->" in line})
seen = set(); t2 = []
for t in tickets:
    if t["name"] in seen: continue
    seen.add(t["name"]); t2.append(t)
OUT["tickets"] = t2
OUT["n_tickets"] = len(t2)

# 5) headline numbers
now = datetime.now(timezone.utc)
def days_to(iso):
    from datetime import datetime as dt
    return round((dt.fromisoformat(iso) - now).total_seconds() / 86400, 1)
OUT["headline"] = {
    "standing_lb": 0.77691,
    "standing_entry": "p13_anchor85f10",
    "honest_baseline": 0.77329,
    "honest_peak": 0.77347,
    "honest_peak_ticket": "p18_tri30 / p2y family",
    "target_lb": 0.777,
    "stretch_lb": 0.7777,
    "days_to_competition_close": days_to("2026-11-20T01:00:00+00:00"),
    "days_to_final_assignment": days_to("2026-11-28T11:30:00+00:00"),
    "leaderboard_entries": 3086,
    "our_rank": 89,
    "generated_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
}

# 6) wave-by-wave summary. a LEAK run scores through target leakage, so it never counts as a wave's best
waves = {}
for e in exps:
    w = e["wave"]
    d = waves.setdefault(w, {"wave": w, "n": 0, "best": -1, "best_name": ""})
    d["n"] += 1
    if e["verdict"] != "LEAK" and e["honest"] and e["honest"] > d["best"]:
        d["best"] = e["honest"]; d["best_name"] = e["name"]
OUT["waves"] = sorted(waves.values(), key=wnum)

json.dump(OUT, open(sys.argv[1] if len(sys.argv) > 1 else "data.json", "w"), indent=1)
print(f"data.json: {len(exps)} experiments, {len(t2)} tickets, {len(waves)} waves")
