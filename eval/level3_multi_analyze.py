#!/usr/bin/env python3
"""
eval/level3_multi_analyze.py — descriptive analysis of the two-UAV runs (docs/experiments/level3_multi.md; rules written before the runs).

Per run: eval/level3_analyze.run_metrics (fog-side: ignition visit by ANY UAV, first true detection by any UAV, coverage, detections),
with the HUD-based diversion seconds re-counted over BOTH agent logs, and map metrics from belief_<tag>.csv over both UAVs:
  ign_p50_s        first time either UAV's belief at the ignition cell reached 0.5
  false_go_cells   cells either UAV pushed to p >= 0.5 with no burned cell within Chebyshev 1
  both_inv_s       HUD seconds in which both UAVs were diverting to the same cell (de-duplication check; expected ~0)

    python3 eval/level3_multi_analyze.py --runs local_data/level3_multi/final/results --out docs/experiments/level3_multi
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_analyze as L  # noqa: E402
from eval import level3_v2_analyze as V  # noqa: E402

FAM = {"patrol2": "patrol2"}
for s in ("A0", "A1", "A2"):
    FAM[s + "I"], FAM[s + "S"] = "AI", "AS"
for s in ("B2s0", "B2s1", "B2s2"):
    FAM[s + "I"], FAM[s + "S"] = "BI", "BS"
L.FAMILY.update(FAM)
T = L.T_END
FAMS = ["patrol2", "AI", "AS", "BI", "BS"]
METRICS = [("ign_first_visit_s", "first visit of ignition cell, either UAV (s)", True), ("first_true_det_s", "first true detection (s)", True),
           ("visited_frac", "coverage at 600 s", False), ("det_false", "false detection records", False),
           ("inv_false_s", "false-target diversion, both UAVs (HUD s)", False), ("inv_true_s", "true diversion, both UAVs (HUD s)", False)]
CONTRASTS = [("AS", "AI"), ("BS", "BI"), ("AS", "patrol2"), ("AI", "patrol2"), ("BS", "patrol2"), ("BI", "patrol2"), ("AS", "BS")]
INV = re.compile(r"mode=INVESTIGATE→(\d+),(\d+)")


def hud_inv(d, burned):
    per = []
    for log in sorted(glob.glob(os.path.join(d, "agent_*.log"))):
        seq = []
        for line in open(log):
            if "mode=" not in line or " v=(" not in line:
                continue
            m = INV.search(line)
            seq.append((int(m.group(1)), int(m.group(2))) if m else None)
        per.append(seq)
    tr = fa = 0
    for seq in per:
        for c in seq:
            if c is None:
                continue
            if any(max(abs(c[0] - b[0]), abs(c[1] - b[1])) <= 1 for b in burned):
                tr += 1
            else:
                fa += 1
    both = 0
    if len(per) >= 2:                       # HUD lines are printed once per second per agent; align by index (approximate)
        for x, y in zip(per[0], per[1]):
            both += int(x is not None and x == y)
    return tr, fa, both


def map_agreement(d):
    """Mean |p_UAV1 - p_UAV2| over all cells, at each UAV-1 belief snapshot paired with UAV 2's nearest earlier snapshot (absent cell =
    below the 0.02 logging floor = 0). A shared map should give ~0; private maps diverge. Verifies that sharing actually happened."""
    f = glob.glob(os.path.join(d, "belief_*.csv"))
    if not f:
        return None
    snaps = {}
    for r in csv.DictReader(open(f[0])):
        t = float(r["t"])
        if t > T:
            continue
        s = snaps.setdefault(r["sys"], [])
        if not s or t - s[-1][0] > 0.6:
            s.append([t, {}])
        s[-1][1][(int(r["i"]), int(r["j"]))] = float(r["p"])
    if not snaps:
        return None
    if len(snaps) < 2:          # the other UAV never logged a belief: its map stayed at the prior (below the logging floor)
        return round(float(np.mean([sum(m.values()) / 100.0 for _t, m in next(iter(snaps.values()))])), 4)
    a, b = (snaps[k] for k in sorted(snaps)[:2])
    diffs, k = [], 0
    for t, m in a:
        while k + 1 < len(b) and b[k + 1][0] <= t:
            k += 1
        if b[k][0] > t:
            continue
        o = b[k][1]
        diffs.append(sum(abs(m.get(c, 0.0) - o.get(c, 0.0)) for c in set(m) | set(o)) / 100.0)
    return round(float(np.mean(diffs)), 4) if diffs else None


def run_row(d):
    r = L.run_metrics(d)
    burned = {(int(x["i"]), int(x["j"])) for x in csv.DictReader(open(glob.glob(os.path.join(d, "fire_cells_*.csv"))[0]))}
    r["inv_true_s"], r["inv_false_s"], r["both_inv_s"] = hud_inv(d, burned)
    r.update(V.map_metrics(d, r))
    r["map_disagreement"] = map_agreement(d)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", default=os.path.join(ROOT, "docs/experiments/level3_v2/per_run.csv"))
    a = ap.parse_args()
    rows = [run_row(d) for d in sorted(glob.glob(os.path.join(a.runs, "*"))) if glob.glob(os.path.join(d, "experiment_end_*.txt"))]
    os.makedirs(a.out, exist_ok=True)
    if rows:
        with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    counts = ", ".join(f"{fm} {sum(r['family'] == fm for r in rows)}" for fm in FAMS)
    lines = ["# Level 3 multi-UAV results (generated by eval/level3_multi_analyze.py)", "", f"Runs analysed: {len(rows)} ({counts}).",
             "Capped at 600 s where an event was not observed (lower bounds). Family value per scenario = mean over seeds.", "",
             "## Family means over scenarios (two UAVs)", "", "| metric | " + " | ".join(FAMS) + " |", "|---|" + "---|" * len(FAMS)]
    extra = [("ign_p50_s", "ignition cell belief >= 0.5, either UAV (s)", True), ("false_go_cells", "never-burning cells with p >= 0.5", False),
             ("both_inv_s", "both UAVs diverting to one cell (HUD s)", False),
             ("map_disagreement", "map disagreement: mean abs(p1 - p2) per cell", False)]
    for key, lab, timed in METRICS + extra:
        vals = []
        for fm in FAMS:
            v = [x for x in V.fam_scen(rows, fm, key, timed).values() if not np.isnan(x)]
            vals.append(f"{np.mean(v):.3g}" if v else "-")
        lines.append(f"| {lab} | " + " | ".join(vals) + " |")
    cens = {fm: (sum(1 for r in rows if r["family"] == fm and r["ign_first_visit_s"] is None), sum(1 for r in rows if r["family"] == fm)) for fm in FAMS}
    lines += ["", "Ignition cell not visited by 600 s (censored): " + ", ".join(f"{fm} {c}/{n}" for fm, (c, n) in cens.items()), "",
              "## Contrasts by ignition cell (4 clusters)", "", "| metric | contrast | mean cell diff | cells -/+ | scenarios -/+ |", "|---|---|---|---|---|"]
    out = {"n_runs": len(rows), "contrasts": {}}
    for key, lab, timed in METRICS:
        for x, y in CONTRASTS:
            c = V.contrast(rows, x, y, key, timed)
            out["contrasts"][f"{key}:{x}-{y}"] = c
            if c["n_scen"]:
                lines.append(f"| {lab} | {x} - {y} | {c['mean_cell_diff']:+.3g} | {c['cells_neg_pos'][0]}/{c['cells_neg_pos'][1]} of {c['n_cells']} | "
                             f"{c['scen_neg_pos'][0]}/{c['scen_neg_pos'][1]} of {c['n_scen']} |")
    if os.path.exists(a.single):
        one = list(csv.DictReader(open(a.single)))
        lines += ["", "## Descriptive: one UAV (Level 3 v2) next to two UAVs (no contrast drawn)", "",
                  "| one UAV | ignition visit (s) | coverage | two UAVs | ignition visit (s) | coverage |", "|---|---|---|---|---|---|"]
        for f1, f2s in (("baseline", ["patrol2"]), ("Am", ["AI", "AS"]), ("Bm", ["BI", "BS"])):
            v1 = [V.cap(float(r["ign_first_visit_s"]) if r["ign_first_visit_s"] else None, True) for r in one if r["family"] == f1]
            c1 = [float(r["visited_frac"]) for r in one if r["family"] == f1]
            for f2 in f2s:
                v2 = [V.cap(r["ign_first_visit_s"], True) for r in rows if r["family"] == f2]
                c2 = [r["visited_frac"] for r in rows if r["family"] == f2]
                m = lambda v: f"{np.mean(v):.3g}" if v else "-"  # noqa: E731
                lines.append(f"| {f1} | {m(v1)} | {m(c1)} | {f2} | {m(v2)} | {m(c2)} |")
    lines += ["", "Reading rule (pre-registered): direction counts over 4 ignition cells and 8 scenarios; no significance; capped times are lower bounds."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(a.out, "contrasts.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
