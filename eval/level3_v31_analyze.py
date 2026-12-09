#!/usr/bin/env python3
"""
eval/level3_v31_analyze.py — Level 3 v3.1 analysis: measures centred on watching the FIRE (owner, 2026-12-08: "focus on the coverage
over the fire"), pre-registered in docs/experiments/level3_v31.md section 3 before any held-out v3.1 flight.

Per run, over [0, T = 600 s], 2 Hz fog ticks, both UAVs; "in view" = inside some UAV's camera footprint (same projection as v3):
  F1 fire_view_share     share of the burning squares in view, averaged over ticks with fire (how much of the fire is being watched)
  F2 fire_stale_s        for each burning square, seconds since it was last in view (since it ignited if never), averaged over the
                         burning squares and over ticks (how fresh the drones' picture of the fire is; lower is better)
  F3 map_fire_recall     share of the burning squares the drones' shared map marks as fire (p >= 0.25), averaged over ticks
  F4 map_false_squares   squares the map marks as fire (p >= 0.25) that have not burned, averaged over ticks (lower is better)
  F5 burning_ever_seen   share of the squares that burned by T that were in view at some time while burning
  F6 new_seen_120        of squares igniting at 0.5 < t <= T - 120 s, share in view while burning within 120 s of igniting
  F7 first_true_det_s    first correct detection (capped at T)
  F8 false_alarm_s       UAV-seconds diverting or tracking toward a target not within 1 square of any square that has started burning
Descriptive: visited_frac (area flown over), track squares per UAV, track_balance = min/max of the two UAVs' seconds tracking the real
fire (1 = equal, 0 = one UAV did all of it), det_false.

    python3 eval/level3_v31_analyze.py --runs local_data/level3_v31/final/results --out docs/experiments/level3_v31
"""
import argparse
import bisect
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_v3_analyze as A  # noqa: E402

T = 600.0
P_KEEP = 0.25
MAP_STALE_S = 5.0          # a map snapshot older than this counts as "nothing above the floor" (empty snapshots are not logged)

METRICS = [  # key, label, timed, higher_is_better
    ("fire_view_share", "F1 share of the fire in view", False, True),
    ("fire_stale_s", "F2 age of the drones' picture of the fire (s)", False, False),
    ("map_fire_recall", "F3 share of the fire on the drones' map", False, True),
    ("map_false_squares", "F4 squares wrongly on the map as fire", False, False),
    ("burning_ever_seen", "F5 fire covered: share of squares that caught fire seen while burning", False, True),
    ("new_seen_120", "F6 new burning squares seen within 120 s (share)", False, True),
    ("first_true_det_s", "F7 first correct detection (s)", True, False),
    ("false_alarm_s", "F8 time on false alarms (UAV-s)", False, False),
    ("visited_frac", "area flown over at 600 s (descriptive)", False, None),
    ("track_balance", "track balance between the two UAVs (1 = equal; descriptive)", False, None),
    ("det_false", "false detection records (descriptive)", False, None),
]
CONTRASTS = {
    "1 model comparison": [("A", "B"), ("C100", "B"), ("C100", "A")],
    "2 against the patrol": [("A", "patrol2"), ("B", "patrol2"), ("C100", "patrol2")],
    "3 scarce real data": [("C10", "R10")],
}
Q_METRICS = {
    "1 model comparison": ["fire_view_share", "fire_stale_s", "map_fire_recall", "map_false_squares", "false_alarm_s"],
    "2 against the patrol": ["fire_view_share", "fire_stale_s", "burning_ever_seen", "new_seen_120"],
    "3 scarce real data": ["fire_view_share", "fire_stale_s", "map_fire_recall", "map_false_squares", "false_alarm_s"],
}


def load_map(d):
    """{sys: (sorted snapshot times, [ {cell: p} ])} from belief_<tag>.csv."""
    snaps = {}
    path = glob.glob(os.path.join(d, "belief_*.csv"))
    if not path:
        return {}
    for r in csv.DictReader(open(path[0])):
        s, t = r["sys"], float(r["t"])
        snaps.setdefault(s, {}).setdefault(t, {})[(int(r["i"]), int(r["j"]))] = float(r["p"])
    return {s: (sorted(v), [v[t] for t in sorted(v)]) for s, v in snaps.items()}


def map_at(maps, t):
    """Squares at p >= P_KEEP on the union of the UAVs' maps at time t."""
    out = set()
    for times, cells in maps.values():
        k = bisect.bisect_right(times, t) - 1
        if k >= 0 and t - times[k] <= MAP_STALE_S:
            out |= {c for c, p in cells[k].items() if p >= P_KEEP}
    return out


def run_row(d):
    base = A.run_row(d)                                  # v3 measures, computed with A.T (set to 600 below)
    fire = A.load_fire(d)
    ticks = A.load_ticks(d)
    maps = load_map(d)
    last_seen = {}
    view_sh, stale, recall, false_sq = [], [], [], []
    trk = {}
    for t in sorted(ticks):
        burn = A.burning_at(fire, t)
        started = A.started_by(fire, t)
        view = set()
        for sys_, fp_cells, pm, tgt in ticks[t]:
            view |= fp_cells
            if pm == "T" and tgt is not None:
                d_ = trk.setdefault(sys_, {"sq": set(), "true_s": 0.0})
                d_["sq"].add(tgt)
                if A.near(tgt, started):
                    d_["true_s"] += A.TICK
        for c in view:
            last_seen[c] = t
        m = map_at(maps, t)
        false_sq.append(len(m - started))
        if burn:
            view_sh.append(len(view & burn) / len(burn))
            stale.append(sum(t - last_seen.get(c, fire[c][0]) if last_seen.get(c, -1) >= fire[c][0] else t - fire[c][0]
                             for c in burn) / len(burn))
            recall.append(len(m & burn) / len(burn))
    mean = (lambda v: sum(v) / len(v) if v else None)
    tt = sorted((trk.get(s, {}).get("true_s", 0.0) for s in ("1", "2")), reverse=True)
    base.update({
        "fire_view_share": mean(view_sh), "fire_stale_s": mean(stale), "map_fire_recall": mean(recall),
        "map_false_squares": mean(false_sq),
        "track_squares_uav1": len(trk.get("1", {}).get("sq", ())), "track_squares_uav2": len(trk.get("2", {}).get("sq", ())),
        "true_track_s_uav1": trk.get("1", {}).get("true_s", 0.0), "true_track_s_uav2": trk.get("2", {}).get("true_s", 0.0),
        "track_balance": (tt[1] / tt[0]) if tt[0] > 0 else None,
    })
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=float, default=600.0, help="flight window (v3 flights: 900, post-hoc re-analysis)")
    ap.add_argument("--title", default="Level 3 v3.1 results")
    a = ap.parse_args()
    global T
    T = a.T
    A.T = T
    A.METRICS[:] = METRICS
    A.Q_METRICS.clear()
    A.Q_METRICS.update(Q_METRICS)
    A.CONTRASTS.clear()
    A.CONTRASTS.update(CONTRASTS)
    A.run_row_v3 = A.run_row
    rows = [run_row(d) for d in sorted(glob.glob(os.path.join(a.runs, "*")))
            if os.path.isdir(d) and ".stale" not in d and glob.glob(os.path.join(d, "experiment_end_*.txt"))]
    os.makedirs(a.out, exist_ok=True)
    if rows:
        with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    fams = [fm for fm in A.FAMS if any(r["family"] == fm for r in rows)]
    lines = [f"# {a.title} (generated by eval/level3_v31_analyze.py --T {T:.0f})", "",
             f"Runs analysed: {len(rows)} (" + ", ".join(f"{fm} {sum(r['family'] == fm for r in rows)}" for fm in fams) + ").",
             f"Window 0-{T:.0f} s, two UAVs. Family value per scenario = mean over seeds.", "", "## Family means over scenarios", ""]
    lines += A.summarize(rows, fams)
    out = {"n_runs": len(rows), "contrasts": {}}
    timed = {k: t for k, _l, t, _h in METRICS}
    labels = {k: lab for k, lab, _t, _h in METRICS}
    for q, pairs in CONTRASTS.items():
        rows_q = []
        for x, y in pairs:
            if x not in fams or y not in fams:
                continue
            for key in Q_METRICS[q]:
                c = A.contrast(rows, x, y, key, timed[key])
                if c is None:
                    continue
                out["contrasts"].setdefault(q, []).append(dict(c, metric=key, a=x, b=y))
                rows_q.append(f"| {labels[key]} | {x} - {y} | {c['mean_diff']:+.3g} | {c['neg']}/{c['pos']} (ties {c['ties']}) of {c['n_scen']} | "
                              f"{c['reading']} |")
        if rows_q:
            lines += ["", f"## Question {q}", "", "| metric | contrast | mean diff | scenarios -/+ | reading |", "|---|---|---|---|---|"] + rows_q
    lines += ["", "Reading rule (pre-registered): consistent = mean difference and >= 6 of 8 scenario differences share a sign; "
              "timing differences under 70 s read as about equal; no significance."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(a.out, "contrasts.json"), "w"), indent=1, default=str)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
