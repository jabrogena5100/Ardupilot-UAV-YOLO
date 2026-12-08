#!/usr/bin/env python3
"""
eval/level3_v3_analyze.py — Level 3 v3 metrics and pre-registered contrasts (docs/experiments/level3_v3.md sections 7 and 9).

Per run (fog-side logs only; window 0..T = 900 s, both UAVs):
  first_true_det_s     first correct detection (None = not observed; capped at T in the contrasts)
  ign_first_visit_s    first visit of the start square by either UAV (fog cell log)
  visited_frac         coverage at T
  det_false            false detection records
  M1 fire_in_view_after_det   share of 2 Hz ticks in [first correct detection, T] with >= 1 burning square in some UAV's camera footprint
  M1p fire_in_view_all        same over [0, T] (defined for every run)
  M2 new_seen_120             of squares igniting at 0 < t <= T - 120 s, share in some UAV's footprint while burning within 120 s
  M3 false_alarm_s            UAV-seconds diverting (pm I) or tracking (pm T) toward a target with no square within 1 (Chebyshev) that
                              has started burning by that moment
  track_s, true_track_s       UAV-seconds in TRACK (all / on a target near a square that has started burning)
  burning_ever_seen           share of all squares that burned at some point in [0, T] and were in view while burning
Footprint = sim/camera.py cells whose centre lies in the image, for the logged pose (lat, lon, alt, heading), 60 deg pitch, 78 deg HFOV,
1280 x 720: the same footprint the map uses for its looks. Pose rows older than 3 s (a UAV not reporting) are skipped.

    python3 eval/level3_v3_analyze.py --runs local_data/level3_v3/final/results --out docs/experiments/level3_v3
"""
import argparse
import csv
import glob
import json
import os
import sys
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mission.geo import latlon_to_ne  # noqa: E402
from sim.camera import Camera, CameraIntrinsics, CameraPose, GridSpec  # noqa: E402

T = 900.0
TICK = 0.5
SOON = 120.0
LAT0, LON0 = 21.2970, -157.8170
GRID = GridSpec.from_miles(1.0, 10)
INTR = CameraIntrinsics.from_fov(1280, 720, 78.0)
PITCH = 60.0
FAMILY = {"patrol2": "patrol2", "A0": "A", "A1": "A", "A2": "A", "B2s0": "B", "B2s1": "B", "B2s2": "B",
          "C100s0": "C100", "C100s1": "C100", "C100s2": "C100", "C10s0": "C10", "C10s1": "C10", "C10s2": "C10", "R10s0": "R10", "R10s1": "R10"}
FAMS = ["patrol2", "A", "B", "C100", "C10", "R10"]
METRICS = [  # key, label, timed (capped at T when missing), higher_is_better
    ("fire_in_view_after_det", "M1 fire in view after first detection (share of time)", False, True),
    ("fire_in_view_all", "M1' fire in view, whole flight (share of time)", False, True),
    ("new_seen_120", "M2 new burning squares seen within 120 s (share)", False, True),
    ("false_alarm_s", "M3 time on false alarms (UAV-s)", False, False),
    ("first_true_det_s", "first correct detection (s)", True, False),
    ("ign_first_visit_s", "first visit of the start square (s)", True, False),
    ("visited_frac", "coverage at 900 s", False, True),
    ("det_false", "false detection records", False, False),
    ("track_s", "time in TRACK (UAV-s)", False, None),
    ("burning_ever_seen", "burning squares ever seen while burning (share)", False, True),
    ("burned_at_T", "squares burned by 900 s", False, None),
]
CONTRASTS = {  # pre-registered, section 9
    "1 model comparison": [("A", "B"), ("C100", "B"), ("C100", "A")],
    "2 against the patrol": [("A", "patrol2"), ("B", "patrol2"), ("C100", "patrol2")],
    "3 scarce real data": [("C10", "R10")],
}
Q_METRICS = {
    "1 model comparison": ["fire_in_view_after_det", "new_seen_120", "false_alarm_s", "first_true_det_s", "det_false"],
    "2 against the patrol": ["ign_first_visit_s", "visited_frac", "new_seen_120"],
    "3 scarce real data": ["false_alarm_s", "fire_in_view_after_det", "first_true_det_s", "det_false", "new_seen_120"],
}


def kv(path):
    out = {}
    for line in open(path):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            out[k] = v
    return out


@lru_cache(maxsize=200000)
def footprint(n10: int, e10: int, alt10: int, hdg10: int) -> frozenset:
    """Footprint cells for a pose rounded to 0.1 m / 0.1 deg (cache key)."""
    cam = Camera(INTR, CameraPose(n10 / 10.0, e10 / 10.0, max(1.0, alt10 / 10.0), hdg10 / 10.0, PITCH))
    return frozenset(cam.cells_in_footprint(GRID))


def pose_footprint(lat, lon, alt, hdg) -> frozenset:
    n, e = latlon_to_ne(lat, lon, LAT0, LON0)
    return footprint(int(round(n * 10)), int(round(e * 10)), int(round(alt * 10)), int(round((hdg % 360.0) * 10)))


def load_fire(d):
    rows = list(csv.DictReader(open(glob.glob(os.path.join(d, "fire_burn_*.csv"))[0])))
    fire = {}
    for r in rows:
        tb = r["burnt_t"]
        fire[(int(r["i"]), int(r["j"]))] = (float(r["ignite_t"]), float(tb) if tb != "" else float("inf"))
    return fire


def load_ticks(d):
    """{t: [(sys, footprint, pm, target)]} from pose_<tag>.csv."""
    ticks = {}
    for r in csv.DictReader(open(glob.glob(os.path.join(d, "pose_*.csv"))[0])):
        t = float(r["t"])
        if t > T + 1e-6 or r["lat"] in ("", "None") or float(r["age_s"] or 0) > 3.0:
            continue
        alt = float(r["alt"]) if r["alt"] else 120.0
        hdg = float(r["hdg"]) if r["hdg"] else 0.0
        fp = pose_footprint(float(r["lat"]), float(r["lon"]), alt, hdg)
        tgt = (int(r["inv_i"]), int(r["inv_j"])) if r["inv_i"] != "" else None
        ticks.setdefault(t, []).append((r["sys"], fp, r["pm"], tgt))
    return ticks


def burning_at(fire, t):
    return {c for c, (ti, tb) in fire.items() if ti <= t < tb}


def started_by(fire, t):
    return {c for c, (ti, _tb) in fire.items() if ti <= t}


def near(c, cells, r=1):
    return any(max(abs(c[0] - b[0]), abs(c[1] - b[1])) <= r for b in cells)


def run_row(d):
    end = kv(glob.glob(os.path.join(d, "experiment_end_*.txt"))[0])
    tag = end["tag"]
    arm, scen = tag.split("-")[1], int(tag.split("-")[-1])
    fire = load_fire(d)
    ticks = load_ticks(d)
    dets = list(csv.DictReader(open(glob.glob(os.path.join(d, "detections_*.csv"))[0])))
    tp = sorted(float(r["t"]) for r in dets if r["correct"] == "1" and 0 <= float(r["t"]) <= T)
    fp = [r for r in dets if r["correct"] == "0" and 0 <= float(r["t"]) <= T]
    fcells = list(csv.DictReader(open(glob.glob(os.path.join(d, "fire_cells_*.csv"))[0])))
    ign = [r for r in fcells if float(r["ignite_t"]) <= 0.5]
    ign_visit = float(ign[0]["first_visit_t"]) if ign and ign[0]["first_visit_t"] != "" else None
    if ign_visit is not None and ign_visit > T:
        ign_visit = None
    t_det = tp[0] if tp else None

    in_view_all = in_view_after = n_after = 0
    false_s = track_s = true_track_s = 0.0
    seen_burning = set()
    seen_at = {}                                            # cell -> sorted times it was in view while burning
    for t in sorted(ticks):
        burn = burning_at(fire, t)
        started = started_by(fire, t)
        view = set()
        for _sys, fp_cells, pm, tgt in ticks[t]:
            view |= fp_cells
            if pm in ("I", "T") and tgt is not None and not near(tgt, started):
                false_s += TICK
            if pm == "T":
                track_s += TICK
                if tgt is not None and near(tgt, started):
                    true_track_s += TICK
        vis = view & burn
        for c in vis:
            seen_burning.add(c)
            seen_at.setdefault(c, []).append(t)
        hit = 1 if vis else 0
        in_view_all += hit
        if t_det is not None and t >= t_det:
            n_after += 1
            in_view_after += hit
    n_ticks = len(ticks)
    new = [(c, ti) for c, (ti, _tb) in fire.items() if 0.5 < ti <= T - SOON]
    new_seen = sum(1 for c, ti in new if any(ti <= s <= ti + SOON for s in seen_at.get(c, [])))
    ever = [c for c, (ti, _tb) in fire.items() if ti <= T]
    row = {
        "run": os.path.basename(d.rstrip("/")), "tag": tag, "arm": arm, "family": FAMILY.get(arm, arm), "scenario": scen,
        "first_true_det_s": t_det, "ign_first_visit_s": ign_visit, "visited_frac": float(end["visited_frac"]),
        "det_true": len(tp), "det_false": len(fp),
        "fire_in_view_after_det": (in_view_after / n_after) if n_after else None,
        "fire_in_view_all": (in_view_all / n_ticks) if n_ticks else None,
        "new_cells": len(new), "new_seen_120": (new_seen / len(new)) if new else None,
        "false_alarm_s": false_s, "track_s": track_s, "true_track_s": true_track_s,
        "burning_ever_seen": (len(seen_burning) / len(ever)) if ever else None, "burned_at_T": len(ever),
        "n_ticks": n_ticks, "ign_cell": f"{ign[0]['i']},{ign[0]['j']}" if ign else "",
    }
    return row


def cap(v, timed):
    if v is None or v == "":
        return T if timed else float("nan")
    return float(v)


def fam_scen(rows, fam, key, timed):
    out = {}
    for s in sorted({r["scenario"] for r in rows}):
        v = [cap(r[key], timed) for r in rows if r["family"] == fam and r["scenario"] == s]
        v = [x for x in v if not np.isnan(x)]
        if v:
            out[s] = float(np.mean(v))
    return out


def contrast(rows, a, b, key, timed):
    xa, xb = fam_scen(rows, a, key, timed), fam_scen(rows, b, key, timed)
    common = sorted(set(xa) & set(xb))
    diffs = [xa[s] - xb[s] for s in common]
    neg, pos = sum(d < 0 for d in diffs), sum(d > 0 for d in diffs)
    ties = len(diffs) - neg - pos
    mean = float(np.mean(diffs)) if diffs else float("nan")
    consistent = bool(diffs) and ((mean < 0 and neg >= 6) or (mean > 0 and pos >= 6))
    if timed and consistent and abs(mean) < 70.0:
        reading = "about equal (under 70 s run-to-run noise)"
    elif consistent:
        reading = f"{a} {'lower' if mean < 0 else 'higher'} (consistent)"
    else:
        reading = "no clear direction"
    return {"a": a, "b": b, "metric": key, "n_scen": len(common), "mean_diff": mean, "neg": neg, "pos": pos, "ties": ties,
            "per_scenario": {str(s): d for s, d in zip(common, diffs)}, "reading": reading}


def summarize(rows, fams):
    lines = ["| metric | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for key, lab, timed, _hib in METRICS:
        vals = []
        for fm in fams:
            v = list(fam_scen(rows, fm, key, timed).values())
            vals.append(f"{np.mean(v):.3g}" if v else "-")
        lines.append(f"| {lab} | " + " | ".join(vals) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=float, default=900.0, help="flight length in s (v3 900, v3.1 600)")
    ap.add_argument("--title", default="Level 3 v3")
    a = ap.parse_args()
    global T
    if a.T != T:
        T = a.T
        for k, (key, label, timed, hib) in enumerate(METRICS):
            METRICS[k] = (key, label.replace("900 s", f"{T:.0f} s"), timed, hib)
    rows = [run_row(d) for d in sorted(glob.glob(os.path.join(a.runs, "*")))
            if os.path.isdir(d) and ".stale" not in d and glob.glob(os.path.join(d, "experiment_end_*.txt"))]
    os.makedirs(a.out, exist_ok=True)
    if rows:
        with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    fams = [fm for fm in FAMS if any(r["family"] == fm for r in rows)]
    counts = ", ".join(f"{fm} {sum(r['family'] == fm for r in rows)}" for fm in fams)
    lines = [f"# {a.title} results (generated by eval/level3_v3_analyze.py)", "", f"Runs analysed: {len(rows)} ({counts}).",
             f"Window 0-{T:.0f} s, two UAVs. Times not observed are capped at {T:.0f} s (lower bounds). Family value per scenario = "
             "mean over seeds.", "", "## Family means over scenarios", ""] + summarize(rows, fams)
    nodet = {fm: (sum(1 for r in rows if r["family"] == fm and r["first_true_det_s"] is None), sum(1 for r in rows if r["family"] == fm))
             for fm in fams if fm != "patrol2"}
    novis = {fm: (sum(1 for r in rows if r["family"] == fm and r["ign_first_visit_s"] is None), sum(1 for r in rows if r["family"] == fm))
             for fm in fams}
    lines += ["", f"Runs with no correct detection by {T:.0f} s (M1 undefined): " + ", ".join(f"{fm} {c}/{n}" for fm, (c, n) in nodet.items()),
              f"Start square not visited by {T:.0f} s (capped): " + ", ".join(f"{fm} {c}/{n}" for fm, (c, n) in novis.items())]
    out = {"n_runs": len(rows), "contrasts": {}}
    timed = {k: t for k, _l, t, _h in METRICS}
    labels = {k: lab for k, lab, _t, _h in METRICS}
    for q, pairs in CONTRASTS.items():
        rows_q = []
        for x, y in pairs:
            if not (any(r["family"] == x for r in rows) and any(r["family"] == y for r in rows)):
                continue
            for key in Q_METRICS[q]:
                c = contrast(rows, x, y, key, timed[key])
                out["contrasts"][f"{q}|{key}|{x}-{y}"] = c
                rows_q.append(f"| {labels[key]} | {x} - {y} | {c['mean_diff']:+.3g} | {c['neg']}/{c['pos']} (ties {c['ties']}) of "
                              f"{c['n_scen']} | {c['reading']} |")
        if rows_q:
            lines += ["", f"## Question {q}", "", "| metric | contrast | mean diff | scenarios -/+ | reading |", "|---|---|---|---|---|"] + rows_q
    lines += ["", "Reading rule (pre-registered, section 9): consistent = mean difference and >= 6 of 8 scenario differences share a sign; "
              "timing differences under 70 s read as about equal; no significance."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(a.out, "contrasts.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
