#!/usr/bin/env python3
"""
dashboard/replay_v2_build.py — build the V2 replay page (docs/demo/v2_replay.html): a standalone HTML file with the selected runs embedded.

For each run directory (Level 3 v2 single-UAV or two-UAV multi runs) it reads saved artifacts only:
  sitl_work/mav.tlog         GLOBAL_POSITION_INT per vehicle (srcSystem = sysid), 1 Hz thinning of real messages, no interpolation
  belief_<tag>.csv           each UAV's probability map as logged by fog (sparse, p >= 0.02, every ~2 s)
  fire_cells_<tag>.csv       fire cells with ignition time; detections_<tag>.csv (fog-scored); fog_cells_<tag>.csv (first visits)
  experiment_end_<tag>.txt   summary numbers
Time t = 0 is the start gate: the moment every vehicle had held relative altitude >= the gate altitude for settle_s (fog's own rule,
applied to the tlog). As in dashboard/replay_build.py, the first time the telemetry enters each cell is compared with fog's first-visit
time and the residuals are stored (align_qc) and shown.

    ~/venv-dronekit/bin/python dashboard/replay_v2_build.py --scenarios 2001 2004 --out docs/demo/v2_replay.html
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_EARTH = 6378137.0
SOURCES = [  # (label, results dir, tag prefix, arm -> description)
    ("one UAV", os.path.join(ROOT, "local_data", "level3_v2", "final", "results"), "v2"),
    ("two UAVs", os.path.join(ROOT, "local_data", "level3_multi", "final", "results"), "mu"),
]
ARMS = {  # arm -> (short label, longer description)
    "baseline": ("Patrol (1 UAV)", "one UAV, no detector"),
    "B2s0": ("Model B · V1 rule", "one UAV, real-trained Model B (seed 0), V1 reactive rule: any detection pulls the UAV"),
    "B2s0m": ("Model B · V2 map", "one UAV, Model B (seed 0), V2 probability map"),
    "A0": ("Model A · V1 rule", "one UAV, synthetic-trained Model A (seed 0), V1 reactive rule"),
    "A0m": ("Model A · V2 map", "one UAV, Model A (seed 0), V2 probability map"),
    "patrol2": ("Patrol (2 UAVs)", "two UAVs, no detector"),
    "B2s0I": ("Model B · 2 UAVs, private maps", "two UAVs, Model B (seed 0), each UAV keeps its own map"),
    "B2s0S": ("Model B · 2 UAVs, shared map", "two UAVs, Model B (seed 0), one map fed by both cameras"),
    "A0I": ("Model A · 2 UAVs, private maps", "two UAVs, Model A (seed 0), each UAV keeps its own map"),
    "A0S": ("Model A · 2 UAVs, shared map", "two UAVs, Model A (seed 0), one map fed by both cameras"),
}


def rows(path):
    if not path:
        return []
    try:
        return list(csv.DictReader(open(path, newline="")))
    except OSError:
        return []


def one(d, pat):
    f = sorted(glob.glob(os.path.join(d, pat)))
    return f[0] if f else None


def kv(path):
    out = {}
    for line in open(path):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            out[k] = v
    return out


def _ne(lat, lon, lat0, lon0):
    return (math.radians(lat - lat0) * R_EARTH, math.radians(lon - lon0) * R_EARTH * math.cos(math.radians((lat + lat0) / 2.0)))


def raw_tlog(d, lat0, lon0):
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(os.path.join(d, "sitl_work", "mav.tlog"), robust_parsing=True)
    raw = {}
    while True:
        x = m.recv_match(type="GLOBAL_POSITION_INT", blocking=False)
        if x is None:
            break
        if x.lat == 0 and x.lon == 0:
            continue
        n, e = _ne(x.lat / 1e7, x.lon / 1e7, lat0, lon0)
        hdg = None if x.hdg == 65535 else x.hdg / 100.0
        raw.setdefault(x.get_srcSystem(), []).append((x._timestamp, n, e, x.relative_alt / 1000.0, hdg))
    return raw


def raw_dataflash(d, lat0, lon0):
    """Two-UAV runs: both MAVProxy instances write the same mav.tlog, which then holds almost only one vehicle. Each SITL vehicle's own
    dataflash log (sitl_work/logs/*.BIN) has the full path with GPS-derived absolute time (POS: Lat, Lng, RelHomeAlt; ATT.Yaw);
    the vehicle is identified by its MAV_SYSID (older firmware: SYSID_THISMAV) parameter."""
    from pymavlink import mavutil
    raw = {}
    for f in sorted(glob.glob(os.path.join(d, "sitl_work", "logs", "*.BIN"))):
        m = mavutil.mavlink_connection(f)
        sid, yaw, seq = None, None, []
        while True:
            x = m.recv_match(type=["PARM", "POS", "ATT"], blocking=False)
            if x is None:
                break
            t = x.get_type()
            if t == "PARM" and x.Name in ("MAV_SYSID", "SYSID_THISMAV"):
                sid = int(x.Value)
            elif t == "ATT":
                yaw = float(x.Yaw) % 360.0
            elif t == "POS" and not (x.Lat == 0 and x.Lng == 0):
                n, e = _ne(x.Lat, x.Lng, lat0, lon0)
                seq.append((x._timestamp, n, e, float(x.RelHomeAlt), yaw))
        if sid is not None and seq:
            raw[sid] = seq
    return raw


def _thin(seq, tmap):
    s, nxt = [], 0.0
    for ts, n, e, alt, hdg in seq:
        t = tmap(ts)
        if t < nxt or t > 600.5:
            continue
        nxt = math.floor(t) + 1.0
        s.append([round(t, 1), round(n, 1), round(e, 1), round(alt), None if hdg is None else round(hdg)])
    return s


def _first_entries(seq, N, cell, half):
    first = {}
    for ts, n, e, *_ in seq:
        i, j = int((e + half) // cell), int((n + half) // cell)
        if 0 <= i < N and 0 <= j < N and (i, j) not in first:
            first[(i, j)] = ts
    return first


def fitted_dataflash(raw, fog_first, N, cell, half):
    """Map each vehicle's dataflash clock (SITL simulation time, which slips against wall time when the host is loaded) onto fog's run
    clock: robust line (Theil-Sen) through (log time of first entry into a cell, fog's first-visit time of that cell by this sysid)."""
    out, qc = {}, {}
    for sid, seq in raw.items():
        fe = _first_entries(seq, N, cell, half)
        pts = sorted((fe[c], t) for c, (t, s) in fog_first.items() if s == sid and c in fe and t >= 0)
        if len(pts) < 4:
            continue
        slopes = sorted((y2 - y1) / (x2 - x1) for k, (x1, y1) in enumerate(pts) for (x2, y2) in pts[k + 1:] if x2 - x1 > 5)
        b = statistics.median(slopes) if slopes else 1.0
        a = statistics.median(y - b * x for x, y in pts)
        res = [y - (a + b * x) for x, y in pts]
        out[str(sid)] = _thin(seq, lambda ts, a=a, b=b: a + b * ts)
        qc[str(sid)] = {"cells": len(pts), "rate": round(b, 5), "median_abs_s": round(statistics.median(abs(r) for r in res), 1),
                        "max_abs_s": round(max(abs(r) for r in res), 1)}
    return out, qc


def trajectories(d, lat0, lon0, gate_alt, settle, n_agents=1):
    raw = raw_tlog(d, lat0, lon0)
    ready = {}
    for sid, seq in raw.items():                       # per vehicle: first moment alt held >= gate for settle_s
        since = None
        for ts, _n, _e, alt, _h in seq:
            if alt >= gate_alt:
                since = ts if since is None else since
                if ts - since >= settle:
                    ready[sid] = ts
                    break
            else:
                since = None
    if not raw or len(ready) < len(raw):
        return None, None, raw
    t_gate = max(ready.values())                       # fog opens the gate when the LAST vehicle qualifies
    return {str(sid): _thin(seq, lambda ts: ts - t_gate) for sid, seq in raw.items()}, t_gate, raw


def build_run(d, label, arm, scen):
    tag = os.path.basename(d.rstrip("/"))
    args = json.load(open(os.path.join(d, "args.json")))
    lat0, lon0, N = float(args["origin_lat"]), float(args["origin_lon"]), int(args["grid_cells"])
    side = float(args["grid_miles"]) * 1609.344
    cell = side / N
    cfg_path = one(d, "*.yaml")
    import yaml
    cfg = yaml.safe_load(open(cfg_path)) if cfg_path else {}
    gate = (cfg.get("fire_model") or {}).get("start_gate") or {}
    n_agents = len(cfg.get("agents") or [1])
    fog_rows = [r for r in rows(one(d, "fog_cells_*.csv")) if r["visited"] == "1"]
    fog = {(int(r["i"]), int(r["j"])): float(r["visited_first_t"]) for r in fog_rows}
    qc = None
    if n_agents > 1:
        fog_first = {(int(r["i"]), int(r["j"])): (float(r["visited_first_t"]), int(r["visited_first_sys"] or 0)) for r in fog_rows}
        traj, qc = fitted_dataflash(raw_dataflash(d, lat0, lon0), fog_first, N, cell, side / 2)
        traj = traj if len(traj) == n_agents else None
        if qc:
            qc = {"fit": "per-vehicle Theil-Sen line, dataflash time -> fog first-visit time", "per_uav": qc,
                  "cells": sum(v["cells"] for v in qc.values()), "median_abs_s": max(v["median_abs_s"] for v in qc.values()),
                  "max_abs_s": max(v["max_abs_s"] for v in qc.values())}
    else:
        traj, t_gate, raw = trajectories(d, lat0, lon0, float(gate.get("min_alt_m", 100)), float(gate.get("settle_s", 5)), n_agents)
    if traj and n_agents <= 1:
        first = {}
        half = side / 2
        for seq in raw.values():
            for ts, n, e, *_ in seq:
                i, j = int((e + half) // cell), int((n + half) // cell)
                if 0 <= i < N and 0 <= j < N and ts - t_gate >= 0:
                    first[(i, j)] = min(first.get((i, j), 1e9), ts - t_gate)
        res = [first[c] - t for c, t in fog.items() if c in first]
        if res:
            qc = {"cells": len(res), "median_abs_s": round(statistics.median(abs(r) for r in res), 1), "max_abs_s": round(max(abs(r) for r in res), 1)}
    belief = {}
    for r in rows(one(d, "belief_*.csv")):
        t = float(r["t"])
        if t > 600.5:
            continue
        belief.setdefault(r["sys"], []).append([round(t, 1), int(r["i"]), int(r["j"]), round(float(r["p"]), 2)])
    fire = [[int(r["i"]), int(r["j"]), round(float(r["ignite_t"]), 1)] for r in rows(one(d, "fire_cells_*.csv")) if float(r["ignite_t"]) <= 600]
    dets = [[round(float(r["t"]), 1), int(r["sys"]), int(r["i"]), int(r["j"]), round(float(r["conf"]), 2), int(r["correct"])]
            for r in rows(one(d, "detections_*.csv")) if 0 <= float(r["t"]) <= 600]
    end = kv(one(d, "experiment_end_*.txt"))
    planner = ((cfg.get("perception") or {}).get("planner") or {})
    thr = (cfg.get("perception") or {}).get("conf_threshold")
    ign = [f for f in fire if f[2] <= 0.5]
    return {"id": tag, "group": label, "arm": arm, "scenario": scen, "label": ARMS[arm][0], "desc": ARMS[arm][1],
            "N": N, "side_m": round(side, 1), "traj": traj, "belief": belief, "fire": fire, "dets": dets,
            "visits": {f"{i},{j}": round(t, 1) for (i, j), t in fog.items()}, "ign": ign[0][:2] if ign else None,
            "threshold": thr, "planner": planner.get("mode", "reactive"), "share": planner.get("share"),
            "summary": {k: end.get(k) for k in ("visited_frac", "det_true", "det_false", "first_detection_t")}, "align_qc": qc,
            "path_source": "sitl_work/mav.tlog GLOBAL_POSITION_INT" if n_agents <= 1 else "sitl_work/logs/*.BIN POS (per vehicle)",
            "missing": [] if traj else ["trajectory: telemetry log missing or gate not found"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "demo", "v2_replay.html"))
    ap.add_argument("--json", default="", help="also write the data as JSON here")
    ap.add_argument("--single-results", default=SOURCES[0][1])
    ap.add_argument("--multi-results", default=SOURCES[1][1])
    a = ap.parse_args()
    runs = []
    for label, base, pre in ((SOURCES[0][0], a.single_results, "v2"), (SOURCES[1][0], a.multi_results, "mu")):
        for arm in a.arms:
            for s in a.scenarios:
                d = os.path.join(base, f"{pre}-{arm}-{s}")
                if os.path.isfile(os.path.join(d, f"experiment_end_{pre}-{arm}-{s}.txt")):
                    print("building", d, flush=True)
                    runs.append(build_run(d, label, arm, s))
    data = {"generated_by": "dashboard/replay_v2_build.py", "runs": runs}
    if a.json:
        json.dump(data, open(a.json, "w"))
    tpl = open(os.path.join(ROOT, "dashboard", "static", "replay_v2.html")).read()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    open(a.out, "w").write(tpl.replace("/*__DATA__*/null", blob))
    print(f"wrote {a.out} ({len(runs)} runs, {os.path.getsize(a.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
