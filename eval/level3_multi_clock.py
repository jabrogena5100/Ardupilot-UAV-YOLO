#!/usr/bin/env python3
"""
eval/level3_multi_clock.py — how fast SITL simulation time ran against fog's wall clock in each two-UAV run.

The fire spreads on fog's wall clock; the aircraft fly on SITL simulation time. When the host is loaded, SITL runs slower than wall
time, so a UAV gets less flying per second of fire. Per vehicle, this fits the same Theil-Sen line the replay page uses
(dashboard/replay_v2_build.fitted_dataflash: dataflash time of first entry into a cell -> fog's first-visit time of that cell by that
sysid). The slope is fog seconds per SITL second: 1.0 = real time, 1.02 = SITL 2% slow.

    ~/venv-dronekit/bin/python eval/level3_multi_clock.py --runs local_data/level3_multi/final/results \
        --out docs/experiments/level3_multi/sitl_clock_rate.csv
"""
import argparse
import collections
import csv
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "dashboard"))
import replay_v2_build as R  # noqa: E402


def family(arm):
    if arm == "patrol2":
        return arm
    return ("A" if arm.startswith("A") else "B") + arm[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    with open(a.out, "w", newline="", buffering=1) as fh:
        w = csv.writer(fh)
        w.writerow(["run", "family", "sys", "rate", "cells", "median_abs_s", "max_abs_s"])
        for d in sorted(glob.glob(os.path.join(a.runs, "mu-*"))):
            run = os.path.basename(d)
            args = json.load(open(os.path.join(d, "args.json")))
            lat0, lon0, N = float(args["origin_lat"]), float(args["origin_lon"]), int(args["grid_cells"])
            side = float(args["grid_miles"]) * 1609.344
            fr = [r for r in R.rows(R.one(d, "fog_cells_*.csv")) if r["visited"] == "1"]
            ff = {(int(r["i"]), int(r["j"])): (float(r["visited_first_t"]), int(r["visited_first_sys"] or 0)) for r in fr}
            n_bin = len(glob.glob(os.path.join(d, "sitl_work", "logs", "*.BIN")))
            if n_bin < 2:                          # one vehicle's log missing (its other log is truncated and makes pymavlink exit)
                print("SKIP", run, f"{n_bin} dataflash log(s)", flush=True)
                continue
            try:
                _, qc = R.fitted_dataflash(R.raw_dataflash(d, lat0, lon0), ff, N, side / N, side / 2)
            except BaseException as e:  # noqa: BLE001
                print("SKIP", run, repr(e), flush=True)
                continue
            for sid, q in sorted(qc.items()):
                row = [run, family(run.split("-")[1]), sid, q["rate"], q["cells"], q["median_abs_s"], q["max_abs_s"]]
                w.writerow(row)
                rows.append(row)
            print(run, qc, flush=True)
    g = collections.defaultdict(list)
    for r in rows:
        g[r[1]].append(r[3])
    for k in sorted(g):
        print(f"{k}: n={len(g[k])} mean={statistics.mean(g[k]):.4f} min={min(g[k]):.4f} max={max(g[k]):.4f}")


if __name__ == "__main__":
    main()
