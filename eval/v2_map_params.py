#!/usr/bin/env python3
"""
eval/v2_map_params.py — per-arm parameters of the V2 log-odds map (mapping/probability_map.py), from CALIBRATION data only.

Inputs (both frozen before V2; no held-out scenario is read):
  eval/level3_thresholds.json   per-arm sweep on the 4 calibration scenarios (640 frames each arm), at the arm's frozen tau
  the frozen Level 3 camera      (120 m, 60 deg pitch, 78 deg HFOV, 1280x720) and grid (1 mile, 10x10) via sim/camera.py

Per-cell rates (Laplace-smoothed, so a perfect calibration score never becomes probability 0 or 1):
  sensitivity s = (recall * V + 1) / (V + 2)          V = visible frames; recall = share of them with >= 1 true detection
  false rate  f = (fp + 1) / (frames * k + 2)         k = mean cells inside the footprint per frame (Monte Carlo over poses)
  (f treats every in-view cell of every frame as one chance for a false hit, so it is a per-cell-per-frame rate.)

Fixed for every arm and written BEFORE any V2 run (the decision rule is not tuned on outcomes):
  prior 0.01, half-life 120 s, logit clamp [-6, 6], p_go 0.5, p_keep 0.25.

    python3 eval/v2_map_params.py            # writes eval/v2_map_params.json
    python3 eval/v2_map_params.py --check    # recompute and compare with the committed file
"""
import argparse
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.camera import Camera, CameraIntrinsics, CameraPose, GridSpec  # noqa: E402
from mapping.probability_map import ProbabilityMap  # noqa: E402

THR = os.path.join(ROOT, "eval", "level3_thresholds.json")
OUT = os.path.join(ROOT, "eval", "v2_map_params.json")
FIXED = {"prior": 0.01, "half_life_s": 120.0, "l_min": -6.0, "l_max": 6.0, "p_go": 0.5, "p_keep": 0.25}


def mean_footprint_cells(cam: dict, n_samples: int = 4000, seed: int = 0) -> float:
    grid = GridSpec.from_miles(1.0, 10)
    intr = CameraIntrinsics.from_fov(int(cam.get("width", 1280)), int(cam.get("height", 720)), float(cam["hfov_deg"]))
    rng = random.Random(seed)
    half = grid.half_side_m
    tot = 0
    for _ in range(n_samples):
        pose = CameraPose(rng.uniform(-half, half), rng.uniform(-half, half), float(cam["alt_m"]), rng.uniform(0, 360),
                          float(cam["pitch_deg"]))
        tot += len(Camera(intr, pose).cells_in_footprint(grid))
    return tot / n_samples


def row_at_tau(arm: dict) -> dict:
    tau = float(arm["tau"])
    for key in ("sweep_extended", "sweep"):
        for r in arm.get(key) or []:
            if abs(float(r["tau"]) - tau) < 1e-9:
                return r
    raise KeyError(f"no sweep row at tau={tau}")


def compute() -> dict:
    thr = json.load(open(THR))
    k = mean_footprint_cells(thr["camera"])
    arms = {}
    for name, arm in thr["arms"].items():
        r = row_at_tau(arm)
        V, frames, fp, rec = int(r["visible_frames"]), int(r["frames"]), int(r["fp"]), float(r["recall"])
        s = (rec * V + 1.0) / (V + 2.0)
        f = (fp + 1.0) / (frames * k + 2.0)
        pm = ProbabilityMap(10, s, f, prior=FIXED["prior"])
        arms[name] = dict(FIXED, tau=float(arm["tau"]), sensitivity=round(s, 6), false_rate=round(f, 6),
                          logodds_hit=round(pm.l_hit, 4), logodds_miss=round(pm.l_miss, 4),
                          hits_to_go=pm.hits_to_go(FIXED["p_go"]),
                          source={"recall": rec, "visible_frames": V, "fp": fp, "frames": frames})
    return {"description": __doc__.strip().splitlines()[0], "mean_footprint_cells": round(k, 4),
            "inputs": {"thresholds": "eval/level3_thresholds.json", "calibration_scenarios": thr["calibration_scenarios"]},
            "fixed": FIXED, "arms": arms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = compute()
    if a.check:
        old = json.load(open(OUT))
        ok = old == json.loads(json.dumps(out))
        print("v2_map_params.json matches" if ok else "v2_map_params.json DIFFERS from a fresh computation")
        sys.exit(0 if ok else 1)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"mean footprint cells k = {out['mean_footprint_cells']}")
    for n, a_ in out["arms"].items():
        print(f"{n}: tau={a_['tau']} s={a_['sensitivity']:.4f} f={a_['false_rate']:.5f} "
              f"hit {a_['logodds_hit']:+.2f} miss {a_['logodds_miss']:+.2f} -> {a_['hits_to_go']} hit(s) to investigate")


if __name__ == "__main__":
    main()
