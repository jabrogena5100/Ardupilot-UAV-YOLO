#!/usr/bin/env python3
"""
eval/level3_v2c.py — Level 3 v2c: do the data-efficiency checkpoints (real + synthetic "mixed" training) change autonomous monitoring?
Pre-registration: docs/experiments/level3_v2c.md. Single UAV, V2 map planner, everything else as Level 3 v2 (eval/level3_v2.py).

New arms (checkpoints from local_data/v2_dataeff/eval1, hashes in models/MODELS.md and perception/detector.KNOWN_SHA256):
  C100s0-2   mixed_r100_seed0-2   all real Boreal v2 training clips + synth_smoke_v1 train   ("Model C")
  C10s0-2    mixed_r10_seed0-2    10% of the real clips (2 clips) + synth_smoke_v1 train
  R10s0-1    real_r10_seed0-1     the same 10% of real clips only (seed 2 was not completed and does not exist)
Reference arms re-run in the same queue (same code, same day): baseline (no detector) and B2s0-2 (Model B v2) with the map planner.

Stages (all calibration work uses ONLY the cached calibration frames, local_data/level3/calibration; held-out seeds are refused):
  detect   each new checkpoint at detector floor 0.01 over the 640 cached calibration frames -> <cal>/dets_<arm>_floor001.json
  select   the frozen rule (argmax F0.5, ties to the higher tau) on the extended grid 0.01-0.70 (eval/level3_boundary_check.TAUS_EXT,
           the grid Model B ended on) -> eval/level3_v2c_thresholds.json
  params   map rates with the frozen formula of eval/v2_map_params.py -> eval/v2c_map_params.json
  plan / queue   as eval/level3_v2.py (resumable, strictly sequential, scenario-major rotating arm order)

    python3 eval/level3_v2c.py detect --python ~/venvs/yolo-cpu/bin/python     # ~5 min per checkpoint on CPU
    python3 eval/level3_v2c.py select && python3 eval/level3_v2c.py params
    python3 eval/level3_v2c.py plan --out local_data/level3_v2c/final
    python3 eval/level3_v2c.py queue --dir local_data/level3_v2c/final --python ~/venvs/yolo-cpu/bin/python
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_scenarios as SC  # noqa: E402
from eval import level3_v2 as V2  # noqa: E402

E = "local_data/v2_dataeff/eval1"
NEW = {
    "C100s0": (f"{E}/mixed_r100_seed0.pt", "mixed_r100_seed0"),
    "C100s1": (f"{E}/mixed_r100_seed1.pt", "mixed_r100_seed1"),
    "C100s2": (f"{E}/mixed_r100_seed2.pt", "mixed_r100_seed2"),
    "C10s0": (f"{E}/mixed_r10_seed0.pt", "mixed_r10_seed0"),
    "C10s1": (f"{E}/mixed_r10_seed1.pt", "mixed_r10_seed1"),
    "C10s2": (f"{E}/mixed_r10_seed2.pt", "mixed_r10_seed2"),
    "R10s0": (f"{E}/real_r10_seed0.pt", "real_r10_seed0"),
    "R10s1": (f"{E}/real_r10_seed1.pt", "real_r10_seed1"),
}
REF = ["B2s0", "B2s1", "B2s2"]
ALL_ARMS = ["baseline"] + [a + "m" for a in REF] + [a + "m" for a in NEW]
CAL = os.path.join(ROOT, "local_data", "level3", "calibration")
THR_OUT = os.path.join(ROOT, "eval", "level3_v2c_thresholds.json")
PAR_OUT = os.path.join(ROOT, "eval", "v2c_map_params.json")
FLOOR = 0.01

L3.ARMS.update(NEW)                                   # registry used by L3.make_config / run_one
for _a in NEW:
    if _a not in V2.PERCEPTION_ARMS:
        V2.PERCEPTION_ARMS.append(_a)                 # so V2.base_arm("C100s0m") == "C100s0"


def detect_one(arm):
    """One checkpoint, one process (2 GB host). Same projection and anchor as eval/level3_boundary_check.detect."""
    import cv2
    from eval import level3_calibrate_detector as CD
    from perception import detector as D
    from sim.camera import Camera, CameraIntrinsics, GridSpec
    from sim.frame_synth import CameraSpec
    dp = os.path.join(CAL, f"dets_{arm}_floor001.json")
    if os.path.exists(dp):
        return
    recs = [json.loads(line) for line in open(os.path.join(CAL, "records.jsonl")) if line.strip()]
    SC.require_calibration([r["scenario"] for r in recs])
    g, spec = GridSpec.from_miles(1.0, 10), CameraSpec()
    w = os.path.join(ROOT, NEW[arm][0])
    D.verify_weights(w, None)
    pr = D.make_ultralytics_predictor(w, FLOOR)
    t0, out = time.time(), []
    for r in recs:
        img = cv2.imread(os.path.join(CAL, "img", r["img"]))
        cam = Camera.from_pose(type("P", (), {"lat": r["pose"]["lat"], "lon": r["pose"]["lon"], "alt": CD.ALT,
                                              "heading_deg": r["pose"]["heading_deg"]})(),
                               CameraIntrinsics(img.shape[1], img.shape[0], spec.hfov_deg), CD.LAT0, CD.LON0, spec.pitch_deg)
        out.append([{"conf": float(c), "cell": D.box_cell([float(v) for v in b], cam, g, "bottom_center")} for b, c in pr(img)])
    json.dump(out, open(dp + ".tmp", "w"))
    os.replace(dp + ".tmp", dp)
    print(f"[v2c detect] {arm} {len(recs)} frames {time.time() - t0:.0f}s", flush=True)


def select():
    from eval import level3_boundary_check as BC
    from eval import level3_calibrate_detector as CD
    d = json.load(open(os.path.join(CAL, "frames.json")))
    SC.require_calibration(d["scenarios"])
    out = {"rule": "frozen Level 3 rule (eval/level3_calibrate_detector.py): tau = argmax F0.5 = 1.25PR/(0.25P+R), ties -> higher tau; "
                   "max F0.5 = 0 -> UNUSABLE, tau 0.70. Grid fixed before any v2c checkpoint was scored: the extended grid of amendment 1 "
                   "(eval/level3_boundary_check.TAUS_EXT), detector floor 0.01, the cached calibration frames.",
           "grid": BC.TAUS_EXT, "floor": FLOOR, "calibration_scenarios": d["scenarios"],
           "camera": {"pitch_deg": d["pitch_deg"], "hfov_deg": d["hfov_deg"], "alt_m": d["alt_m"]}, "fire": d["fire"], "arms": {}}
    for a in NEW:
        dets = json.load(open(os.path.join(CAL, f"dets_{a}_floor001.json")))
        frames = [dict(f, dets={a: dets[k]}) for k, f in enumerate(d["frames"])]
        sweep = [CD.metrics(frames, a, t) for t in BC.TAUS_EXT]
        best = max(sweep, key=lambda r: (r["f0.5"], r["tau"]))
        usable = best["f0.5"] > 0
        out["arms"][a] = {"tau": best["tau"] if usable else 0.70, "usable": usable, "sweep": sweep}
        print(f"{a}: tau={out['arms'][a]['tau']} usable={usable} P={best['precision']} R={best['recall']} F0.5={best['f0.5']} "
              f"fp/frame={best['fp_per_frame']} empty-alarm={best['empty_frame_alarm_rate']}")
    json.dump(out, open(THR_OUT, "w"), indent=1)
    print("wrote", THR_OUT)


def params():
    from eval import v2_map_params as MP
    from mapping.probability_map import ProbabilityMap
    thr = json.load(open(THR_OUT))
    k = MP.mean_footprint_cells(thr["camera"])
    arms = {}
    for name, arm in thr["arms"].items():
        r = MP.row_at_tau(arm)
        V, frames, fp, rec = int(r["visible_frames"]), int(r["frames"]), int(r["fp"]), float(r["recall"])
        s = (rec * V + 1.0) / (V + 2.0)
        f = (fp + 1.0) / (frames * k + 2.0)
        pm = ProbabilityMap(10, s, f, prior=MP.FIXED["prior"])
        arms[name] = dict(MP.FIXED, tau=float(arm["tau"]), sensitivity=round(s, 6), false_rate=round(f, 6),
                          logodds_hit=round(pm.l_hit, 4), logodds_miss=round(pm.l_miss, 4), hits_to_go=pm.hits_to_go(MP.FIXED["p_go"]),
                          source={"recall": rec, "visible_frames": V, "fp": fp, "frames": frames})
        print(f"{name}: tau={arm['tau']} s={s:.4f} f={f:.5f} -> {arms[name]['hits_to_go']} hit(s) to investigate")
    json.dump({"description": "eval/level3_v2c.py params — same formula and fixed values as eval/v2_map_params.py, v2c checkpoints",
               "mean_footprint_cells": round(k, 4), "inputs": {"thresholds": "eval/level3_v2c_thresholds.json",
                                                              "calibration_scenarios": thr["calibration_scenarios"]},
               "fixed": MP.FIXED, "arms": arms}, open(PAR_OUT, "w"), indent=1)
    print("wrote", PAR_OUT)


def tables():
    t = dict(L3.load_thresholds())
    t.update(json.load(open(THR_OUT))["arms"])
    p = json.load(open(V2.MAP_PARAMS))
    p["arms"].update(json.load(open(PAR_OUT))["arms"])
    return t, p


def make_config(base, arm, scenario, table, params):
    cfg = V2.make_config(base, arm, scenario, table, params)
    cfg["experiment_tag"] = f"v2c-{arm}-{scenario['seed']}"
    return cfg


def plan(out):
    sc = SC.load()
    table, params = tables()
    base = L3.build_base(1)
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in sc["heldout"]:
        arms = [a for a in ALL_ARMS]
        cfgs = {a: make_config(base, a, s, table, params) for a in arms}
        ref = V2.strip(next(iter(cfgs.values())))
        for a, c in cfgs.items():
            if V2.strip(c) != ref:
                raise ValueError(f"{a} differs from the other arms beyond the perception arm / planner")
            path = os.path.join(out, f"{c['experiment_tag']}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            rows.append({"scenario": s["seed"], "arm": a, "config": path})
    order = []
    for k, s in enumerate(sorted({r["scenario"] for r in rows})):
        rs = [r for r in rows if r["scenario"] == s]
        rot = k % len(rs)
        order += rs[rot:] + rs[:rot]
    json.dump({"version": "v2c", "arms": ALL_ARMS, "runs": order, "scenarios_sha256": L3._sha(SC.PATH), "fire_sha256": L3._sha(L3.FIRE_PATH),
               "thresholds_sha256": L3._sha(L3.THR_PATH), "v2c_thresholds_sha256": L3._sha(THR_OUT), "map_params_sha256": L3._sha(V2.MAP_PARAMS),
               "v2c_map_params_sha256": L3._sha(PAR_OUT), "git_commit": L3._git("rev-parse", "HEAD")},
              open(os.path.join(out, "matrix.json"), "w"), indent=1)
    print(f"planned {len(order)} runs in {out}")
    return order


def queue(d, python):
    m = json.load(open(os.path.join(d, "matrix.json")))
    log = open(os.path.join(d, "queue.log"), "a")
    for r in m["runs"]:
        tag = os.path.splitext(os.path.basename(r["config"]))[0]
        out = os.path.join(d, "results", tag)
        if V2.done(out):
            continue
        for attempt in (1, 2):
            t0 = time.time()
            print(f"[v2c] {time.strftime('%H:%M:%S')} start {tag} attempt {attempt}", flush=True, file=log)
            try:
                if os.path.isdir(out):
                    os.rename(out, f"{out}.stale{int(t0)}")
                meta = L3.run_one(r["config"], python, out, os.path.join(out, "sitl_work"))
                meta["attempt"] = attempt
                json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
                ok = V2.done(out)
                print(f"[v2c] {time.strftime('%H:%M:%S')} end {tag} ok={ok} wall={time.time() - t0:.0f}s", flush=True, file=log)
                if ok:
                    break
            except Exception as e:
                print(f"[v2c] {time.strftime('%H:%M:%S')} FAIL {tag}: {e}\n{traceback.format_exc()}", flush=True, file=log)
                time.sleep(20)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detect")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--arm")
    sub.add_parser("select")
    sub.add_parser("params")
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--dir", required=True)
    q.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    if a.cmd == "detect":
        if a.arm:
            detect_one(a.arm)
        else:                                         # one subprocess per checkpoint: only one model resident at a time
            for arm in NEW:
                subprocess.run([a.python, os.path.abspath(__file__), "detect", "--arm", arm], check=True, cwd=ROOT)
    elif a.cmd == "select":
        select()
    elif a.cmd == "params":
        params()
    elif a.cmd == "plan":
        plan(a.out)
    else:
        queue(a.dir, a.python)


if __name__ == "__main__":
    main()
