#!/usr/bin/env python3
"""
eval/level3_v2.py — Version 2 Level 3 runs: same held-out scenarios, checkpoints, thresholds, camera and fire settings as the frozen V1
final evaluation (eval/level3_pairs.py), with exactly two deliberate changes, both applied to EVERY arm:

  1. fire_model.clock = "run"     the fire follows run time, so a loaded fog no longer slows it (V1 fire-clock confound)
  2. runs are strictly sequential (no parallel slots; V1 ran 32 of 58 runs two at a time)

and one new factor, the planner:

  <arm>       reactive V1 planner (max(conf) placeholder)           e.g. A0, B2s1
  <arm>m      V2 log-odds map planner, parameters from eval/v2_map_params.json (calibration data only)   e.g. A0m, B2s1m
  baseline    no detector (identical to V1's baseline apart from the two changes above)

So V2-reactive vs V1 shows what the two harness fixes changed, and V2-map vs V2-reactive isolates the planner.

    python3 eval/level3_v2.py plan --out local_data/level3_v2/final
    python3 eval/level3_v2.py queue --dir local_data/level3_v2/final --python ~/venvs/yolo-cpu/bin/python   # resumable
"""
import argparse
import copy
import json
import os
import sys
import time
import traceback

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_scenarios as SC  # noqa: E402

MAP_PARAMS = os.path.join(ROOT, "eval", "v2_map_params.json")
PERCEPTION_ARMS = ["A0", "A1", "A2", "B2s0", "B2s1", "B2s2"]
ALL_ARMS = ["baseline"] + PERCEPTION_ARMS + [a + "m" for a in PERCEPTION_ARMS]
PLANNER_KEYS = ("mode", "sensitivity", "false_rate", "prior", "half_life_s", "l_min", "l_max", "p_go", "p_keep")


def base_arm(arm: str) -> str:
    return arm[:-1] if arm.endswith("m") and arm[:-1] in PERCEPTION_ARMS else arm


def make_config(base: dict, arm: str, scenario: dict, table: dict, params: dict) -> dict:
    cfg = L3.make_config(base, base_arm(arm), scenario, table)
    cfg["experiment_tag"] = f"v2-{arm}-{scenario['seed']}"
    cfg["fire_model"]["clock"] = "run"
    p = cfg["perception"]
    if arm.endswith("m") and base_arm(arm) != arm:
        ap = params["arms"][base_arm(arm)]
        if abs(float(ap["tau"]) - float(p["conf_threshold"])) > 1e-12:
            raise ValueError(f"{arm}: map params were computed at tau={ap['tau']}, config has {p['conf_threshold']}")
        p["planner"] = {"mode": "map", **{k: ap[k] for k in PLANNER_KEYS if k in ap}}
    else:
        p["planner"] = {"mode": "reactive"}
    return cfg


def strip(cfg: dict) -> dict:
    c = L3.strip_arm(cfg)
    c.get("perception", {}).pop("planner", None)
    return c


def plan(out: str, arms=None, seeds=None) -> list:
    arms = arms or ALL_ARMS
    sc = SC.load()
    table = L3.load_thresholds()
    params = json.load(open(MAP_PARAMS))
    base = L3.build_base(1)
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in sc["heldout"]:
        if seeds and s["seed"] not in seeds:
            continue
        cfgs = {a: make_config(base, a, s, table, params) for a in arms}
        ref = strip(next(iter(cfgs.values())))
        for a, c in cfgs.items():                          # paired: only arm keys and the planner may differ
            if strip(c) != ref:
                raise ValueError(f"{a} differs from the other arms beyond the perception arm / planner")
            path = os.path.join(out, f"{c['experiment_tag']}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            rows.append({"scenario": s["seed"], "arm": a, "config": path})
    # interleave: scenario-major, arms in a fixed rotating order, so a slow drift of the host affects all arms alike
    order = []
    for k, s in enumerate(sorted({r["scenario"] for r in rows})):
        rs = [r for r in rows if r["scenario"] == s]
        rot = k % len(rs)
        order += rs[rot:] + rs[:rot]
    json.dump({"version": "v2", "arms": arms, "runs": order, "scenarios_sha256": L3._sha(SC.PATH), "fire_sha256": L3._sha(L3.FIRE_PATH),
               "thresholds_sha256": L3._sha(L3.THR_PATH), "map_params_sha256": L3._sha(MAP_PARAMS), "git_commit": L3._git("rev-parse", "HEAD")},
              open(os.path.join(out, "matrix.json"), "w"), indent=1)
    return order


def done(out_dir: str) -> bool:
    return os.path.isdir(out_dir) and any(f.startswith("experiment_end_") for f in os.listdir(out_dir))


def queue(d: str, python: str, limit: int = 0) -> None:
    m = json.load(open(os.path.join(d, "matrix.json")))
    log = open(os.path.join(d, "queue.log"), "a")
    n_run = 0
    for r in m["runs"]:
        tag = os.path.splitext(os.path.basename(r["config"]))[0]
        out = os.path.join(d, "results", tag)
        if done(out):
            continue
        if limit and n_run >= limit:
            break
        for attempt in (1, 2):
            t0 = time.time()
            print(f"[v2] {time.strftime('%H:%M:%S')} start {tag} attempt {attempt}", flush=True, file=log)
            try:
                if os.path.isdir(out):
                    os.rename(out, f"{out}.stale{int(t0)}")
                meta = L3.run_one(r["config"], python, out, os.path.join(out, "sitl_work"))
                meta["attempt"] = attempt
                json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
                ok = done(out)
                print(f"[v2] {time.strftime('%H:%M:%S')} end {tag} ok={ok} wall={time.time() - t0:.0f}s", flush=True, file=log)
                if ok:
                    break
            except Exception as e:
                print(f"[v2] {time.strftime('%H:%M:%S')} FAIL {tag}: {e}\n{traceback.format_exc()}", flush=True, file=log)
                time.sleep(20)
        n_run += 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    q = sub.add_parser("queue")
    q.add_argument("--dir", required=True)
    q.add_argument("--python", default=sys.executable)
    q.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "plan":
        rows = plan(a.out, a.arms, a.seeds)
        print(f"wrote {len(rows)} configs to {a.out}")
    else:
        queue(a.dir, a.python, a.limit)


if __name__ == "__main__":
    main()
