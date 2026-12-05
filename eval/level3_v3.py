#!/usr/bin/env python3
"""
eval/level3_v3.py — Level 3 v3 runs (pre-registration: docs/experiments/level3_v3.md).

Two UAVs (halves partition), shared map (OBS), per-fire de-duplication, one shared detector service per run, map planner WITHOUT time
decay (eval/v3_map_params.json), TRACK on; v3 fire (eval/level3_v3_fire.json: wind, fuel map, embers, varied burn), v3 scenarios
(eval/level3_v3_scenarios.json: random start squares), T = 900 s, fog pose logging. Per-arm checkpoints and tau unchanged from V2/V2c.

Arms:  batch 1  patrol2 (no detector), A0 A1 A2, B2s0 B2s1 B2s2, C100s0 C100s1 C100s2
       batch 2  C10s0 C10s1 C10s2, R10s0 R10s1
One queue: every batch-1 run before any batch-2 run; within a batch scenario-major with a rotating arm order. Strictly sequential.

    python3 eval/level3_v3.py plan --split heldout --out local_data/level3_v3/final
    python3 eval/level3_v3.py plan --split calibration --seeds 3001 --arms patrol2 A0 B2s0 C100s0 R10s1 --out local_data/level3_v3/pilot
    python3 eval/level3_v3.py queue --dir local_data/level3_v3/final --python ~/venvs/yolo-cpu/bin/python      # resumable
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
from eval import level3_multi as M  # noqa: E402
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_v2 as V2  # noqa: E402
from eval import level3_v2c as V2C  # noqa: E402,F401  (registers the C/R checkpoints in L3.ARMS)
from eval import level3_v3_fire_calibration as FC  # noqa: E402
from eval import level3_v3_scenarios as SC3  # noqa: E402

FIRE = os.path.join(ROOT, "eval", "level3_v3_fire.json")
MAP_PARAMS = os.path.join(ROOT, "eval", "v3_map_params.json")
THR_V2C = os.path.join(ROOT, "eval", "level3_v2c_thresholds.json")
BATCH1 = ["patrol2", "A0", "A1", "A2", "B2s0", "B2s1", "B2s2", "C100s0", "C100s1", "C100s2"]
BATCH2 = ["C10s0", "C10s1", "C10s2", "R10s0", "R10s1"]
ALL_ARMS = BATCH1 + BATCH2
TRACK = {"track": True, "track_link": 2, "track_dwell_s": 16.0, "track_standoff_m": 70.0, "track_arrive_m": 8.0}
PLANNER_KEYS = ("sensitivity", "false_rate", "prior", "half_life_s", "l_min", "l_max", "p_go", "p_keep", "decay_mode", "confirm_hits")


def tau_table() -> dict:
    t = {a: float(v["tau"]) for a, v in L3.load_thresholds().items()}
    t.update({a: float(v["tau"]) for a, v in json.load(open(THR_V2C))["arms"].items()})
    return t


def base_config(fire: dict) -> dict:
    base = M.base_config()                                  # 2 agents, halves partition, V2 camera / vehicle / perception defaults
    T = int(fire["T_s"])
    base["timing"]["max_seconds"] = T
    base["fog_tracker"]["max_seconds"] = T
    base["fog_tracker"]["log_pose"] = True
    gate = base["fire_model"]["start_gate"]
    base["fire_model"] = {"start_gate": gate}               # filled per scenario
    return base


def make_config(base: dict, arm: str, scen: dict, fire: dict, taus: dict, params: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["experiment_tag"] = f"v3-{arm}-{scen['seed']}"
    gate = cfg["fire_model"]["start_gate"]
    cfg["fire_model"] = dict(FC.fire_model(fire, scen), start_gate=gate)
    p = cfg["perception"]
    p["camera_service"]["scenario_seed"] = int(scen["seed"])
    for k in L3.ARM_KEYS:
        p.pop(k, None)
    for k, a in enumerate(cfg["agents"]):                   # agent seeds from the scenario, never from the arm
        a["seed"] = int(scen["seed"]) * 100 + k + 1
    if arm == "patrol2":
        p["enabled"], p["model_tag"], p["conf_threshold"] = False, "baseline", L3.DEFAULT_TAU
        p["planner"] = {"mode": "reactive"}
        return cfg
    ap = params["arms"][arm]
    if abs(float(ap["tau"]) - taus[arm]) > 1e-12:
        raise ValueError(f"{arm}: map params at tau={ap['tau']}, threshold table {taus[arm]}")
    p["enabled"] = True
    p["weights"], p["model_tag"] = L3.ARMS[arm]
    p["conf_threshold"] = taus[arm]
    p["planner"] = {"mode": "map", **{k: ap[k] for k in PLANNER_KEYS if k in ap}, "share": "obs", "dedup_investigate": True,
                    "dedup_scope": "fire", **TRACK}
    p["detector_service"] = {"url": f"http://127.0.0.1:{M.PORT_DETECTOR}", "timeout_s": 60}
    return cfg


def strip(cfg: dict) -> dict:
    c = L3.strip_arm(cfg)
    c.get("perception", {}).pop("planner", None)
    c.get("perception", {}).pop("detector_service", None)
    return c


def plan(out: str, split: str = "heldout", arms=None, seeds=None) -> list:
    arms = arms or ALL_ARMS
    sc = SC3.load()
    scens = [s for s in sc[split] if s.get("flying", True) and (not seeds or s["seed"] in seeds)]
    if split == "calibration":
        SC3.require_calibration([s["seed"] for s in scens])
    fire = json.load(open(FIRE))
    params = json.load(open(MAP_PARAMS))
    taus = tau_table()
    base = base_config(fire)
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in scens:
        cfgs = {a: make_config(base, a, s, fire, taus, params) for a in arms}
        ref = strip(next(iter(cfgs.values())))
        for a, c in cfgs.items():
            if strip(c) != ref:
                raise ValueError(f"{a} differs from the other arms beyond the perception arm / planner")
            path = os.path.join(out, f"{c['experiment_tag']}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            rows.append({"scenario": s["seed"], "arm": a, "batch": 1 if a in BATCH1 else 2, "config": path})
    order = []
    for batch in (1, 2):
        for k, s in enumerate(sorted({r["scenario"] for r in rows})):
            rs = [r for r in rows if r["scenario"] == s and r["batch"] == batch]
            if rs:
                rot = k % len(rs)
                order += rs[rot:] + rs[:rot]
    json.dump({"version": "v3", "split": split, "arms": arms, "runs": order, "scenarios_sha256": L3._sha(SC3.PATH),
               "fire_sha256": L3._sha(FIRE), "map_params_sha256": L3._sha(MAP_PARAMS), "thresholds_sha256": L3._sha(L3.THR_PATH),
               "thresholds_v2c_sha256": L3._sha(THR_V2C), "git_commit": L3._git("rev-parse", "HEAD")},
              open(os.path.join(out, "matrix.json"), "w"), indent=1)
    return order


def queue(d: str, python: str, limit: int = 0) -> None:
    m = json.load(open(os.path.join(d, "matrix.json")))
    log = open(os.path.join(d, "queue.log"), "a")
    stop = os.path.join(d, "STOP")
    n_run = 0
    for r in m["runs"]:
        if os.path.exists(stop):
            print(f"[v3] {time.strftime('%H:%M:%S')} STOP file present; not starting another run", flush=True, file=log)
            return
        tag = os.path.splitext(os.path.basename(r["config"]))[0]
        out = os.path.join(d, "results", tag)
        if V2.done(out):
            continue
        if limit and n_run >= limit:
            break
        for attempt in (1, 2):
            t0 = time.time()
            print(f"[v3] {time.strftime('%Y-%m-%d %H:%M:%S')} start {tag} batch {r['batch']} attempt {attempt}", flush=True, file=log)
            try:
                if os.path.isdir(out):
                    os.rename(out, f"{out}.stale{int(t0)}")
                meta = M.run_one(r["config"], python, out)
                meta.update({"attempt": attempt, "fire_v3_sha256": L3._sha(FIRE), "scenarios_v3_sha256": L3._sha(SC3.PATH),
                             "map_params_v3_sha256": L3._sha(MAP_PARAMS)})
                json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
                ok = V2.done(out)
                print(f"[v3] {time.strftime('%Y-%m-%d %H:%M:%S')} end {tag} ok={ok} wall={time.time() - t0:.0f}s", flush=True, file=log)
                if ok:
                    break
            except Exception as e:
                print(f"[v3] {time.strftime('%H:%M:%S')} FAIL {tag}: {e}\n{traceback.format_exc()}", flush=True, file=log)
                time.sleep(20)
        n_run += 1
    print(f"[v3] {time.strftime('%Y-%m-%d %H:%M:%S')} queue finished", flush=True, file=log)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="heldout", choices=["heldout", "calibration"])
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    q = sub.add_parser("queue")
    q.add_argument("--dir", required=True)
    q.add_argument("--python", default=sys.executable)
    q.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "plan":
        rows = plan(a.out, a.split, a.arms, a.seeds)
        print(f"wrote {len(rows)} configs to {a.out}")
    else:
        queue(a.dir, a.python, a.limit)


if __name__ == "__main__":
    main()
