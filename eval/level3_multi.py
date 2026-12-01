#!/usr/bin/env python3
"""
eval/level3_multi.py — V2 multi-UAV runs: TWO UAVs, one shared probability map vs two private maps (docs/experiments/level3_multi.md).

Everything is the Level 3 v2 harness (eval/level3_v2.py: same 8 held-out scenarios, fire settings, camera, checkpoints, per-arm
thresholds and map parameters, run-clock fire, strictly sequential runs) with these multi-UAV settings, identical in every arm:
  * 2 UAVs (agents A, B; SITL instances 0 and 1), partition "halves" (UAV 0 west half, UAV 1 east half), grid_frontier coverage
  * map planner (perception.planner.mode = map, the calibrated per-arm s, f) and investigation de-duplication: a UAV skips a hot cell
    that a peer is already diverting to when the peer is closer (ties: lower sysid) — so the planner never sends both UAVs to one cell
  * one shared detector process per run (perception/detector_service.py) serving the arm's checkpoint to both UAVs: memory, not
    behaviour (its boxes are bit-identical to in-process inference; tests/test_v2_multi.py)

The factor:
  <arm>I   independent maps: each UAV fuses only its own frames (peer DETECTION / OBS ignored)       e.g. A0I, B2s1I
  <arm>S   shared map: every frame's footprint + hits is broadcast (OBS) and every UAV applies every frame   e.g. A0S, B2s1S
  patrol2  two UAVs, no detector

    python3 eval/level3_multi.py plan --out local_data/level3_multi/final
    python3 eval/level3_multi.py queue --dir local_data/level3_multi/final --python ~/venvs/yolo-cpu/bin/python   # resumable
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_scenarios as SC  # noqa: E402
from eval import level3_v2 as V2  # noqa: E402

N_UAV = 2
PORT_DETECTOR = 8770
MODEL_ARMS = ["A0", "A1", "A2", "B2s0", "B2s1", "B2s2"]
ALL_ARMS = ["patrol2"] + [m + s for m in MODEL_ARMS for s in ("I", "S")]


def model_arm(arm: str) -> str:
    return "baseline" if arm == "patrol2" else arm[:-1]


def make_config(base: dict, arm: str, scenario: dict, table: dict, params: dict) -> dict:
    m = model_arm(arm)
    cfg = V2.make_config(base, m if m == "baseline" else m + "m", scenario, table, params)
    cfg["experiment_tag"] = f"mu-{arm}-{scenario['seed']}"
    p = cfg["perception"]
    if m == "baseline":
        p["planner"] = {"mode": "reactive"}
    else:
        p["planner"]["share"] = "obs" if arm.endswith("S") else "none"
        p["planner"]["dedup_investigate"] = True
        p["detector_service"] = {"url": f"http://127.0.0.1:{PORT_DETECTOR}", "timeout_s": 60}
    return cfg


def base_config() -> dict:
    base = L3.build_base(N_UAV)
    for k, a in enumerate(base["agents"]):
        a["partition"] = {"scheme": "halves", "n": N_UAV, "id": k}
    return base


def strip(cfg: dict) -> dict:
    c = V2.strip(cfg)
    c.get("perception", {}).pop("detector_service", None)
    return c


def plan(out: str, arms=None, seeds=None) -> list:
    arms = arms or ALL_ARMS
    sc = SC.load()
    table = L3.load_thresholds()
    params = json.load(open(V2.MAP_PARAMS))
    base = base_config()
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in sc["heldout"]:
        if seeds and s["seed"] not in seeds:
            continue
        cfgs = {a: make_config(base, a, s, table, params) for a in arms}
        ref = strip(next(iter(cfgs.values())))
        for a, c in cfgs.items():
            if strip(c) != ref:
                raise ValueError(f"{a} differs from the other arms beyond the perception arm / planner")
            path = os.path.join(out, f"{c['experiment_tag']}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            rows.append({"scenario": s["seed"], "arm": a, "config": path})
    order = []
    for k, s in enumerate(sorted({r["scenario"] for r in rows})):
        rs = [r for r in rows if r["scenario"] == s]
        rot = k % len(rs)
        order += rs[rot:] + rs[:rot]
    json.dump({"version": "multi-v2", "n_uav": N_UAV, "arms": arms, "runs": order, "scenarios_sha256": L3._sha(SC.PATH),
               "fire_sha256": L3._sha(L3.FIRE_PATH), "thresholds_sha256": L3._sha(L3.THR_PATH), "map_params_sha256": L3._sha(V2.MAP_PARAMS),
               "git_commit": L3._git("rev-parse", "HEAD")}, open(os.path.join(out, "matrix.json"), "w"), indent=1)
    return order


def start_detector(cfg: dict, python: str, out_dir: str):
    p = cfg["perception"]
    if not p.get("enabled") or not p.get("detector_service"):
        return None
    w = p["weights"] if os.path.isabs(p["weights"]) else os.path.join(ROOT, p["weights"])
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "detector_service.log"), "w")
    proc = subprocess.Popen([python, "-u", os.path.join(ROOT, "perception", "detector_service.py"), "--weights", w,
                             "--conf", str(p["conf_threshold"]), "--imgsz", str(p.get("imgsz", 640)), "--port", str(PORT_DETECTOR),
                             "--threads", "2"] + (["--sha256", p["weights_sha256"]] if p.get("weights_sha256") else []),
                            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
    url = p["detector_service"]["url"]
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"detector service exited ({proc.returncode})")
        try:
            urllib.request.urlopen(url + "/info", timeout=2).read()
            return proc
        except OSError:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("detector service did not come up")


def stop_detector(proc) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_one(config: str, python: str, out: str) -> dict:
    cfg = yaml.safe_load(open(config))
    det = start_detector(cfg, python, out)
    try:
        return L3.run_one(config, python, out, os.path.join(out, "sitl_work"))
    finally:
        stop_detector(det)


def queue(d: str, python: str, limit: int = 0) -> None:
    m = json.load(open(os.path.join(d, "matrix.json")))
    log = open(os.path.join(d, "queue.log"), "a")
    n_run = 0
    for r in m["runs"]:
        tag = os.path.splitext(os.path.basename(r["config"]))[0]
        out = os.path.join(d, "results", tag)
        if V2.done(out):
            continue
        if limit and n_run >= limit:
            break
        for attempt in (1, 2):
            t0 = time.time()
            print(f"[mu] {time.strftime('%H:%M:%S')} start {tag} attempt {attempt}", flush=True, file=log)
            try:
                if os.path.isdir(out):
                    os.rename(out, f"{out}.stale{int(t0)}")
                meta = run_one(r["config"], python, out)
                meta["attempt"] = attempt
                json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
                ok = V2.done(out)
                print(f"[mu] {time.strftime('%H:%M:%S')} end {tag} ok={ok} wall={time.time() - t0:.0f}s", flush=True, file=log)
                if ok:
                    break
            except Exception as e:
                print(f"[mu] {time.strftime('%H:%M:%S')} FAIL {tag}: {e}\n{traceback.format_exc()}", flush=True, file=log)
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
