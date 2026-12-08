#!/usr/bin/env python3
"""
demo_live.py - fly ONE two-UAV flight live and watch it in mission control (http://localhost:8080/live.html).

    python3 demo_live.py                          # Model A (synthetic-trained), shared map, "closer drone goes" per fire, scenario 2001
    python3 demo_live.py --model B                # Model B (real-trained, Boreal)
    python3 demo_live.py --model patrol           # no detector: two-drone lawnmower patrol
    python3 demo_live.py --dedup cell --scenario 2005
    python3 demo_live.py --dry-run                # check prerequisites, write nothing
    python3 demo_live.py --v3 --model C --scenario 4001   # Level 3 v3: stay on the fire, wind/fuel fire, random start square, 900 s
                                                          # (eval/level3_v3.make_config; models A, B, C = Model C seed 0, patrol)

The flight is built by the same code as the experiments (eval/level3_multi_fire.py make_config: 2 ArduPilot SITL copters, halves
partition, shared detector service, probability-map planner, calibration thresholds and map rates, run-clock fire, oracle off), for one
of the 8 held-out scenarios. Detector weights are model seed 0 of each family (A0 / B2s0). The page shows what the running system
reports; the numbers recorded for the same arm and scenario in the 104-flight experiment are shown next to it for comparison.

This is a DEMONSTRATION run: its outputs go to a new directory under local_data/demo_live/ and are never analysed as results.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval import level3_multi as M  # noqa: E402
from eval import level3_multi_fire as MF  # noqa: E402
M.make_config = MF._make   # importing MF swaps its make_config into M for its own queue; undo that here (this file calls MF.make_config directly)
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_scenarios as SC  # noqa: E402
from eval import level3_v2 as V2  # noqa: E402
from mission import partitions as PART  # noqa: E402
import run_fresh as RF  # noqa: E402

COLORS = ["#00e5ff", "#ff4fd8"]
HALF = {0: "west half", 1: "east half"}
RECORDED_CSV = os.path.join(ROOT, "docs", "experiments", "level3_multi_fire", "per_run.csv")
MODELS = {
    "A": {"arm": "A0", "label": "Model A", "sub": "synthetic-trained"},
    "B": {"arm": "B2s0", "label": "Model B", "sub": "real-trained (Boreal)"},
    "patrol": {"arm": None, "label": "Patrol", "sub": "no detector"},
    "C": {"arm": "C100s0", "label": "Model C", "sub": "real + synthetic (v3 only)"},
}
V3_RECORDED_CSV = os.path.join(ROOT, "docs", "experiments", "level3_v3", "per_run.csv")
DEDUP = {"fire": "closer drone goes, per fire", "cell": "closer drone goes, per square"}
TRUTH = [
    ["ArduPilot SITL:", "both drones are separate ArduCopter SITL instances. Position, altitude, heading and speed are MAVLink telemetry; "
     "trails are only positions received."],
    ["Detector:", "the camera frame is rendered from the drone's real position (2.5D: forest texture + smoke sprites) and run through the "
     "YOLOv8 checkpoint on this laptop's CPU. Its boxes become the detections and update the probability map."],
    ["Ground truth:", "the fire is a cellular-automaton model owned by the ground station. The drones never see it (oracle off). "
     "Detections are marked right or wrong against it the moment they arrive."],
    ["What the numbers are:", "a single live flight, shown for illustration. Results are the recorded experiments "
     "(docs/experiments/level3_multi_fire.md); detector flights vary by about a minute from run to run."],
]


def arm_of(model: str, dedup: str) -> str:
    a = MODELS[model]["arm"]
    return "patrol2" if a is None else a + ("F" if dedup == "fire" else "S")


def build_config_v3(model: str, scenario: int) -> dict:
    from eval import level3_v3 as V3
    from eval import level3_v3_scenarios as SC3
    sc = {s["seed"]: s for s in SC3.load()["heldout"]}
    if scenario not in sc:
        raise SystemExit(f"--v3 scenario must be one of the v3 held-out scenarios {sorted(sc)}")
    fire = json.load(open(V3.FIRE))
    arm = MODELS[model]["arm"] or "patrol2"
    cfg = V3.make_config(V3.base_config(fire), arm, sc[scenario], fire, V3.tau_table(), json.load(open(V3.MAP_PARAMS)))
    cfg["experiment_tag"] = f"live-{cfg['experiment_tag']}"
    return cfg


def build_config_v31(model: str, scenario: int) -> dict:
    from eval import level3_v3 as V3
    from eval import level3_v31 as V31
    allsc = V31.load_scenarios()
    sc = {s["seed"]: s for k in ("heldout", "calibration") for s in allsc[k] if s.get("flying", True)}   # practice maps for approval flights
    if scenario not in sc:
        raise SystemExit(f"--v31 scenario must be one of {sorted(sc)}")
    fire = json.load(open(V3.FIRE))
    arm = MODELS[model]["arm"] or "patrol2"
    cfg = V31.make_config(V31.base_config(fire), arm, sc[scenario], fire, V3.tau_table(), json.load(open(V3.MAP_PARAMS)))
    cfg["experiment_tag"] = f"live-{cfg['experiment_tag']}"
    return cfg


V31_RECORDED_CSV = os.path.join(ROOT, "docs", "experiments", "level3_v31", "per_run.csv")


def recorded_v3(arm: str, scenario: int, path: str = V3_RECORDED_CSV, cap: float = 900.0) -> dict:
    """As recorded(), for the v3 / v3.1 experiments (cap = flight length)."""
    from eval.level3_v3_analyze import FAMILY
    fam = FAMILY[arm]
    rows = [r for r in csv.DictReader(open(path)) if r["family"] == fam and int(r["scenario"]) == scenario] if os.path.exists(path) else []

    def mean(k, capped=False):
        v = [cap if (capped and r.get(k) in (None, "", "nan")) else float(r[k]) for r in rows if capped or r.get(k) not in (None, "", "nan")]
        return round(sum(v) / len(v), 3) if v else None
    det = fam != "patrol2"
    return {"family": fam, "n": len(rows), "cap_s": cap,
            "first_true_det_s": mean("first_true_det_s", True) if det else None,
            "first_true_det_censored": sum(1 for r in rows if r.get("first_true_det_s") in (None, "")) if det else None,
            "ign_first_visit_s": mean("ign_first_visit_s", True),
            "ign_first_visit_censored": sum(1 for r in rows if r.get("ign_first_visit_s") in (None, "")),
            "visited_frac": mean("visited_frac"), "burning_ever_seen": mean("burning_ever_seen"), "det_false": mean("det_false") if det else None, "source": os.path.relpath(path, ROOT)}


def build_config(model: str, dedup: str, scenario: int) -> dict:
    sc = {s["seed"]: s for s in SC.load()["heldout"]}
    if scenario not in sc:
        raise SystemExit(f"scenario must be one of the held-out scenarios {sorted(sc)}")
    params = json.load(open(V2.MAP_PARAMS))
    cfg = MF.make_config(M.base_config(), arm_of(model, dedup), sc[scenario], L3.load_thresholds(), params)
    cfg["experiment_tag"] = f"live-{cfg['experiment_tag']}"
    return cfg


CAP_S = 600.0


def recorded(arm: str, scenario: int, path: str = RECORDED_CSV) -> dict:
    """Mean over the recorded flights (3 model seeds; 1 for patrol) of this arm family in this scenario. Times use the experiment's
    convention: an event not observed by 600 s counts as 600 s (a lower bound), and the number of such flights is returned with it."""
    fam = "patrol2" if arm == "patrol2" else arm[0] + arm[-1]
    rows = [r for r in csv.DictReader(open(path)) if r["family"] == fam and int(r["scenario"]) == scenario] if os.path.exists(path) else []

    def mean(k, capped=False):
        v = [CAP_S if (capped and r.get(k) in (None, "", "nan")) else float(r[k]) for r in rows
             if capped or r.get(k) not in (None, "", "nan")]
        return round(sum(v) / len(v), 3) if v else None

    def censored(k):
        return sum(1 for r in rows if r.get(k) in (None, "", "nan"))
    det = fam != "patrol2"
    return {"family": fam, "n": len(rows), "cap_s": CAP_S,
            "first_true_det_s": mean("first_true_det_s", capped=True) if det else None,
            "first_true_det_censored": censored("first_true_det_s") if det else None,
            "ign_first_visit_s": mean("ign_first_visit_s", capped=True), "ign_first_visit_censored": censored("ign_first_visit_s"),
            "visited_frac": mean("visited_frac"), "burning_ever_seen": mean("burning_ever_seen"), "det_false": mean("det_false") if det else None, "source": os.path.relpath(path, ROOT)}


def build_meta(cfg: dict, model: str, dedup: str, scenario: int, v3: bool = False, v31: bool = False) -> dict:
    N = int(cfg["grid"]["cells"])
    uavs = []
    for k, ag in enumerate(cfg["agents"]):
        p = ag["partition"]
        uavs.append({"n": k + 1, "label": f"UAV {k + 1}", "sys": k + 1, "color": COLORS[k % 2], "region": HALF.get(p["id"], ""),
                     "cells": [list(c) for c in PART.allowed_cells(p["scheme"], N, p["id"], p["n"])]})
    arm = (MODELS[model]["arm"] or "patrol2") if v3 else arm_of(model, dedup)
    m = MODELS[model]
    perc = cfg["perception"]
    return {"origin": cfg["origin"], "miles": cfg["grid"]["miles"], "N": N, "uavs": uavs, "duration_s": cfg["fog_tracker"]["max_seconds"],
            "model": m["label"], "model_sub": m["sub"], "arm": arm, "scenario": scenario,
            "dedup": None if model == "patrol" else ("both drones share the fire equally" if v31 else DEDUP[dedup]), "perception": bool(perc.get("enabled")) and model != "patrol",
            "weights": os.path.basename(perc.get("weights", "")) if model != "patrol" else None,
            "conf_threshold": perc.get("conf_threshold") if model != "patrol" else None,
            "ignition": cfg["fire_model"].get("initial_ignitions"),
            "recorded": (recorded_v3(arm, scenario, V31_RECORDED_CSV, 600.0) if v31 else recorded_v3(arm, scenario)) if v3
            else recorded(arm, scenario), "version": "v3.1" if v31 else "v3" if v3 else "v2",
            "truth": TRUTH[:-1] + [[TRUTH[-1][0], TRUTH[-1][1].replace("level3_multi_fire.md", "level3_v31.md" if v31 else "level3_v3.md")]]
            if v3 else TRUTH}


def default_python() -> str:
    venv = os.path.expanduser("~/venvs/yolo-cpu/bin/python")
    return venv if os.path.exists(venv) else sys.executable


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="A")
    ap.add_argument("--dedup", choices=list(DEDUP), default="fire", help="'closer drone goes' decided per fire (default) or per square")
    ap.add_argument("--scenario", type=int, default=2001, help="held-out scenario seed (2001, 2002, 2004, 2005, 2006, 2012, 2014, 2015)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the page from outside a VM")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--python", default=default_python(), help="interpreter with ultralytics (default ~/venvs/yolo-cpu if present)")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--v3", action="store_true", help="fly a Level 3 v3 flight (TRACK, wind/fuel fire, random start, 900 s); scenario 4001 by default")
    ap.add_argument("--v31", action="store_true", help="fly a Level 3 v3.1 flight (fire starts in the middle, TRACK follows the spread, "
                    "both UAVs split the fire equally, 600 s); scenario 4001 by default")
    a = ap.parse_args()
    if a.v31:
        a.v3 = True
    if a.model == "C" and not a.v3:
        raise SystemExit("--model C is only available with --v3")
    if a.v3 and a.scenario == 2001:
        a.scenario = 4001
    cfg = (build_config_v31 if a.v31 else build_config_v3)(a.model, a.scenario) if a.v3 else build_config(a.model, a.dedup, a.scenario)
    problems = RF.preflight([], a.python)
    w = cfg["perception"].get("weights")
    if a.model != "patrol" and w and not os.path.exists(w if os.path.isabs(w) else os.path.join(ROOT, w)):
        problems.append(f"detector weights not found: {w} (see models/MODELS.md)")
    for port, what in ((a.port, "dashboard"), (M.PORT_DETECTOR, "detector service")):
        if not L3._port_free(port):
            problems.append(f"port {port} ({what}) is in use; stop the other process" + (" or use --port" if what == "dashboard" else ""))
    for p in problems:
        print(f"[live] PROBLEM: {p}", file=sys.stderr)
    if a.dry_run:
        print("[live] dry run: nothing started." + (" Fix the problems above first." if problems else " Prerequisites look fine."))
        return 1 if problems else 0
    if problems:
        return 2

    import yaml
    out = os.path.abspath(a.out or os.path.join(ROOT, "local_data", "demo_live", time.strftime("%Y%m%d-%H%M%S") + "-" + cfg["experiment_tag"]))
    os.makedirs(out, exist_ok=True)
    cfg_path = os.path.join(out, cfg["experiment_tag"] + ".yaml")
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)
    meta_path = os.path.join(out, "demo_meta.json")
    json.dump(build_meta(cfg, a.model, a.dedup, a.scenario, a.v3, a.v31), open(meta_path, "w"), indent=1)

    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}/live.html"
    dash = subprocess.Popen([sys.executable, os.path.join(ROOT, "dashboard", "server.py"), "--host", a.host, "--port", str(a.port),
                             "--demo-meta", meta_path], start_new_session=True)
    time.sleep(1.5)
    if dash.poll() is not None:
        print("[live] the dashboard failed to start; see the message above.", file=sys.stderr)
        return 2
    print(f"[live] LIVE DEMONSTRATION: {MODELS[a.model]['label']}, {DEDUP[a.dedup] if a.model != 'patrol' else 'patrol'}, scenario {a.scenario}\n"
          f"[live] open {url}   (Ctrl+C stops everything)\n"
          f"[live] about 2 min to boot, then {cfg['fog_tracker']['max_seconds']:.0f} s of mission (~12 min wall). Output: {out}", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    rc = 0
    try:
        res = os.path.join(out, "results")
        meta = M.run_one(cfg_path, a.python, res)
        json.dump(meta, open(os.path.join(res, "run_meta.json"), "w"), indent=1)
        print(f"[live] mission finished (fog exit {meta.get('fog_exit_code')}); SITL, agents and detector stopped. Files: {res}")
        print(f"[live] the page keeps showing the final state at {url} ; Ctrl+C to quit", flush=True)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[live] stopping ...")
    except RuntimeError as e:
        print(f"[live] FAILED: {e}\n[live] see {out}/results/{{fog,sitl,agent_A,detector_service}}.log", file=sys.stderr)
        rc = 1
    finally:
        try:
            os.killpg(os.getpgid(dash.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
