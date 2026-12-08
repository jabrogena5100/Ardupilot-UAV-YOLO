#!/usr/bin/env python3
"""
eval/level3_v31.py — Level 3 v3.1 runs (pre-registration: docs/experiments/level3_v31.md).

v3.1 = v3 (eval/level3_v3.py) with three changes, everything else identical (fire settings, map rule `unconfirmed`, per-arm checkpoints,
tau, s, f, arms, batches, agent seeds, the 8 held-out maps' fuel and wind):
  1. TRACK probes the fire's neighbours (track_probe, 8 s dwell) so the spread reaches the map and the UAV follows it.
  2. Both UAVs go to every fire (no investigation de-duplication) and split it equally (track_split): candidates sorted along the
     fire's longer extent, UAV k takes the k-th half (owner after the pilots: "it has to be equal"). The own-half variant
     (track_own_half, dedup_scope "half") was piloted first and left one UAV idle when the fire stayed in the other half.
  3. The fire starts in the middle: the start square is drawn (fixed by seed) from the burnable cells of the centre 2 x 2 block
     (i, j in 4..5), which straddles the two halves; if none can burn, from the centre 4 x 4 block. Flight length T = 600 s.
  4. (after the pilots) every arm holds over take-off until the run starts, then flies 140 m into its own half, faces the centre and
     holds ~3 frames (start look; replaced a 360-degree scan that missed the fire in pilot 4); TRACK counts a waypoint done after 2
     camera looks at it (docs/experiments/level3_v31.md section 5). Analysis: eval/level3_v31_analyze.py (fire-focused measures).

    python3 eval/level3_v31.py scenarios                       # write / verify eval/level3_v31_scenarios.json
    python3 eval/level3_v31.py plan --split heldout --out local_data/level3_v31/final
    python3 eval/level3_v31.py plan --split calibration --seeds 3001 --arms A0 --out local_data/level3_v31/pilot
    python3 eval/level3_v31.py queue --dir local_data/level3_v31/final --python ~/venvs/yolo-cpu/bin/python      # resumable
"""
import argparse
import copy
import json
import os
import random
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_pairs as L3  # noqa: E402
from eval import level3_v3 as V3  # noqa: E402
from eval import level3_v3_scenarios as SC3  # noqa: E402
from wildfire_sim import FUEL_NONE  # noqa: E402

T_S = 600
START_LOOK_M = 140.0  # hold until the run starts, then look at the centre from 140 m inside our own half for 3 frames (after pilot 4;
                      # the 24 s 360-degree scan of pilots 2-4 saw a fresh centre fire in pilot 2 but missed it in pilot 4)
SCEN_PATH = os.path.join(ROOT, "eval", "level3_v31_scenarios.json")
# both UAVs work every fire and split it equally (owner, after watching pilot flights: "it has to be equal"); no per-half restriction
TRACK31 = dict(V3.TRACK, track_probe=True, track_probe_dwell_s=8.0, track_own_half=False, track_split=True)
N = SC3.N


def centre_start(scen: dict) -> list:
    fuel = scen["fuel"]
    for block in (range(4, 6), range(3, 7)):
        cand = [(i, j) for i in block for j in block if fuel[i * N + j] != str(FUEL_NONE)]
        if cand:
            return list(random.Random(f"v31-centre-{scen['seed']}").choice(sorted(cand)))
    raise ValueError(f"scenario {scen['seed']}: no burnable centre cell")


def build_scenarios() -> dict:
    sc = SC3.load()
    out = {}
    for split in ("calibration", "heldout"):
        out[split] = [dict(s, ignitions=[centre_start(s)], v3_ignitions=s["ignitions"]) for s in sc[split]]
    return out


def load_scenarios() -> dict:
    return json.load(open(SCEN_PATH))


def make_config(base, arm, scen, fire, taus, params):
    cfg = V3.make_config(base, arm, scen, fire, taus, params)
    cfg["experiment_tag"] = f"v31-{arm}-{scen['seed']}"
    cfg["perception"]["start_look_m"] = START_LOOK_M          # every arm, patrol included
    pl = cfg["perception"].get("planner") or {}
    if pl.get("mode") == "map":
        pl.update(TRACK31)
        pl["dedup_investigate"] = False            # both UAVs go to the fire; TRACK splits it between them
    return cfg


def base_config(fire: dict) -> dict:
    base = V3.base_config(fire)
    base["timing"]["max_seconds"] = T_S
    base["fog_tracker"]["max_seconds"] = T_S
    return base


def plan(out: str, split: str = "heldout", arms=None, seeds=None) -> list:
    arms = arms or V3.ALL_ARMS
    scens = [s for s in load_scenarios()[split] if s.get("flying", True) and (not seeds or s["seed"] in seeds)]
    if split == "calibration":
        SC3.require_calibration([s["seed"] for s in scens])
    fire = json.load(open(V3.FIRE))
    params = json.load(open(V3.MAP_PARAMS))
    taus = V3.tau_table()
    base = base_config(fire)
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in scens:
        cfgs = {a: make_config(base, a, s, fire, taus, params) for a in arms}
        ref = V3.strip(next(iter(cfgs.values())))
        for a, c in cfgs.items():
            if V3.strip(c) != ref:
                raise ValueError(f"{a} differs from the other arms beyond the perception arm / planner")
            path = os.path.join(out, f"{c['experiment_tag']}.yaml")
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            rows.append({"scenario": s["seed"], "arm": a, "batch": 1 if a in V3.BATCH1 else 2, "config": path})
    order = []
    for batch in (1, 2):
        for k, sd in enumerate(sorted({r["scenario"] for r in rows})):
            rs = [r for r in rows if r["scenario"] == sd and r["batch"] == batch]
            if rs:
                rot = k % len(rs)
                order += rs[rot:] + rs[:rot]
    json.dump({"version": "v3.1", "split": split, "arms": arms, "runs": order, "T_s": T_S, "scenarios_sha256": L3._sha(SCEN_PATH),
               "fire_sha256": L3._sha(V3.FIRE), "map_params_sha256": L3._sha(V3.MAP_PARAMS), "git_commit": L3._git("rev-parse", "HEAD")},
              open(os.path.join(out, "matrix.json"), "w"), indent=1)
    return order


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scenarios")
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
    if a.cmd == "scenarios":
        sc = build_scenarios()
        if os.path.exists(SCEN_PATH):
            if load_scenarios() != json.loads(json.dumps(sc)):
                sys.exit("pinned v3.1 scenario file differs from a regeneration: refusing to overwrite it")
            print("verified")
        else:
            json.dump(sc, open(SCEN_PATH, "w"), indent=1)
            print("wrote", SCEN_PATH)
        for s in sc["heldout"]:
            print(s["seed"], "start", s["ignitions"], "(v3 start", s["v3_ignitions"], ")")
    elif a.cmd == "plan":
        print(f"wrote {len(plan(a.out, a.split, a.arms, a.seeds))} configs to {a.out}")
    else:
        V3.queue(a.dir, a.python, a.limit)        # same resumable queue; run tags carry the v31 prefix


if __name__ == "__main__":
    main()
