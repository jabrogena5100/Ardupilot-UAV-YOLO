#!/usr/bin/env python3
"""
eval/level3_multi_fire.py — two UAVs, shared map: "closer UAV goes" decided per FIRE instead of per cell (docs/experiments/level3_multi_fire.md).

Everything is the Level 3 multi harness (eval/level3_multi.py: 2 UAVs, halves partition, shared detector service, map planner, same 8
held-out scenarios and per-arm thresholds / map rates). The factor:
  <arm>S   shared map, de-duplication per cell (dedup_scope: cell) = the Level 3 multi shared arm, re-flown in this queue   e.g. A0S
  <arm>F   shared map, de-duplication per fire (dedup_scope: fire, hold = investigate cooldown 60 s)                       e.g. A0F
  patrol2  two UAVs, no detector (reproducibility reference)

    python3 eval/level3_multi_fire.py plan --out local_data/level3_multi_fire/final
    python3 eval/level3_multi_fire.py queue --dir local_data/level3_multi_fire/final --python ~/venvs/yolo-cpu/bin/python   # resumable
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_multi as M  # noqa: E402

ALL_ARMS = ["patrol2"] + [m + s for m in M.MODEL_ARMS for s in ("S", "F")]
_make = M.make_config


def make_config(base, arm, scenario, table, params):
    shared = arm if arm == "patrol2" else arm[:-1] + "S"
    cfg = _make(base, shared, scenario, table, params)
    cfg["experiment_tag"] = f"mf-{arm}-{scenario['seed']}"
    if arm != "patrol2":
        cfg["perception"]["planner"]["dedup_scope"] = "fire" if arm.endswith("F") else "cell"
    return cfg


M.make_config = make_config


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
        rows = M.plan(a.out, a.arms or ALL_ARMS, a.seeds)
        print(f"wrote {len(rows)} configs to {a.out}")
    else:
        M.queue(a.dir, a.python, a.limit)


if __name__ == "__main__":
    main()
