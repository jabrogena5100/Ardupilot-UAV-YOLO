#!/usr/bin/env python3
"""
eval/v3_map_params.py — Level 3 v3 map parameters (docs/experiments/level3_v3.md section 4).

The per-arm detector rates (tau, sensitivity s, false rate f) are copied UNCHANGED from eval/v2_map_params.json (A, B) and
eval/v2c_map_params.json (C100, C10, R10): they are per-frame rates measured on cached calibration frames, and nothing that makes those
frames changes in v3 (camera, plume rendering, ground textures, checkpoints, tau). Forgetting was never part of them. Only the decay
changes: decay_mode "none" (pre-registered rule) or, if the pilot trigger fires, "unconfirmed" (>= 3 hits never decay, others keep the
120 s half-life). p_go 0.5 / p_keep 0.25 / clamp +-6 / prior 0.01 unchanged; hits_to_go is computed without decay and is unchanged.

    python3 eval/v3_map_params.py [--decay-mode none|unconfirmed]      # writes eval/v3_map_params.json
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = [os.path.join(ROOT, "eval", "v2_map_params.json"), os.path.join(ROOT, "eval", "v2c_map_params.json")]
OUT = os.path.join(ROOT, "eval", "v3_map_params.json")


def build(decay_mode: str) -> dict:
    arms = {}
    for path in SRC:
        for name, a in json.load(open(path))["arms"].items():
            arms[name] = dict(a, decay_mode=decay_mode, confirm_hits=3, source_file=os.path.relpath(path, ROOT))
    return {"description": __doc__.strip().splitlines()[0], "decay_mode": decay_mode, "arms": arms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decay-mode", default="none", choices=["none", "unconfirmed"])
    a = ap.parse_args()
    json.dump(build(a.decay_mode), open(OUT, "w"), indent=1)
    print("wrote", OUT, a.decay_mode)


if __name__ == "__main__":
    main()
