#!/usr/bin/env python3
"""
eval/level3_v3_scenarios.py — Level 3 v3 scenarios (docs/experiments/level3_v3.md): random start squares over the whole map, a fuel
map and a wind direction, all fixed by the scenario seed and identical for every arm.

A scenario seed fixes: the rendered environment (FrameSynth(seed): ground texture, sun, haze; unchanged from V2), the FireSim seed, the
fuel map, the wind direction and the start square(s). Nothing here looks at any flight: unlike V1/V2 (start squares chosen from where the
recorded patrol flew), the start square is drawn from the whole map, so a fire can start where the patrol arrives late.

Generation rules (fixed before any v3 run; numpy SeedSequence([seed, 7303]) -> one generator, draws in this order):
  1. wind: downwind bearing uniform in [0, 360) degrees (0 = the fire is pushed north, 90 = east)
  2. fuel map, 10 x 10, default FOREST:
       road   one straight line across the whole map (a row or a column, index 1..8), NONE (does not burn)
       water/rock  one blob of 2-5 cells grown from a random cell by 4-neighbour steps, NONE
       grass  two blobs of 4-10 cells each, GRASS (fast, short burn); grass never overwrites NONE
  3. start square(s): uniform over cells that can burn, outside the 4 x 4 block around take-off (i, j in 3..6: drones are there at t = 0),
     distinct. n_ignitions = 1 for every v3 scenario (the multi-start option is built and tested, for the boundary-case sweep).

Sets (seeds disjoint from V1/V2; ground-texture slots partitioned exactly as V2: calibration {0,1,2}, held-out {3,4,5}):
  calibration  12 seeds from 3001 (fire-settings sweep on all 12; the first 4 are the flying calibration/pilot scenarios)
  heldout      8 seeds from 4001, at most 3 per texture slot; sealed: calibration tools refuse them (require_calibration)
The held-out list is hash-pinned in eval/level3_v3_scenarios.json.

    python3 eval/level3_v3_scenarios.py          # write (first time) or verify (never silently rewrites the pinned file)
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.level3_scenarios import CAL_SLOTS, HELD_SLOTS, texture_slot  # noqa: E402
from wildfire_sim import FUEL_FOREST, FUEL_GRASS, FUEL_NONE, encode_fuel  # noqa: E402

PATH = os.path.join(ROOT, "eval", "level3_v3_scenarios.json")
N = 10
N_CAL, N_FLY_CAL, N_HELD = 12, 4, 8
TAKEOFF_BLOCK = range(3, 7)


def _blob(rng, size, grid, value, protect=()):
    """Grow a blob of `size` cells by random 4-neighbour steps from a random seed cell; cells in `protect` values are not overwritten."""
    while True:
        i, j = (int(x) for x in rng.integers(0, N, size=2))
        if grid[i][j] not in protect:
            break
    cells = {(i, j)}
    tries = 0
    while len(cells) < size and tries < 200:
        tries += 1
        ci, cj = list(cells)[int(rng.integers(0, len(cells)))]
        di, dj = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(0, 4))]
        ni, nj = ci + di, cj + dj
        if 0 <= ni < N and 0 <= nj < N and grid[ni][nj] not in protect:
            cells.add((ni, nj))
    for i, j in cells:
        grid[i][j] = value


def scenario_world(seed: int, n_ignitions: int = 1) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7303]))
    wind = round(float(rng.uniform(0.0, 360.0)), 1)
    fuel = [[FUEL_FOREST] * N for _ in range(N)]
    k = int(rng.integers(1, 9))
    if rng.random() < 0.5:
        for j in range(N):
            fuel[k][j] = FUEL_NONE            # road along a column (constant east index)
        road = {"axis": "north-south", "i": k}
    else:
        for i in range(N):
            fuel[i][k] = FUEL_NONE            # road along a row (constant north index)
        road = {"axis": "east-west", "j": k}
    _blob(rng, int(rng.integers(2, 6)), fuel, FUEL_NONE)
    for _ in range(2):
        _blob(rng, int(rng.integers(4, 11)), fuel, FUEL_GRASS, protect=(FUEL_NONE,))
    cand = [(i, j) for i in range(N) for j in range(N)
            if fuel[i][j] != FUEL_NONE and not (i in TAKEOFF_BLOCK and j in TAKEOFF_BLOCK)]
    pick = rng.choice(len(cand), size=n_ignitions, replace=False)
    ign = [list(cand[int(x)]) for x in pick]
    return {"wind_dir_deg": wind, "fuel": encode_fuel(fuel), "road": road, "ignitions": ign}


def build() -> dict:
    out = {"calibration": [], "heldout": []}
    for split, base, slots, n in (("calibration", 3001, CAL_SLOTS, N_CAL), ("heldout", 4001, HELD_SLOTS, N_HELD)):
        seed, per_slot = base, {}
        while len(out[split]) < n:
            slot = texture_slot(seed)
            if slot in slots and (split == "calibration" or per_slot.get(slot, 0) < 3):
                per_slot[slot] = per_slot.get(slot, 0) + 1
                w = scenario_world(seed)
                out[split].append({"seed": seed, "split": split, "texture_slot": slot, "fire_seed": seed,
                                   "flying": split == "heldout" or len(out[split]) < N_FLY_CAL, **w})
            seed += 1
    return out


def digest(sc: dict) -> str:
    return hashlib.sha256(json.dumps(sc["heldout"], sort_keys=True).encode()).hexdigest()


def verify(sc: dict) -> None:
    cal, held = sc["calibration"], sc["heldout"]
    assert not ({s["seed"] for s in cal} & {s["seed"] for s in held}), "seed overlap"
    assert not ({s["texture_slot"] for s in cal} & {s["texture_slot"] for s in held}), "texture slot overlap"
    for s in cal + held:
        assert texture_slot(s["seed"]) == s["texture_slot"]
        assert scenario_world(s["seed"])["ignitions"] == s["ignitions"]
        for i, j in s["ignitions"]:
            assert s["fuel"][i * N + j] != str(FUEL_NONE), "start square cannot burn"
            assert not (i in TAKEOFF_BLOCK and j in TAKEOFF_BLOCK), "start square next to take-off"


def load() -> dict:
    return json.load(open(PATH))


def require_calibration(seeds) -> None:
    held = {s["seed"] for s in load()["heldout"]}
    bad = held & set(int(x) for x in seeds)
    if bad:
        raise PermissionError(f"held-out v3 scenario seeds {sorted(bad)} may not be used for calibration or debugging")


def main():
    sc = build()
    verify(sc)
    doc = {"calibration": sc["calibration"], "heldout": sc["heldout"], "heldout_sha256": digest(sc),
           "rules": __doc__.split("Generation rules")[1].split("    python3")[0].strip()}
    if os.path.exists(PATH):
        old = load()
        if old["heldout_sha256"] != doc["heldout_sha256"] or old["calibration"] != doc["calibration"]:
            sys.exit("pinned v3 scenario file differs from a regeneration: refusing to overwrite it")
        print("verified: pinned file matches regeneration")
        return
    json.dump(doc, open(PATH, "w"), indent=1)
    print("wrote", PATH)
    for s in sc["calibration"] + sc["heldout"]:
        print(s["split"], s["seed"], "slot", s["texture_slot"], "wind", s["wind_dir_deg"], "start", s["ignitions"], s["road"])


if __name__ == "__main__":
    main()
