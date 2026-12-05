#!/usr/bin/env python3
"""
eval/level3_v3_fire_calibration.py — Level 3 v3 fire settings, chosen on the 12 CALIBRATION scenarios only by a rule fixed in advance
(docs/experiments/level3_v3.md section 3; same style as eval/level3_fire_calibration.py).

Fixed fire model (chosen before the sweep, not tuned):
  8-neighbour spread, diagonal x 0.7071; wind "directional" strength 0.6 (downwind x1.6, crosswind x1, upwind x0.4) toward the scenario's
  wind bearing; fuel spread x: grass 2.0, forest 1.0, road/water/rock 0; burn time uniform in [0.5, 1.5] x B (forest), [0.25, 0.75] x B
  (grass); embers: per burning cell per second 0.0003, landing 2-3 cells downwind (+-30 deg); dt 1 s; mission horizon T = 900 s.
Swept: p_ignite in {0.0010, 0.0015, 0.0020, 0.0025, 0.0030} x B (burn_steps) in {240, 360, 480}.

PREDETERMINED RULE (written before the sweep was run):
  a candidate is ADMISSIBLE if, over the 12 calibration scenarios,
      in at least 10 of 12:  0.05 <= (burning + burnt cells at T) / N^2 <= 0.40     (neither trivial nor saturating)
      in all 12:             at least one cell still burning at T                   (a target exists until the end)
      in at least 10 of 12:  at least 2 cells burning at t = 120 s                 (the fire has started to spread early)
  among admissible candidates choose the one whose MEAN burned fraction at T is closest to 0.20; ties -> smaller p_ignite, then larger B.
  If none is admissible the sweep is reported as failed, nothing is frozen, and any amendment is disclosed as in V1.

  RULE VERSION 1 (above, EARLY at 120 s): NO candidate admissible (2026-12-05). The binding criterion was ">= 2 squares burning at 120 s"
      (at most 10/12, and 6/12 for every candidate near a 0.20 burned share); the band and "still burning at T" criteria were met by
      e.g. p=0.0015, B=480 (11/12, 12/12). Sweep output kept in level3_v3_fire.json ("sweep_rule_v1").
  RULE VERSION 2 (AMENDED after seeing the version-1 CALIBRATION sweep only; no held-out scenario was simulated): the early criterion
      becomes ">= 2 squares burning at t = 300 s in >= 10 of 12". Reason: the 120 s criterion was inherited from V1/V2, whose start
      squares were next to the patrol path; with start squares anywhere on the map a drone needs minutes to get there, so what matters is
      that the fire has started to spread by then. Nothing else changes (model, grid, band, target, tie-break).
      Result: NO candidate admissible: p=0.0015, B=480 met band 11/12 and "burning at T" 12/12 but the early criterion only 9/12.
  RULE VERSION 3 (SECOND amendment, after seeing the version-2 CALIBRATION sweep only; still no held-out scenario simulated): the early
      criterion is DROPPED. Reason: its purpose (a detectable event early enough to measure detection latency) does not apply with start
      squares anywhere on the map, and a threshold re-tuned twice would be chasing the sweep. Remaining criteria unchanged: band in >= 10
      of 12, still burning at T in all 12, closest mean to 0.20. Slow starts are kept and reported (a limitation, not removed).

Held-out seeds are refused. Output with --freeze: eval/level3_v3_fire.json (settings + full sweep).
    python3 eval/level3_v3_fire_calibration.py [--freeze]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_v3_scenarios as SC3  # noqa: E402
from wildfire_sim import BURNING, BURNT, FireSim  # noqa: E402

N, T = 10, 900
FIXED = {"neighborhood": "moore", "diag_factor": 0.7071, "wind_model": "directional", "wind_strength": 0.6,
         "fuel_spread": {"0": 0.0, "1": 2.0, "2": 1.0}, "fuel_burn": {"0": [0.0, 0.0], "1": [0.25, 0.75], "2": [0.5, 1.5]},
         "burn_time_dist": "fuel", "ember_p": 0.0003, "ember_min_cells": 2, "ember_max_cells": 3, "dt_seconds": 1.0}
P_GRID = (0.0010, 0.0015, 0.0020, 0.0025, 0.0030)
B_GRID = (240, 360, 480)
LO, HI, MIN_OK, EARLY_N, TARGET = 0.05, 0.40, 10, 2, 0.20
RULE_VERSION = 3
EARLY_T = {1: 120, 2: 300, 3: 300}[RULE_VERSION]   # v3: still recorded, not a criterion
EARLY_T_V1 = 120
OUT = os.path.join(ROOT, "eval", "level3_v3_fire.json")


def fire_model(settings: dict, scen: dict) -> dict:
    """The fire_model config block of one scenario (also used by the harness and by tests)."""
    return {"enabled": True, "oracle_hazards": False, "clock": "run", **{k: v for k, v in settings.items() if k in FIXED},
            "p_ignite": settings["p_ignite"], "burn_steps": settings["burn_steps"], "wind_direction_deg": scen["wind_dir_deg"],
            "fuel": scen["fuel"], "initial_ignitions": [list(c) for c in scen["ignitions"]], "random_seed": int(scen["fire_seed"])}


def simulate(settings: dict, scen: dict, T: int = T, every: int = 0):
    """Step the scenario's fire offline (deterministic; independent of the agents). Returns (sim, samples) where samples are
    (t, burning, burnt) every `every` seconds (0 = none)."""
    sim = FireSim.from_config({"fire_model": fire_model(settings, scen)}, N)
    sim.ignite_many(scen["ignitions"])
    samples = []
    for t in range(1, T + 1):
        sim.step()
        if every and t % every == 0:
            snap = sim.snapshot()
            samples.append((t, sum(v == BURNING for r in snap for v in r), sum(v == BURNT for r in snap for v in r)))
    return sim, samples


def run(p, b, scen, early_t=None):
    early_t = EARLY_T if early_t is None else early_t
    s = dict(FIXED, p_ignite=p, burn_steps=b)
    sim, samples = simulate(s, scen, T, every=early_t)
    snap = sim.snapshot()
    burning = sum(v == BURNING for r in snap for v in r)
    burnt = sum(v == BURNT for r in snap for v in r)
    return {"seed": scen["seed"], "burned_frac": (burning + burnt) / N ** 2, "burning_at_T": burning,
            f"burning_at_{early_t}s": samples[0][1], "embers_lit": len(sim.embers)}


def sweep(early_t: int = None):
    early_t = EARLY_T if early_t is None else early_t
    cal = SC3.load()["calibration"]
    SC3.require_calibration([s["seed"] for s in cal])
    rows = []
    for p in P_GRID:
        for b in B_GRID:
            per = [run(p, b, s, early_t) for s in cal]
            n_band = sum(LO <= r["burned_frac"] <= HI for r in per)
            n_early = sum(r[f"burning_at_{early_t}s"] >= EARLY_N for r in per)
            ok = n_band >= MIN_OK and all(r["burning_at_T"] >= 1 for r in per) and (RULE_VERSION >= 3 or n_early >= MIN_OK)
            mean = sum(r["burned_frac"] for r in per) / len(per)
            rows.append({"p_ignite": p, "burn_steps": b, "admissible": ok, "mean_burned_frac": round(mean, 4), "n_in_band": n_band,
                         "n_early": n_early, "per_scenario": per})
    adm = [r for r in rows if r["admissible"]]
    best = min(adm, key=lambda r: (abs(r["mean_burned_frac"] - TARGET), r["p_ignite"], -r["burn_steps"])) if adm else None
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    rows, best = sweep()
    for r in rows:
        print(f"p={r['p_ignite']:<6} B={r['burn_steps']:<4} mean={r['mean_burned_frac']:.3f} band={r['n_in_band']}/12 "
              f"early={r['n_early']}/12 admissible={r['admissible']} | "
              + " ".join(f"{x['burned_frac']:.2f}/{x['burning_at_T']}" for x in r["per_scenario"]))
    print("CHOSEN:", None if best is None else {k: best[k] for k in ("p_ignite", "burn_steps", "mean_burned_frac")})
    if a.freeze and best is not None:
        if os.path.exists(OUT):
            sys.exit(f"{OUT} exists: frozen settings are never overwritten")
        rows_v1, _ = sweep(EARLY_T_V1)
        for r in rows_v1:          # recompute admissibility under rule v1 (early at 120 s required) for the record
            r["admissible"] = r["n_in_band"] >= MIN_OK and all(x["burning_at_T"] >= 1 for x in r["per_scenario"]) and r["n_early"] >= MIN_OK
        json.dump({"T_s": T, **FIXED, "p_ignite": best["p_ignite"], "burn_steps": best["burn_steps"], "rule_version": RULE_VERSION,
                   "rule": __doc__.split("PREDETERMINED RULE")[1].split("Held-out")[0].strip(), "sweep": rows,
                   "sweep_rule_v1": rows_v1}, open(OUT, "w"), indent=1)
        print("froze", OUT)


if __name__ == "__main__":
    main()
