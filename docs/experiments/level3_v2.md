# Level 3 v2: probability-map planner vs the V1 reactive planner (pre-registration)

Written 2026-11-30, **before any held-out V2 run**. Status: planned. Results will be appended below the line.

## What changes from the V1 final evaluation (`level3_final.md`)

Unchanged and reused as frozen: the 8 held-out scenarios (`eval/level3_scenarios.json`), fire settings (`eval/level3_fire.json`),
camera (120 m, 60 deg pitch, 78 deg HFOV), per-arm thresholds (`eval/level3_thresholds.json`), checkpoints (by registry hash), single UAV,
T = 600 s, perception every 4 s, 60 s investigate cooldown.

Changed for **every** arm (harness fixes found by the V1 audits):
1. `fire_model.clock: run`: the fire advances on run time and catches up when fog is busy (V1: wall-clock scheduling, `fire_clock.md`).
2. Strictly sequential runs (V1 ran 32 of 58 runs two at a time). Order: scenario-major, arm order rotated per scenario.

New factor, the planner:
- **reactive** (arms `A0..B2s2`): the V1 placeholder, `max(conf)` evidence with a 20 s lifetime.
- **map** (arms `A0m..B2s2m`): `mapping/probability_map.py`, a per-cell log-odds belief. Each frame, cells in the camera footprint with a
  detection at or above the arm's threshold get `+log(s/f)`, the other footprint cells get `+log((1-s)/(1-f))`; half-life 120 s toward
  the prior 0.01; clamp [-6, 6]; investigate a cell when p >= 0.5, drop a target below 0.25. `s` and `f` per arm come from the
  **calibration** scenarios only (`eval/v2_map_params.py` -> `eval/v2_map_params.json`): Model A s = 0.996, f = 0.0012 (1 hit to
  investigate); Model B s = 0.56-0.74, f = 0.045-0.075 (2-3 hits). No parameter was tuned on any V2 run.
- **baseline**: no detector (planner irrelevant).

13 arms x 8 scenarios = 104 runs (`eval/level3_v2.py plan/queue`).

## Questions and reading rules (written now)

1. *Harness fixes*: V2-reactive vs V1 for the same arm and scenario. Descriptive only (shows how much the fire clock / parallel mode moved
   the V1 numbers).
2. *Planner effect* (primary): map vs reactive, same model family, per ignition cell (4 clusters), on (a) first visit of the ignition
   cell, (b) false-detection-driven diversion (false INVESTIGATE targets), (c) coverage at 600 s, (d) first true detection.
   Direction counts over 4 cells and 8 scenarios; family value = mean over 3 seeds; capped values are lower bounds. With 4 clusters the
   smallest exact sign-flip p is 0.125: **nothing here can be significant**, and it is not reported as such.
3. *Does perception now beat patrol?* map arms vs baseline on (a). Same caveats.
4. *Map quality* (new): from `belief_<tag>.csv`, the posterior at the ignition cell over time and the number of cells with p >= 0.5
   that never burned.

## Known limitations (stated before the run)

Same as V1 except the two fixed confounds: Model A is in-domain on the simulator's synthetic frames and Model B is cross-domain, so a
family difference still mixes training domain with domain match; thresholds differ by arm; 4 ignition cells; simulated frames; fresh runs
are not bit-reproducible (`docs/project-status.md`, 2026-11-13). The map treats consecutive frames as independent evidence (mitigated by
the half-life and clamp, not removed).

---

## Results

(not yet run)
