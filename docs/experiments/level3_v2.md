# Level 3 v2: probability-map planner vs the V1 reactive planner (pre-registration)

Written 2026-11-30, **before any held-out V2 run**. Status: **complete**; results below the line (2026-12-01).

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

## Results (run 2026-11-30 05:34 to 2026-12-01 02:00 UTC; analysed 2026-12-01)

All 104 runs completed on the first attempt, strictly sequentially (`local_data/level3_v2/final/queue.log`). Generated tables:
`docs/experiments/level3_v2/summary.md` (family means, all contrasts), `per_run.csv`, `contrasts.json`
(`python3 eval/level3_v2_analyze.py --runs local_data/level3_v2/final/results --out docs/experiments/level3_v2`).
Family value per scenario = mean of 3 seeds; times capped at 600 s are lower bounds; direction counts are over 4 ignition cells / 8 scenarios.

| metric (mean over 8 scenarios) | baseline | A reactive | A map | B reactive | B map |
|---|---|---|---|---|---|
| first visit of ignition cell (s) | 197 | 231 | 219 | 435 | 320 |
| ignition cell not visited by 600 s | 0/8 | 0/24 | 1/24 | 10/24 | 4/24 |
| first true detection (s) | (no detector) | 154 | 158 | 251 | 177 |
| coverage at 600 s | 22.0% | 19.2% | 17.1% | 16.3% | 15.8% |
| false detection records per run | 0 | 0.54 | 0.21 | 50.3 | 35.3 |
| time steered by false targets (HUD s) | 0 | 0 | 0 | 52.8 | 16.9 |
| ignition-cell belief reaches 0.5 (s) | - | - | 207 | - | 381 |
| never-burning cells pushed to p >= 0.5 per run | - | - | 0.04 | - | 0.58 |

**Q1, harness fixes (descriptive).** Same arms, V1 vs V2-reactive ignition visit: baseline 221 -> 197 s, A 268 -> 231 s, B 488 -> 435 s;
coverage and false detections moved by similar small amounts. The ordering baseline < A < B is unchanged, so the V1 conclusions did not
depend on the wall-clock fire or the parallel runs.

**Q2, planner effect (primary).**
- *Model B (noisy):* the map helped on every pre-registered measure. Ignition visit -115 s (3 of 4 cells, 7 of 8 scenarios faster);
  time steered by false targets 52.8 -> 16.9 s (4/4 cells); first true detection -75 s (4/4 cells, 8/8 scenarios); runs that never
  reached the fire 10/24 -> 4/24. Coverage essentially unchanged (-0.5 points, 3/1 cells).
- *Model A (clean):* no meaningful change in ignition visit (-12 s, cells split 2/2). Coverage fell 2 points (4/4 cells), because the
  map keeps the UAV on a confirmed fire longer (true-target time 175 -> 249 s, 4/4 cells). Model A already made almost no false
  detections, so there was little for the map to filter.
- One anomaly: `v2-A1m-2014` reached belief 0.5 at the ignition cell at 228 s but never flew over it by 600 s (the only censored Model A run).

**Q3, does perception now beat patrol?** No, not on ignition-cell visit time. A-map is +22 s vs baseline (cells split 2/2), B-map +123 s
(slower in 8/8 scenarios; reactive B was +238 s). The map halves Model B's handicap but does not remove it. The patrol in this 1-mile,
10x10 grid passes the ignition cells early (88-324 s per cell), so the room for a detector to win is small. Both models *see* the fire
long before the patrol would otherwise fly over it (first true detection 154-177 s, while baseline has no detection at all); what the
monitoring metric rewards is getting the aircraft over the cell.

**Q4, map quality.** The ignition cell's belief crossed 0.5 at 207 s (A) and 381 s (B), means with never-crossed capped at 600 s.
False "go" cells (p >= 0.5 with no burning cell within one cell): 1 in 24 Model A runs, 0.58 per Model B run.

None of these differences is reported as significant (4 clusters; smallest possible exact p = 0.125), as pre-registered.

**Follow-up (2026-12-03, `level3_v2c.md`):** the patrol and Model B map arms were re-flown unchanged in the v2c queue. The patrol
reproduced to within 4 s per scenario; Model B did not (median |difference| 34 s per run; family mean 320 -> 252 s; never-reached
4/24 -> 1/24). Model B was again slower than the patrol (+56 s, 4/4 cells), so the direction above held; the size of the Model B
numbers here carries roughly +/- 70 s of run-to-run noise.

## Post-audit notes (Codex read-only audit, 2026-12-04; `docs/handoffs/v2_audit.md`, verdict ACCEPT WITH CORRECTIONS)

- **Map-quality metric, clarification of the registered wording.** The pre-registration says cells "that never burned". The analyzer
  (`eval/level3_v2_analyze.py`, `false_go_cells`) counts cells that reached p >= 0.5 with **no burned cell within one cell (Chebyshev 1)**,
  which is stricter than "never burned" (a cell next to the fire is not counted as wrong). The Results already state the neighbourhood
  definition; this note records that it differs from the registered wording.
- **"Every pre-registered measure" for Model B is corrected:** the map helped on ignition visit, false-target time and first true detection;
  coverage was essentially unchanged (-0.5 points, 3/1 cells), so it did not help on every measure.
- **Supplemental, not pre-registered:** "false detection records per run" and true-target time (175 -> 249 s for A) are descriptive.
- Model B with the map is still +123 s behind the patrol on ignition visit (8/8 scenarios); the talking points no longer claim anything
  about larger areas, which these runs did not test.
