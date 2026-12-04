# Level 3 multi-UAV (V2): two UAVs, one shared probability map vs two private maps (pre-registration)

Written 2026-12-01, **before any counted run** (one smoke run, `local_data/level3_multi/smoke1/`, checked the plumbing and is not a
result). Status: **done** (104/104 runs ok, 2026-12-01 10:57 to 2026-12-02 07:55 UTC). Results below the line.

## Question

With two UAVs in the air, does pooling their camera evidence into **one** belief map (every frame's looked-at cells and hits, from
both aircraft) get a UAV over the fire sooner than two UAVs that each keep a private map? The noisy real-trained model (Model B)
needs 2-3 consistent hits before its map says "go"; two aircraft looking at the same smoke could supply those hits twice as fast.
Model A needs one hit, so sharing should matter less for it.

## Design (frozen)

Everything from Level 3 v2 (`level3_v2.md`) is reused unchanged: the 8 held-out scenarios, fire settings, camera (120 m, 60 deg pitch,
78 deg HFOV, 1280x720, a frame every 4 s per UAV), checkpoints, per-arm thresholds, map parameters from calibration data
(`eval/v2_map_params.json`), run-clock fire, strictly sequential runs, T = 600 s. New and identical in every arm:

- **2 UAVs** (SITL instances 0 and 1, same home point), partition `halves` (UAV 0 the west half, UAV 1 the east half),
  `grid_frontier` coverage with the V1 coverage sharing (VISIT/MAP within the 2-cell radio radius).
- **Map planner** in every detector arm, plus **investigation de-duplication**: each UAV announces the cell it is diverting to (POSE
  field `inv`); a UAV skips a hot cell a peer is already diverting to when that peer is closer (ties: lower sysid). So both UAVs never
  chase one cell, and the arms differ only in what evidence enters each map.
- **One shared detector process per run** (`perception/detector_service.py`) serves the arm's checkpoint to both UAVs, because two
  in-process YOLO copies do not fit the 2 GB host. Its boxes are bit-identical to in-process inference (checked on a 1280x720 frame,
  max abs difference 0.0); it changes memory, not behaviour. Inference ~0.2 s per frame on 2 threads.

Factor (13 arms x 8 scenarios = 104 runs, `eval/level3_multi.py plan/queue`):

| arm | evidence in each UAV's map |
|---|---|
| `patrol2` | no detector (coverage only) |
| `<model>I` (independent) | its own frames only; peer DETECTION / OBS ignored |
| `<model>S` (shared) | its own frames **and** every peer frame (OBS message: footprint bitmask + hit cells), applied as its own |

Models: A0, A1, A2 (synthetic-trained) and B2s0, B2s1, B2s2 (real-trained, Boreal v2), i.e. families AI, AS, BI, BS with 3 seeds each.
The OBS link is not range-limited (assumed relayed by the ground station); coverage messages keep the V1 radius.

## Questions and reading rules (written now)

1. *Sharing effect* (primary): S vs I within each model family, per ignition cell (4 clusters), on (a) first visit of the ignition
   cell by either UAV, (b) first true detection, (c) time steered by false targets (both UAVs' HUD seconds), (d) coverage at 600 s.
   Direction counts over 4 cells and 8 scenarios; family value = mean over 3 seeds; capped values are lower bounds. With 4 clusters
   the smallest exact sign-flip p is 0.125: **nothing here can be significant**, and it is not reported as such.
2. *Perception vs patrol with two UAVs*: S and I vs `patrol2` on (a). Same caveats.
3. *Map quality*: first time either UAV's belief at the ignition cell reaches 0.5; cells pushed to p >= 0.5 that never burned
   (Chebyshev distance > 1 from every burned cell), from `belief_<tag>.csv` (both UAVs).
4. *Descriptive only*: the same families with one UAV (Level 3 v2: baseline, Am, Bm) next to the two-UAV numbers. Different number of
   aircraft and different run dates, so no contrast is drawn.

## Known limitations (stated before the run)

Everything listed for Level 3 v2, plus: both UAVs take off from one home point; no collision model; a 2-UAV partition is one fixed
choice (halves) and the ignition cells' position relative to the partition line matters; sharing assumes a lossless, unlimited link;
frames from two aircraft are treated as independent evidence (the half-life and clamp mitigate, as before); detector latency is
shared between two UAVs (one service), which can delay a frame when both request at once.

---

## Results

Run 2026-12-01 10:57 to 2026-12-02 07:55 UTC, strictly sequential, **104/104 runs ok** (`local_data/level3_multi/final/queue.log`).
Experiment code was frozen at `a0cf7c5` before the first counted run; later commits (`e2fbb28`, `2ec1cca`, `9e1c94b`, this one) touch
only the replay page, analysis, tests and docs. Generated tables: `level3_multi/summary.md`, `per_run.csv`, `contrasts.json`
(`eval/level3_multi_analyze.py`); SITL clock rate: `level3_multi/sitl_clock_rate.csv` (`eval/level3_multi_clock.py`).

Family means over the 8 scenarios (each scenario = mean over 3 seeds; times capped at 600 s are lower bounds):

| | patrol2 | A private (AI) | A shared (AS) | B private (BI) | B shared (BS) |
|---|---|---|---|---|---|
| first visit of the ignition cell, either UAV (s) | 157 | 144 | 149 | 238 | 280 |
| runs that never reached it in 600 s | 0/8 | 0/24 | 0/24 | 2/24 | 1/24 |
| first true detection (s) | (no detector) | 108 | 108 | 121 | 118 |
| ignition cell belief >= 0.5, either UAV (s) | - | 129 | 131 | 301 | 325 |
| false-target diversion, both UAVs (HUD s) | 0 | 1.3 | 0.2 | 34 | 36 |
| diversion to burning cells, both UAVs (HUD s) | 0 | 237 | 491 | 251 | 437 |
| coverage at 600 s | 0.469 | 0.414 | 0.308 | 0.361 | 0.299 |
| never-burning cells pushed to p >= 0.5 | - | 0.21 | 0.08 | 1.92 | 1.21 |
| map disagreement, mean abs(p1 - p2) per cell | - | 0.0195 | 0.0007 | 0.0271 | 0.0005 |
| both UAVs diverting to the same cell (HUD s) | 0 | 0.1 | 4.0 | 0.1 | 2.3 |

**Sharing happened, and de-duplication worked.** The two UAVs' maps differ by 0.0005-0.0007 per cell with sharing against
0.02-0.03 without; both UAVs chased the same cell for at most a few seconds per run (HUD lines are aligned by index, so this is approximate).

### 1. Sharing effect (primary): shared minus private, per ignition cell (4) and scenario (8)

| metric | Model A: AS - AI | cells -/+ | scenarios -/+ | Model B: BS - BI | cells -/+ | scenarios -/+ |
|---|---|---|---|---|---|---|
| (a) ignition visit (s) | +5 | 1/3 | 2/6 | +42 | 0/4 | 3/5 |
| (b) first true detection (s) | +0.6 | 1/3 | 4/4 | -3.6 | 2/2 | 5/3 |
| (c) false-target diversion (s) | -1.0 | 2/0 | 3/0 | +1.8 | 2/2 | 4/4 |
| (d) coverage at 600 s | -0.106 | 4/0 | 8/0 | -0.062 | 3/1 | 7/1 |

Reading (pre-registered rule: direction counts only, nothing here can be significant):
- **The shared map did not get a UAV over the fire sooner.** Model A: no consistent direction. Model B: the shared arm was
  *later* in all 4 ignition cells (+42 s), but only 5 of 8 scenarios later (3 sooner), so this is a trend against the hypothesis, not a finding. First true
  detection did not change in either family: the first true detection comes from the UAV whose half holds the fire, before the peer's
  frames could add anything (the ignition cell was always first visited by the UAV whose half it is in, except 2 Model B shared runs).
- **What sharing did change: both UAVs converge on the fire.** Coverage fell in all 4 cells for Model A and 3/4 for Model B. Diversion to burning
  cells roughly doubled (A 237 -> 491 s, B 251 -> 437 s). Both UAVs diverted at some point in 24/24 shared runs per family, against
  7/24 (A) and 23/24 (B) private ones. Seconds per run that a UAV spent diverting to burning cells *in the other UAV's half*: A 25 -> 250,
  B 23 -> 249. De-duplication is per cell, and a fire spans several cells, so once the shared map marks the fire, the second UAV
  leaves its half for a neighbouring burning cell. This is the designed behaviour of "dedup per cell"; whether two UAVs on one fire is
  wanted (closer fire tracking) or not (the other half goes unwatched) is a mission choice this experiment did not score.
- **False targets moved across the partition with Model B.** Each run's false-target seconds stayed similar (34 vs 36). With
  sharing, they mostly lay in the *other* UAV's half (28 s of 36, against 1 s of 34 with private maps), because a peer's false hits now
  enter both maps. Crossing the partition costs travel time. This fits the Model B ignition-visit trend above, but no run-level
  analysis was done to show it causes the trend.
- **Map quality:** sharing produced fewer never-burning cells at p >= 0.5 (A 0.21 -> 0.08, B 1.92 -> 1.21). The ignition-cell
  belief reached 0.5 at about the same time (A) or later (B, 301 -> 325 s).

### 2. Perception vs patrol with two UAVs (ignition visit, either UAV)

| contrast | mean cell diff (s) | cells -/+ | scenarios -/+ |
|---|---|---|---|
| AI - patrol2 | -13 | 2/2 | 3/5 |
| AS - patrol2 | -8 | 2/2 | 2/6 |
| BI - patrol2 | +81 | 0/4 | 0/8 |
| BS - patrol2 | +123 | 0/4 | 0/8 |

Model A with two UAVs is level with the two-UAV patrol (no consistent direction). Model B is slower than the patrol in every
cell and every scenario. As with one UAV, the patrol reaches the fire early in a 1-mile area; two UAVs make it earlier still.

### 3. Descriptive: one UAV (Level 3 v2) next to two UAVs (no contrast drawn)

| | one UAV | two UAVs, private | two UAVs, shared |
|---|---|---|---|
| patrol: ignition visit / coverage | 197 s / 0.22 | 157 s / 0.47 (patrol2) | |
| Model A map | 219 s / 0.17 | 144 s / 0.41 | 149 s / 0.31 |
| Model B map | 320 s / 0.16 | 238 s / 0.36 | 280 s / 0.30 |

### SITL clock rate (limitation measured after the run)

The fire runs on fog's wall clock and the aircraft on SITL time. Per vehicle and run, a robust fit of dataflash time to fog's
first-visit times gives fog seconds per SITL second (206 fits, 103 runs). One run, `mu-B2s2I-2012`, has only one dataflash log, and it is
truncated, so it was skipped; its fog-side metrics are unaffected. Fit residual: median 0.2 s, max 0.8 s.

| family | patrol2 | AI | AS | BI | BS |
|---|---|---|---|---|---|
| mean rate (range) | 1.001 (1.000-1.005) | 1.024 (1.011-1.059) | 1.025 (1.013-1.062) | 1.023 (1.013-1.047) | 1.020 (1.012-1.037) |

The slip comes from detector load (YOLO on the 2-core host). It is about the same for the shared and private arms (1.02-1.025), so
the primary contrast is not confounded. Detector arms vs `patrol2` are: a detector-arm UAV flew about 2.3% less per second of fire,
about 3-4 s by the 150 s mark. That is small next to Model B's +81/+123 s gap. It is the same size as Model A's -8/-13 s
difference from the patrol, which therefore stays unresolved. The smoke run's 5.3% (`smoke1/`) was higher than any counted run.

### Answer

With two UAVs, pooling both cameras into one map **did not get a UAV over the fire sooner** and did not speed the first true
detection. For Model B it trended later. What sharing reliably did was pull the second UAV onto the fire: diversion to burning cells
roughly doubled and coverage of the rest of the area fell. It also cut the number of falsely "hot" cells. Two UAVs patrolling remain
hard to beat in this 1-mile area. Model A with either map matches the patrol, and Model B falls behind it.

## Post-audit notes (Codex read-only audit, 2026-12-04; `docs/handoffs/v2_audit.md`, verdict ACCEPT WITH CORRECTIONS)

- **Supplemental, added during the queue (`9e1c94b`), not pre-registered:** map disagreement, convergence and the cross-half summaries.
  Shared-map disagreement is 0.0007 (A) and 0.0005 (B) per cell; private 0.0195 / 0.0271.
- **Wording:** "time spent watching burning squares" (237 -> 491 s, 251 -> 437 s) is HUD time with a fire-associated *target*, summed over
  both UAVs; say "diversion toward fire-associated targets roughly doubled", not time overhead or tracking quality.
- Arrival times are "first visit of the ignition cell, capped at 600 s"; misses are "ignition cell unvisited by 600 s".
