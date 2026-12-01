# Level 3 multi-UAV (V2): two UAVs, one shared probability map vs two private maps (pre-registration)

Written 2026-12-01, **before any counted run** (one smoke run, `local_data/level3_multi/smoke1/`, checked the plumbing and is not a
result). Status: planned. Results will be appended below the line.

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

(not yet run)
