# Level 3 v3.1: TRACK that follows the spread, fire in the middle, 10-minute flights (pre-registration)

Written 2026-12-08, before any v3.1 flight. Owner request after watching a live v3 flight: drone 1 sat on its first square while the
squares around it burned, and drone 2 had nothing to do. v3 (`level3_v3.md`) stays as recorded; v3.1 is reported beside it.

## 1. What went wrong in v3 (found after the v3 run, from a live flight)

TRACK chose waypoints only among squares the map already believed hot (p >= p_keep). From the 70 m stand-off the camera footprint holds
essentially the target square, so neighbouring squares were never looked at; spread never reached the map, and a UAV whose fire was one
known square watched that square until the end. In the 120 v3 flights, the tracking UAV watched a single square for the whole flight in
about 1 in 5 flights that tracked (A 4/21, C100 5/21, C10 4/21, R10 4/16); in the others further squares reached the map only by other
means (the other UAV, the approach, or false alarms). v3's "follows the front" wording overclaimed; v3 results are otherwise unchanged.

## 2. Changes (everything else identical to v3)

1. **Probe** (`planning/priority.py`, `track_probe`): TRACK's candidate squares = the fire's front squares plus the in-grid 8-neighbours of
   the fire that are not hot (probes). Least recently looked first, ties nearest. Fire squares dwell 16 s, probes 8 s. A probe that shows
   smoke turns hot and joins the fire, so the UAV follows the spread. Leaving is unchanged: when no square of the fire is at p >= p_keep.
2. **Both UAVs work the fire, split equally** (`track_split`, `dedup_investigate: false`; replaced the own-half rule, see section 5,
   pilot 4): both UAVs go to every fire; TRACK's candidate squares are sorted along the fire's longer extent and UAV k takes the k-th
   half, so each works an equal share wherever the fire burns (owner: "it has to be equal").
3. **Fire starts in the middle** (`eval/level3_v31.py`, pinned in `eval/level3_v31_scenarios.json`): the start square is drawn, fixed by
   seed (`random.Random("v31-centre-<seed>")`), from the burnable squares of the centre 2 x 2 block (i, j in 4..5), which straddles the
   halves (4 x 4 block if none burns). Fuel map, wind and fire settings are v3's, unchanged (`eval/level3_v3_fire.json`).
4. **T = 600 s** (owner: "cut the time to 10 minutes").

Offline check of the held-out fires with these starts (fire only, no flight): burned squares at 600 s 4001 24, 4002 12, 4003 15, 4009 13,
4015 34, 4018 25, 4020 10, 4023 21; every fire still burning at 600 s; 7 of 8 reach both halves (4020 spreads east only). The fire
settings were not re-tuned for the centre start or the shorter window (stated, not hidden).

Not changed: detector rates s, f, tau per arm; map rule `unconfirmed` (v3 section 10); stand-off 70 m; arms, seeds, batches
(batch 1 patrol2, A0-2, B2s0-2, C100s0-2; batch 2 C10s0-2, R10s0-1), the 8 held-out maps, the queue order rule.

## 3. Metrics, questions, reading rule (revised 2026-12-08, before any held-out v3.1 flight)

Owner decision 2026-12-08: the measures focus on watching the fire, not on area flown. Computed by `eval/level3_v31_analyze.py` over
[0, 600 s] at the fog's 2 Hz ticks, both UAVs, "in view" = inside a UAV camera footprint (v3's projection):
- **F1** share of the burning squares in view, averaged over ticks with fire (how much of the fire is being watched);
- **F2** age of the picture of the fire: per burning square, seconds since last in view (since ignition if never), averaged (lower better);
- **F3** share of the burning squares on the drones' shared map (p >= p_keep 0.25), averaged over ticks;
- **F4** squares on the map at p >= 0.25 that have not started burning, averaged over ticks (lower better);
- **F5 fire covered**: share of the squares that caught fire by 600 s that a camera held while they burned (shown live as "Fire covered"); **F6** new burning squares seen within 120 s of igniting (v3 M2);
- **F7** first correct detection; **F8** UAV-seconds on false alarms (v3 M3).
Descriptive only: area flown over (v3 "coverage"), squares tracked per UAV, track balance (seconds tracking the real fire, smaller UAV /
larger UAV; 1 = equal), false detection records.
Questions: (1) A vs B vs C100 on F1-F4, F8; (2) each family vs patrol on F1, F2, F5, F6; (3) C10 vs R10 on F1-F4, F8. Consistent = mean
difference and >= 6 of 8 scenarios share its sign; timing differences under 70 s read as noise; no significance. Expectation written
now: A and C100 beat the patrol on F1-F3 (they stay on the fire); B's false-alarm lock shows in F4 and F8. The centre start makes first
detection easy, so F7 says little in v3.1.

## 4. Pilot (calibration scenario 3001 only)

One A0 flight: checks that probes are visited, the fire on the map grows, both UAVs track when the fire spans the middle, and logs and
metrics compute. Wall time per flight measured; estimate ~725 s per flight (v2 measurement for 600 s flights): batch 1 ~16 h,
batch 2 ~8 h. A bug found in the pilot is fixed and listed in section 5 before the held-out queue.

## 5. Pilot outcome

**Pilot 1** (calibration 3001, A0, 2026-12-08; first attempt cut off by a VM restart and re-flown; 760 s wall). Logs and metrics compute;
probes are visited and the fire on the map grew (1 -> 6 squares while tracking), but two problems, fixed before any held-out flight:
1. First correct detection only at 355 s although the fire starts next to take-off: the UAVs leave the centre before the run clock
   starts and fly outward with the camera facing forward, so the start square stays behind them. Fix (every arm, patrol included):
   hold over take-off until the run starts (the agent takes the arrival of fog's first FOG_STATE, sent only once the start gate opens,
   as the start signal and never reads its contents), then turn 360 degrees in place over 24 s (`perception.start_scan_s`).
2. The map's fire grew far slower than the real one (6 vs 37 squares at 600 s): each waypoint took 34-73 s because the UAV had to reach
   an 8 m stand-off point and dwell. Fix: with probe on, a waypoint is done after 2 camera frames (own or the peer's) that contained it;
   every square in a frame counts as looked at for the oldest-first order (arrival + dwell stays as a fallback).
Drone 1 (west) did not track in pilot 1: 3001's fire runs almost entirely east (offline: 43 of 45 squares). Expected, not a bug.

**Pilot 2** (3001, A0, after the fixes; 736 s wall): first correct detection 8 s (pilot 1: 355 s); the east UAV tracked 502 s and looked
at 23 distinct squares (pilot 1: 4); squares on the map at p >= p_keep at 600 s 18 vs 37 burning (pilot 1: 6); M2 0.31 (0.16); burning
squares ever seen 0.42 (0.20); no false alarms. The west UAV patrolled (fire east only).

**Pilot 3** (calibration 3003, A0, a fire that spreads into both halves; 730 s wall): first correct detection 5 s; the west UAV tracked
from about 100 s (22 distinct squares), the east UAV started tracking at about 480 s when the fire crossed into its half (4 squares);
map 14 squares vs 22 burning at 600 s; M2 0.41; burning squares ever seen 0.56; no false alarms. All logs and metrics computed.

**Measured wall time** 730-760 s per flight: 120 flights ~24.5 h (batch 1, 80 flights ~16.3 h; batch 2, 40 flights ~8.2 h).

**Pilot 4** (3001, A0, own-half replaced by the equal split after the owner saw one UAV idle in pilot 2; 360-degree scan): the scan
missed the fire (first correct detection 384 s). Fix: **start look**: after the run starts each UAV flies 140 m into its own half,
faces the centre and holds about 3 frames (`perception.start_look_m`), every arm including the patrol.

**Pilot 5** (start look + equal split) was cut off twice: once by a VM restart, once stopped by the owner to watch a v3 flight. The
approval flight (section 6) replaces it.

## 6. Approval flight

One live A0 flight on calibration 3001 (the fire runs east behind a road, the case where one UAV sat idle), watched by the owner,
analysed with the section 3 measures. The held-out queue starts only after the owner approves it.

Result (2026-12-08, `local_data/demo_live/20261208-093737-live-v31-A0-3001`, 600 s): first correct detection 7 s; both UAVs tracked
the real fire (UAV 1 491 s over 25 squares, UAV 2 544 s over 21; balance 0.90; pilot 2 on the same map, before the split: 0.00);
F1 fire in view 0.21 (pilot 2 0.15); F2 picture age 35 s (53); F3 fire on the map 0.60 (0.48); F4 0 wrong squares; F5 0.53 (0.42);
F6 0.56 (0.31); no false alarms; area flown over 0.44. Weak point: when embers took the fire from 8 to 31 squares between 300 and
450 s, the map fell behind (17 of 45 squares at 600 s).

## Results

120 held-out flights (2026-12-09 to 12-10; 600 s each; batch 1 patrol, A0-2, B2s0-2, C100s0-2; batch 2 C10s0-2, R10s0-1), all complete.
Lost or interrupted attempts are kept under `.stale*` names and were re-flown (two VM outages, one stop by the owner, and a port clash
of a local replay server with the camera service at 09:18-09:37 on 2026-12-09 that failed flights at start-up before any flying).
Generated tables: `level3_v31/summary.md`, `per_run.csv`, `contrasts.json` (`eval/level3_v31_analyze.py`).

| family mean over the 8 maps | patrol | A | B | C100 | C10 | R10 |
|---|---|---|---|---|---|---|
| F5 fire covered | 0.35 | 0.63 | 0.55 | 0.58 | 0.62 | 0.49 |
| F1 fire in view | 0.07 | 0.16 | 0.15 | 0.16 | 0.17 | 0.14 |
| F2 picture age (s) | 94 | 60 | 65 | 64 | 61 | 66 |
| F3 fire on the map | 0 | 0.60 | 0.47 | 0.56 | 0.60 | 0.32 |
| F4 wrong squares on the map | 0 | 0.13 | 2.76 | 0.18 | 0.82 | 1.63 |
| F8 false-alarm UAV-s | 0 | 11 | 329 | 19 | 92 | 184 |
| track balance (descriptive) | - | 0.44 | 0.38 | 0.45 | 0.49 | 0.17 |

Readings (rule of section 3):
1. **Against the patrol** every detector family has more of the fire in view, a fresher picture and new squares seen sooner (7-8 of 8
   maps); fire covered A 8/8, B 6/8, C100 7/8 higher. (In v3, re-measured post hoc, A covered less than the patrol: the TRACK fix
   reversed this.)
2. **Model comparison**: B has more wrong squares and more false-alarm time than A and than C100 on 8 of 8 maps (as in v3). A vs B on
   fire in view, picture age and fire on the map: no clear direction (5 of 8). C100 vs B: C100 more fire on the map (6/8). C100 vs A:
   differences consistent in sign but small (picture age +4 s, 0.05 squares, 8 UAV-s), read as about equal.
3. **Scarce real data**: C10 beats R10 on fire on the map (8/8), fire in view (6/8), picture age (6/8), wrong squares (7/8) and
   false-alarm time (7/8), as in v3.
Limits: both UAVs tracked in about 70 % of detector flights (balance 0.38-0.49; R10 0.17); the centre start makes first detection
trivial (2-5 s); two UAVs see about 60 % of a fire that embers spread; one fuel/wind setting, 8 maps, no significance claims.
