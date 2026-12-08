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
2. **Own half** (`dedup_scope: half`, `track_own_half`): each UAV investigates and tracks only squares of its own half (the existing
   halves partition). Per-fire de-duplication is replaced: a fire spanning the middle is worked from both sides; TRACK ends for a UAV when
   none of the fire is in its half.
3. **Fire starts in the middle** (`eval/level3_v31.py`, pinned in `eval/level3_v31_scenarios.json`): the start square is drawn, fixed by
   seed (`random.Random("v31-centre-<seed>")`), from the burnable squares of the centre 2 x 2 block (i, j in 4..5), which straddles the
   halves (4 x 4 block if none burns). Fuel map, wind and fire settings are v3's, unchanged (`eval/level3_v3_fire.json`).
4. **T = 600 s** (owner: "cut the time to 10 minutes").

Offline check of the held-out fires with these starts (fire only, no flight): burned squares at 600 s 4001 24, 4002 12, 4003 15, 4009 13,
4015 34, 4018 25, 4020 10, 4023 21; every fire still burning at 600 s; 7 of 8 reach both halves (4020 spreads east only). The fire
settings were not re-tuned for the centre start or the shorter window (stated, not hidden).

Not changed: detector rates s, f, tau per arm; map rule `unconfirmed` (v3 section 10); stand-off 70 m; arms, seeds, batches
(batch 1 patrol2, A0-2, B2s0-2, C100s0-2; batch 2 C10s0-2, R10s0-1), the 8 held-out maps, the queue order rule.

## 3. Metrics, questions, reading rule

As v3 sections 7 and 9, computed by `eval/level3_v3_analyze.py --T 600` over [0, 600 s]: M1 fire in view after first detection, M2 new
burning squares seen within 120 s, M3 time on false alarms, first correct detection, first visit of the start square, coverage, false
detection records. Added, descriptive: squares tracked per flight (distinct TRACK waypoints) and tracking UAVs per flight. Questions:
(1) A vs B vs C100, (2) each family vs patrol, (3) C10 vs R10. Consistent = mean difference and >= 6 of 8 scenarios share its sign;
timing differences under 70 s read as noise; no significance. The expectation written now: M2 rises against v3 for A and C100 (probes
find spread); B's false-alarm lock is not addressed by these changes. Note the centre start makes first detection much easier (the UAVs
take off next to it), so first detection and first visit say little in v3.1.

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
No further change after pilot 3; the held-out queue runs the code at this commit.

## Results

(pending)
