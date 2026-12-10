# Level 3 v3: stay on the fire, a richer fire, random start squares (pre-registration)

Written 2026-12-05, **before the fire-settings sweep, the pilot and any held-out v3 run**. Status: planned. Frozen values (fire settings,
pilot outcome, final time estimate) are appended in section 10 before the held-out queue starts; results go below the final line.
V1 (`baseline-L1-3-v1`) and every V2 result file stay frozen; v3 writes only new files.

## 1. Why (owner, after the professor meeting of 2026-12-05)

The project is about the drone. Three things are changed together, as one new version (not a one-factor contrast with V2):

1. **The drone stays on the fire (TRACK).** In V2 a UAV that reached a hot square cleared it and ignored it for 60 s, so it left the fire.
2. **The map no longer forgets with time.** V2 belief decayed toward the prior with a 120 s half-life even when no camera was looking.
   The professor's point: a fire does not go away because the drone left. Belief now falls only when a camera looks and sees no smoke.
3. **A more defensible test fire and start square.** Wind, varied burn times, 8-neighbour spread, a fuel map (grass / forest / road,
   water, rock), occasional embers; start squares drawn at random from the whole map (V1/V2 chose them from where the recorded patrol flew,
   which the owner could not explain and which favours the patrol).

So v3 compares the arms **with each other inside v3**. It does not claim that TRACK, the map change or the fire change caused any
difference from V2.

## 2. Scenarios (`eval/level3_v3_scenarios.py` -> `eval/level3_v3_scenarios.json`, held-out list hash-pinned)

- Seeds disjoint from V1/V2: calibration 3001+ (12 scenarios; the first 4 are the flying calibration/pilot scenarios), held-out 4001+
  (8 scenarios, at most 3 per ground-texture slot). Ground-texture slots partitioned as before (calibration {0,1,2}, held-out {3,4,5}).
- Per seed, fixed before any run and identical for every arm: rendered environment (unchanged renderer), fire random seed, **wind
  direction** (uniform 0-360 deg), **fuel map** (forest everywhere, one straight road across the map, one water/rock patch of 2-5
  squares, two grass patches of 4-10 squares), **start square**: uniform over squares that can burn, outside the 4 x 4 block around
  take-off (drones are there at t = 0). One start square per v3 scenario; 2-3 start squares are built and tested for the planned
  boundary-case sweep but not flown here.
- Calibration tools refuse held-out seeds (`require_calibration`).

**Why random start squares and not the 8 V2 squares.** Keeping the V2 squares would make v3 comparable with V2, but those squares were
chosen because the recorded patrol flew near them early (first visible 84-320 s), which builds a patrol advantage into the test and
cannot be defended to the professor; the fire model changes anyway, so V2 numbers are not directly comparable either way. Random squares
from the whole map test the question that matters: where should the drone be when the fire is somewhere it has not been yet?

## 3. Fire model and settings (`wildfire_sim.py`, `eval/level3_v3_fire_calibration.py`)

Still the same 2D 10 x 10 cellular automaton (161 m squares). New options, all off by default (V1/V2 configs reproduce bit-for-bit:
checked by re-running the V2 calibration sweep before and after the change; identical). Fixed before the sweep:

- 8-neighbour spread, diagonal neighbours x 0.7071 (their centre is sqrt 2 farther), so fires grow round-ish instead of diamond-shaped.
- Wind "directional", strength 0.6: spread toward the wind's bearing x 1.6, sideways x 1.0, against it x 0.4.
- Fuel: grass spreads x 2 and burns 0.25-0.75 x B; forest x 1 and 0.5-1.5 x B; road / water / rock never burn. B is swept.
- Embers: each burning square, each second, has a 0.0003 chance (about one in 7 over an average 8-minute forest burn) to light a square 2-3 squares
  downwind (+-30 deg), if it can burn. Lets a fire occasionally jump a road.
- **Mission length T = 900 s** (V2: 600 s). See 3a.

**Rule (written before the sweep; in the script):** sweep p_ignite in {0.0010 ... 0.0030} x B in {240, 360, 480} on the 12 calibration
scenarios. Admissible if burned share at T is in [0.05, 0.40] in >= 10 of 12, at least one square still burns at T in all 12, and >= 2
squares burn at 120 s in >= 10 of 12. Choose the admissible candidate whose mean burned share at T is closest to 0.20 (ties: smaller
p, larger B). If none is admissible the sweep is reported as failed and any amendment is disclosed (as in V1).

### 3a. How long T must be

Measured in V2 (8 two-UAV patrol flights): the patrol flies over 16% of the squares by 150 s and about 7 more points per 100 s after
that (47% at 600 s), so flying over every square would take about 1,350 s. The camera also sees one square ahead and the fire grows
(about 20 of 100 squares by T), so the fire can be found before the patrol flies over its start square. T = 900 s lets the patrol fly
over about two-thirds of the map while keeping the run to about a day: each flight costs about T + 125 s of wall clock (V2: 726 s per
600 s flight), so 80 flights ~ 23 h. T = 1,200 s would cost ~ 29 h for the first batch alone and ~ 44 h for both. Fires that are never
found by T are part of the result (reported as such), not a failure.

## 4. Map: no forgetting with time (`mapping/probability_map.py`, `decay_mode`)

- **Rule chosen: `decay_mode: none`.** Belief changes only when a frame looks at a square: down on a look without smoke, up on a hit.
  Nothing changes while no camera is looking. The +-6 log-odds clamp stays (so neither a long run of hits nor of misses makes a square
  impossible to revise).
- **Fallback, decided now:** `decay_mode: unconfirmed` = squares with >= 3 hits ("confirmed") never decay; squares with fewer hits decay
  toward the prior with the old 120 s half-life. It is used instead **only if** in the pilot (section 8) any core detector arm (A0,
  B2s0, C100s0) spends more than 225 s (25% of T, both UAVs summed) on false-alarm targets (metric M3). The switch, if made, applies to
  every arm and is made before any held-out run.
- **Recalibration.** The per-arm map rates (sensitivity s, false rate f) and thresholds (tau) are **unchanged**: they are per-frame
  detector rates measured on cached calibration frames, and v3 does not change anything that makes those frames (camera, plume
  rendering, ground textures, checkpoints, tau). Forgetting was never part of those rates. The decision thresholds stay as in V2
  (p_go 0.5 to divert, p_keep 0.25 to keep a target); `hits_to_go` is computed without decay and does not change. The v3 parameter file
  `eval/v3_map_params.json` is generated from the V2/V2c files by `eval/v3_map_params.py`, with only the decay changed.
- Plume rendering keeps its fixed lean (45 deg); it is **not** turned with the fire's wind, because that would change the pixels and
  require recalibrating every detector. Stated limitation.

## 5. TRACK: stay on the fire (`planning/priority.py`, `swarm_agent.py`, `perception.planner.track: true`)

- **Enter:** a UAV that reaches the square it diverted to (as in V2) while its map says p >= 0.5 there switches to TRACK instead of
  clearing the square. (If p has fallen below 0.5 on arrival, V2 behaviour: clear + 60 s cooldown.)
- **The fire it tracks** = the squares at p >= p_keep (0.25) linked within 2 squares (the per-fire grouping of `level3_multi_fire.md`),
  carried forward each step from the previous group, so it follows a moving fire.
- **Where it goes:** the edge (front) squares first: squares of the fire with at least one neighbour the map does not believe is
  burning (p < 0.25); if none, any square of the fire. Next square = the one it looked at longest ago (never = first), ties to the
  nearest. New squares at the front are therefore visited first.
- **How it looks:** the camera points forward and down (sees 11-168 m ahead), so a UAV directly above a square cannot see it. In TRACK
  the UAV holds a stand-off point 70 m short of the square's centre (on the line from where it is) and turns to face the square, so the
  square's centre sits near the image centre. It stays 16 s (4 frames) per square, then moves to the next.
- **Leave:** when no square of the fire is at p >= 0.25 any more, i.e. when looks without smoke have lowered every square (fire burned
  out, or a false alarm). Then it resumes patrol. There is no time limit: a real fire can hold a UAV until the end of the flight.
- **Two UAVs:** per-fire rule unchanged (`dedup_scope: fire`): the tracking UAV announces the square it is working (POSE `inv`); the
  other UAV skips every square of that fire and keeps patrolling. The patrol arm (no detector) does not track.

## 6. Arms and batches (two UAVs, halves partition, shared map, per-fire de-duplication; per-arm tau and s, f from V2/V2c)

| batch | arms | runs |
|---|---|---|
| 1 (must-have) | `patrol2` (no detector), Model A `A0 A1 A2`, Model B `B2s0 B2s1 B2s2`, Model C `C100s0 C100s1 C100s2` | 10 x 8 = 80 |
| 2 (after batch 1) | `C10s0 C10s1 C10s2` (2 real clips + synthetic), `R10s0 R10s1` (the same 2 clips only; seed 2 was never completed) | 5 x 8 = 40 |

One queue, batch 1 entirely before batch 2, so batch-1 results are complete even if batch 2 is cut. Within a batch: scenario-major,
rotating arm order (as V2). Strictly sequential. Run tags `v3-<arm>-<seed>`.

## 7. Metrics (window 0..T = 900 s, both UAVs; computed by `eval/level3_v3_analyze.py` from fog-side logs)

Fog now logs every UAV pose at 2 Hz (`pose_<tag>.csv`: position, altitude, heading, planner mode, target square) and each square's
ignition and burn-out time. "In camera view" = the square's centre lies in the camera footprint computed from the logged pose with the
experiment camera (60 deg down, 78 deg HFOV, 1280 x 720) by `sim/camera.py`: the same footprint the map uses for its looks.

New:
- **M1 fire in view after first detection:** share of the 2 Hz ticks from the first correct detection to T in which at least one UAV
  has a burning square in view. Runs with no correct detection: not defined for M1, counted and reported (and M1' = share of all ticks
  0..T with fire in view, defined for every run, reported alongside).
- **M2 new squares seen soon:** of the squares that start burning at 0 < t <= T - 120 s (the start square excluded), the share that were
  in some UAV's view while burning within 120 s of igniting.
- **M3 time on false alarms:** UAV-seconds (both UAVs summed) spent diverting to or tracking a target square that has no square within
  1 (Chebyshev) that has started burning by that moment.
Kept from V2: first correct detection (s), first visit of the start square by either UAV (s), coverage at T, false detection records.
Times not observed by T are capped at 900 s and reported as capped. Descriptive: UAV-seconds in TRACK, share of all burning squares
ever in view, burned squares at T.

## 8. Pilot (calibration scenario 3001 only; not a result)

5 flights at the frozen settings: `patrol2, A0, B2s0, C100s0, R10s1` (R10s1 = the noisiest detector, to see false-alarm behaviour).
Checks: every run completes; the new logs are written and every metric computes; TRACK is entered and left as specified; per-flight
wall clock (gives the final time estimate, section 10); the map-rule trigger of section 4. Pilot runs are never counted. Any code fix
after the pilot is listed in section 10 before the held-out queue starts.

## 9. Questions and reading rule (written now)

Family value per scenario = mean over the family's seeds (patrol2 has one). Each scenario has its own start square, so the 8 held-out
scenarios are 8 independent clusters (V2 had 4). **Reading rule:** a direction is reported as consistent when the family mean
difference and at least 6 of the 8 scenario differences have the same sign (ties, e.g. both capped, are excluded and reported);
otherwise "no clear direction". With 8 clusters the smallest exact two-sided sign-flip p is 0.008, but no test is used and nothing
is called significant. Timing differences under 70 s are within the run-to-run noise measured in V2c and are read as "about equal".

1. **Model comparison in flight (batch 1, primary):** A vs B, C100 vs B, C100 vs A on M1, M2, M3, first correct detection, false
   detection records.
2. **Against the patrol:** each detector family vs `patrol2` on first visit of the start square, coverage at T and M2 (the patrol
   does not track; it shows what flying the pattern alone gives).
3. **Scarce real data in flight (batch 2):** C10 vs R10 on M3 (false alarms), M1 (time on the fire), first correct detection, false
   detection records, M2. Question: does adding synthetic images to only 2 real clips make the drone perform better, not just score
   better on images (Boreal v2 test mAP50: R10 0.525 vs C10 0.855, 2 completed seed pairs)? R10 has 2 seeds, C10 3: family means are
   compared, not seed pairs.

Limitations stated in advance: the fire is a 2D cellular automaton with made-up but fixed rates, not a calibrated fire model; the fuel
map is not drawn into the camera's ground texture (the detectors never saw roads or water, so drawing them would mix a new perception
test into the flight test); plume lean does not follow the wind; in-domain caveat for A and C (same 2.5D generator); detector-driven
timing carries about +-70 s run-to-run noise (V2c).

## 10. Frozen values and pilot outcome (appended 2026-12-05, before any held-out flight)

**Fire settings (frozen, `eval/level3_v3_fire.json`).** Rule version 1 (section 3) found no admissible candidate; so did a first
disclosed amendment (early spread at 300 s); the second disclosed amendment drops the early-spread criterion (reasons in
`eval/level3_v3_fire_calibration.py`). Both amendments were made on the 12 calibration scenarios only. Chosen: p_ignite 0.0015,
B = 480 (forest burns 240-720 s, grass 120-360 s), mean burned share at 900 s 0.199 (band met 11/12, still burning at T 12/12; 3 of 12
calibration fires spread slowly in the first 5 minutes, kept). The held-out fires were afterwards drawn offline for the arrival-time
figures (fire only, no flight): 4020's fire never spreads (only the start square burns, then goes out) and 4002 burns 58 squares.
Both stay in the set (the list is pinned; replacing scenarios after looking would be selection). 4020 is a "fire that dies out"
boundary case: M1 can only be defined there if a drone sees the start square in its 4-12 minutes.

**Pilot (calibration scenario 3001, 5 flights, `local_data/level3_v3/pilot/`; not a result).** All 5 completed; every new log and metric
computed (`eval/level3_v3_analyze.py`). Wall clock per flight 1,021-1,036 s (mean ~1,030 s). The start square (9,6) is on the east edge:
A0 and C100s0 first saw the fire at 834 s and 810 s, went straight into TRACK (true tracking 19.5 / 56.5 UAV-s, no false alarm); the
patrol never had it in view.

**Map-rule trigger (section 4): FIRED.** B2s0 spent 940 UAV-s on false-alarm targets (limit 225 s; R10s1, not a trigger arm: 852 s). Both
UAVs entered TRACK on empty squares, (4,4) and (0,7), and never left: Model B at its calibrated threshold (0.01) fires again and again
at the same empty squares (412 false detection records, e.g. 32 at (4,4)), so its belief there stays near 1.0 and, by the rule "leave only
when belief drops", the UAV stays; its scattered false hits also keep adding squares to the "fire". As pre-registered, the map rule for
**every arm** is switched to `decay_mode: unconfirmed` (squares with >= 3 hits never decay; others keep the 120 s half-life),
`eval/v3_map_params.json` regenerated. Expected effect, stated before any held-out flight: it removes stray single false hits but
probably not the lock on squares where B fires repeatedly (those become "confirmed"). The TRACK rule itself is **not** changed: no new
rule was tuned on the pilot. A lock-on by noisy detectors is therefore a likely v3 result, reported as such (M3).
One check flight of B2s0 with the fallback rule (`local_data/level3_v3/pilot_fallback/`) was stopped at boot by the host (low memory on
the 2 GB VM), not by the run; it is not counted and was not repeated.

**Time estimate (measured).** ~1,030 s per flight: batch 1 (80 flights) ~23 h, batch 2 (40 flights) ~11.5 h, total ~34.5 h.

---

## Results (held-out, 120 flights, 2026-12-05 18:54 to 2026-12-07 06:33 UTC)

Full tables: `docs/experiments/level3_v3/summary.md` (generated), per flight `per_run.csv`, contrasts `contrasts.json`; flight logs in
`local_data/level3_v3/final/results/` (not committed). Fire check: all 120 flown fires match the offline simulation
(`eval/level3_v3_figures.py --check`, 0 mismatching runs). Read with the section 9 rule (>= 6 of 8 scenarios share the sign of the mean;
timing differences under 70 s = about equal; no significance claims). Map rule for every arm: `unconfirmed` (section 10).

**Run log.** 120/120 completed, no failed attempt. The VM restarted on 2026-12-06 during the teardown of v3-R10s0-4003: its result files
were empty on disk (data not flushed). Its results were never read; it was re-flown unchanged on 2026-12-07 (same config), and the empty
copy is kept as `v3-R10s0-4003.stale_lost_vm_crash`. The flight started at the time of the restart (v3-R10s1-4003) was re-flown from
the start by the resumable queue (partial copy `.stale*`).

Family means over the 8 scenarios (each scenario = mean over seeds):

| | patrol2 | A | B | C100 | C10 | R10 |
|---|---|---|---|---|---|---|
| M1 fire in view after first detection | - | 0.895 | 0.432 | 0.890 | 0.835 | 0.308 |
| M3 time on false alarms (UAV-s, of 1,800) | 0 | 9 | 586 | 11 | 114 | 636 |
| first correct detection (s, 900 = none) | 900 | 425 | 426 | 439 | 445 | 376 |
| M2 new burning squares seen within 120 s | 0.23 | 0.18 | 0.19 | 0.15 | 0.17 | 0.14 |
| coverage at 900 s | 0.63 | 0.47 | 0.35 | 0.48 | 0.45 | 0.28 |
| first visit of the start square (s) | 528 | 647 | 714 | 670 | 690 | 771 |

**Q1 (A vs B vs C100).** Once the fire is detected, A and C100 keep it in view ~89% of the time against 43% for B (7/7 scenarios with a
detection), and spend ~10 UAV-s on false alarms against 586 for B (8/8). Cause, seen in the logs: B fires again and again on the same
empty squares, its belief there stays near 1, and under "leave only when belief drops" both UAVs stay on them (the pilot finding; the
`unconfirmed` fallback did not remove it, as expected in section 10). Time to the first correct detection does not differ (~430 s, no
clear direction). A and C100 do not differ on any metric.

**Q2 (detector arms vs patrol).** The patrol covers more of the map (0.63 vs 0.35-0.48, 8/8) and reaches the start square earlier
(7/8 or 8/8) for every family: a tracking UAV stops searching. No family is consistently better or worse than the patrol at seeing
newly burning squares within 120 s (M2). The patrol has no detector, so it never declares a fire (its "first detection" is 900 s).

**Q3 (C10 vs R10: does synthetic data added to 2 real clips help in flight?).** Yes, on the pre-registered flight metrics: C10 spends
522 UAV-s less on false alarms (8/8 scenarios) and keeps the fire in view 53 points more of the time after detection (6/7). The first
correct detection is about equal (+69 s for C10, under the 70 s noise line). M2 shows no clear direction. R10 has 2 seeds, C10 3.

**Limits.** 8 scenarios; seeds within a scenario are not independent. One fire (4020) never spreads. Plume images do not follow the
fire's wind and the fuel map is not drawn in the camera images (section 3). TRACK and the map rule were fixed before the held-out run
and not tuned; the B / R10 lock-on is a result of this rule set, not of the detector alone.

## Limitation found after the run (appended 2026-12-08; the pre-registration and results above are unchanged)

"New squares at the front are therefore visited first" (section 4) held only for squares already on the map. TRACK chose among squares
the map already believed hot; from the 70 m stand-off the footprint holds about one square, so neighbours that caught fire were rarely
looked at and the spread seldom reached the map. In 38 of 103 tracking flights a UAV kept one TRACK target for >= 300 s (34 watched a
single square all flight). The model comparisons stand (every arm flew the same rule); claims about following the spread do not.
Fixed in v3.1 (`level3_v31.md`); v3 re-measured with the fire-focused measures in `level3_v3_fire/` (post hoc).
