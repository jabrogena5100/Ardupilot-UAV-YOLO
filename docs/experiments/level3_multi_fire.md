# Level 3 multi-UAV, follow-up: "closer UAV goes" decided per fire instead of per cell (pre-registration)

Written 2026-12-03, **before any counted run** (smoke runs, `local_data/level3_multi_fire/smoke/`, checks the plumbing and is not a
result). Status: planned. Results will be appended below the line.

## Why

In Level 3 multi (`level3_multi.md`), sharing one map did not get a UAV to the fire sooner. It pulled the second UAV onto the same fire:
time over burning cells about doubled (A 237 -> 491 s, B 251 -> 437 s), coverage fell (A 0.41 -> 0.31, B 0.36 -> 0.30), and the second UAV
spent about 250 s per run on burning cells in the *other* UAV's half (25 s with private maps). The cause is the de-duplication rule: a
UAV skips a hot cell only if a closer peer is diverting to **that cell**. A fire spans several cells, so the second UAV takes a
neighbouring burning cell. The owner asked to decide it **per fire** instead, and to re-fly the shared-map runs.

## The rule (code: `swarm_agent.py`, `_peer_fires` / `_fire_group`; config `perception.planner.dedup_scope: fire`; tests in `tests/test_v2_multi.py`)

- **A fire** = the group of cells with belief >= `p_keep` (0.25) in this UAV's map, linked when two cells are at most 2 cells apart
  (Chebyshev; `dedup_link_cells: 2`, so a one-cell gap is bridged), grown from the cell the peer announced (POSE field `inv`,
  unchanged); the announced cell is always in it. Groups further apart are separate fires (a false alarm elsewhere stays available).
- **Who goes:** the UAV closer to the fire (distance to the nearest cell centre in the group; within 1 m, the lower sysid). The other
  UAV skips **every** cell of that fire.
- **How long:** the owner keeps the fire while it announces any cell in it, and for 60 s after its last announcement (`dedup_hold_s`,
  set to the existing `investigate_cooldown_s` = 60 s; not tuned). After that, the fire is open again to either UAV.
- Unchanged: everything else, including the shared map itself (both UAVs' frames still update both maps), coverage, partition, camera,
  thresholds and map rates. The `cell` scope is the Level 3 multi behaviour, byte for byte.

**One change after the smoke run (recorded here before any counted run).** The first smoke run (`mf-A0F-2004`, link 1 = plain
8-connected groups) raised coverage only to 0.32 (per-cell shared run in Level 3 multi: 0.27; private: 0.46), and both UAVs were on the
fire together for about 66 s. Cause, from its belief log: the ignition cell (1,0) burned out, stopped smoking and fell below 0.25 at about
375 s, which split one fire into {(0,0),(0,1)} and {(2,0)}; UAV A owned one part, UAV B took the other. The link distance was raised to 2
to bridge such a gap. The smoke run used held-out scenario 2004 (seed A0), so this choice was informed by one held-out run: it was made from the mechanism (a burnt-out cell splitting a fire), with one value tried, and no other setting was changed. Smoke runs are not counted; scenario 2004 is re-flown in the queue like every other scenario.

## Design (frozen)

Everything from Level 3 multi is reused (2 UAVs, halves partition, shared detector service, 8 held-out scenarios, per-arm thresholds and
map rates, run-clock fire, strictly sequential runs, T = 600 s). Runner: `eval/level3_multi_fire.py plan/queue`.

Arms (13 x 8 scenarios = 104 runs):

| arm | rule | note |
|---|---|---|
| `patrol2` | no detector | reproducibility reference (deterministic in Level 3 v2c: within 4 s) |
| `A0S, A1S, A2S` / `B2s0S, B2s1S, B2s2S` | shared map, dedup **per cell** | the Level 3 multi shared arms, **re-flown in this queue** |
| `A0F, A1F, A2F` / `B2s0F, B2s1F, B2s2F` | shared map, dedup **per fire** | new |

The per-cell arms are re-flown rather than reused because Level 3 v2c showed that detector-driven runs do not repeat between queues
(Model B: family mean 320 -> 252 s with nothing changed). Every contrast below is within this one queue. The private-map arms are not
re-flown; their Level 3 multi values are shown only descriptively.

## Questions and reading rules (written now)

Families: AS, AF, BS, BF (mean over 3 seeds per scenario), patrol2.

1. **Primary: does per-fire de-duplication keep the second UAV on its own half?** F vs S within each model, per ignition cell
   (4 clusters) and scenario (8), on (a) coverage at 600 s (expected higher), (b) seconds the UAVs spent diverting to burning cells in
   the *other* UAV's half (expected lower), (c) seconds both UAVs were diverting to the same fire at once, approximate, HUD lines aligned by
   index (expected lower).
2. **Cost check:** F vs S on (d) first visit of the ignition cell by either UAV and (e) first true detection (expected about the same;
   the UAV whose half holds the fire finds it first either way), (f) false-target diversion.
3. **Map accuracy:** never-burning cells pushed to p >= 0.5, and the first time either UAV's belief at the ignition cell reached 0.5. With
   one UAV on the fire instead of two, the fire gets fewer looks, so its belief may rise more slowly; the map is still shared.
4. **Against the patrol:** AF and BF vs `patrol2` on (d).
5. **Reproducibility (descriptive):** `patrol2`, AS, BS here against the same arms in Level 3 multi.

Direction counts only: with 4 clusters the smallest exact sign-flip p is 0.125, so **nothing here can be significant**, and it is not
reported as such. Capped times (600 s) are lower bounds.

## Known limitations (stated before the run)

Everything listed for Level 3 multi. In addition: a fire is defined from each UAV's own copy of the map; with sharing the two copies
differ by about 0.0005 per cell, so the two UAVs almost always see the same groups, but not by construction. Two fires that touch become
one. Model B's false alarms next to the real fire join the fire's group. The 60 s hold is one fixed value. Per-fire de-duplication is
scored on coverage and diversion only; whether one UAV or two on a fire is better for the mission (tracking vs finding a second fire) is
still not scored.

---

## Results

Queue: 104/104 runs ok (`local_data/level3_multi_fire/final/`, 2026-12-03 10:28 to 2026-12-04 07:35 UTC). The laptop crashed once at
run 56 (`mf-B2s0S-2006`); the queue resumed, moved the partial folder aside (`results/mf-B2s0S-2006.stale*`, not analysed) and re-flew it.
Every run: `oracle_hazards: false`, per-run config recorded in `args.json` / `run_meta.json`, no `NullPerception` fallback in any log.
Tables: `docs/experiments/level3_multi_fire/summary.md` (generated by `eval/level3_multi_fire_analyze.py`), per run `per_run.csv`,
contrasts `contrasts.json`. Direction counts only; nothing here is significant (smallest possible p = 0.125).

Family means (8 scenarios, 3 seeds each; times capped at 600 s are lower bounds):

| | patrol2 | AS | AF | BS | BF |
|---|---|---|---|---|---|
| (a) coverage at 600 s | 0.469 | 0.294 | 0.415 | 0.276 | 0.335 |
| (b) diverting to the other UAV's half (s) | 0 | 254 | 19 | 265 | 174 |
| (c) both UAVs on burning cells at once (s) | 0 | 148 | 1.7 | 134 | 9.9 |
| (d) first visit of ignition cell (s) | 157 | 144 | 149 | 275 | 276 |
| (e) first true detection (s) | 600 | 106 | 106 | 115 | 116 |
| (f) false-target diversion (s) | 0 | 0.3 | 1.7 | 31.7 | 47.6 |
| never-burning cells at p >= 0.5 | - | 0.04 | 0.29 | 0.88 | 1.62 |
| ignition not visited by 600 s | 0/8 | 0/24 | 0/24 | 4/24 | 5/24 |

1. **Primary: per-fire de-duplication reduced cross-half diversion and raised coverage.** All three measures move the expected way for both
   models in all 4 ignition cells: coverage AF - AS +0.12 (8/8 scenarios), BF - BS +0.06 (7/8); time diverting into the other half
   AF - AS -235 s (8/8), BF - BS -91 s (7/8); both UAVs on the fire at once AF - AS -146 s (7/8, one tie), BF - BS -124 s (8/8).
   (b) and (c) are approximate HUD seconds in which a UAV's current *target* was a cell within one cell of an eventually burned cell
   (in the other half, for (b)); (c) aligns the two HUD logs by line index. They measure targeting, not time spent overhead.
   For Model A the second UAV rarely targets the other half (19 s). For Model B it still does (174 s); not diagnosed. A possible reason, not
   checked: its false alarms near the fire make the fire's group change shape, so the "the other UAV has this fire" hold drops out.
   Coverage stays below `patrol2` in all 8 scenarios for every arm (AF 0.415 vs 0.469): the UAV that owns the fire still spends its time on it.
2. **Cost check: timing changed little, with mixed directions.** First visit of the ignition cell (capped at 600 s): AF - AS +4.4 s,
   BF - BS +0.2 s, both 2/2 of 4 cells (no direction); BF - BS 3 earlier / 5 later by scenario, and BF misses rose 4/24 -> 5/24. First true detection: unchanged (106 / 106 s, 115 / 116 s). False-target diversion: AF - AS +1.4 s (negligible),
   BF - BS +16 s, mixed direction (1/3 cells, 3/5 scenarios).
3. **Map accuracy: slightly worse.** Never-burning cells at p >= 0.5 rise for both models (AF - AS +0.25 per flight, no cell lower;
   BF - BS +0.75, 0/4 cells lower, 6 of 8 scenarios higher). With one UAV instead of two looking at the fire area, wrong cells get fewer
   second looks to correct them (a hypothesis, not measured). Time for the ignition cell's belief to reach 0.5 is unchanged (AF - AS +1 s, BF - BS -8 s, mixed).
4. **Against the patrol:** unchanged from Level 3 multi. AF matches `patrol2` (-8 s, 2/2 cells); BF is slower in every cell and every
   scenario (+118 s), as BS is.
5. **Reproducibility (descriptive):** `patrol2` reproduces (coverage 0.469 both times, first visit 157 s; paired per-run change at most 1.3 s).
   AS 0.308 -> 0.294 coverage, family mean first visit 149 -> 144 s; BS 0.299 -> 0.276, 280 -> 275 s. **Family means agree within about 5 s, but
   individual detector flights do not:** pairing the two queues by arm and scenario, the median absolute change in first visit is 2.4 s
   for A (max 128 s) and 62 s for B (max 328 s), and B's misses went 1/24 -> 4/24. As in v2c, detector-arm flights carry run-to-run noise;
   the F-vs-S contrast rests on the concurrent per-cell arms flown in this queue, not on agreement with the earlier one.

**In one sentence:** deciding "the closer UAV goes" per fire instead of per cell reduced cross-half diversion and raised coverage by about
12 points for Model A (29% -> 42%; patrol 47%) and 6 points for Model B (28% -> 34%), with little change in time to the ignition cell
(mixed directions), and left slightly more wrongly "likely fire" cells on the shared map.

**Sensitivity (added after the Codex audit, 2026-12-04): scenario 2004 omitted.** The smoke run that set the link distance used held-out
scenario 2004 (see the amendment above). Without 2004 (7 scenarios, cells still 4): coverage AF - AS +0.121 (4/4 cells, 7/7 scenarios),
BF - BS +0.048 (4/4, 6/7); other-half diversion AF - AS -236 s (4/4, 7/7), BF - BS -71 s (**3/1 cells**, 6/7); both at once AF - AS -142 s
(4/4, 6/7, one tie), BF - BS -96 s (4/4, 7/7). Every primary direction holds except Model B's cross-half diversion, which falls in 3 of 4 cells.

Logging note: the agents' end-of-run `map: share=... dedup=...` summary line is missing in most runs of every arm (the agent is stopped
before it prints); the arm's settings come from the per-run config, and the behaviour difference between S and F arms confirms them.
