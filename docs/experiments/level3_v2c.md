# Level 3 v2c: do synthetic-supplemented detectors ("mixed" training) fly better? (pre-registration)

Written 2026-12-02, **before any held-out v2c run**. Status: done (results appended 2026-12-03). Calibration (below) uses calibration scenarios only; results will
be appended below the line.

## Question

The data-efficiency experiment (`v2_data_efficiency.md`) showed that adding the 3,479 synthetic training images to real Boreal footage
raises Boreal test mAP50 a lot when real footage is scarce (10% of clips: 0.525 -> 0.855) and makes no clear difference with all of it
(0.899 vs 0.889). Does that offline gain carry into the closed loop?

1. **Model C vs Model B** (full real data, with vs without synthetic): `C100` = `mixed_r100_seed0-2` against `B2` = `real_boreal_v2`
   seeds 0-2 (the r100 real-only checkpoints *are* the Model B v2 seeds).
2. **Scarce real data** (2 real clips, with vs without synthetic): `C10` = `mixed_r10_seed0-2` against `R10` = `real_r10_seed0-1`
   (seed 2 of `real_r10` was cut short in training and is excluded, as in `v2_data_efficiency.md`).

## Design (frozen)

Everything from Level 3 v2 (`level3_v2.md`) is reused unchanged: the 8 held-out scenarios, fire settings (`fire_model.clock: run`),
camera, single UAV, T = 600 s, frame every 4 s, strictly sequential runs (scenario-major, arm order rotated per scenario), and the **map
planner** (`mapping/probability_map.py`) with its fixed values (prior 0.01, half-life 120 s, clamp [-6, 6], p_go 0.5, p_keep 0.25).

Arms (12 x 8 scenarios = 96 runs, `eval/level3_v2c.py plan/queue`):

| arm | checkpoint | real training data | synthetic |
|---|---|---|---|
| `baseline` | none (patrol) | - | - |
| `B2s0m..B2s2m` | Model B v2 seeds 0-2 (= real r100) | all 18 clips | no |
| `C100s0m..C100s2m` | `mixed_r100_seed0-2` | all 18 clips | yes |
| `C10s0m..C10s2m` | `mixed_r10_seed0-2` | 2 clips | yes |
| `R10s0m, R10s1m` | `real_r10_seed0-1` | 2 clips | no |

`baseline` and `B2s*m` are re-run in this queue (same code, same days) so every contrast is within one queue; their Level 3 v2 values are
shown next to them only as a reproducibility check. Checkpoints are verified by SHA-256 (`models/MODELS.md`, `perception/detector.KNOWN_SHA256`).

**Per-arm threshold and map rates, from calibration data only, by the frozen rules:**
- Threshold: the Level 3 rule (argmax F0.5, ties to the higher tau) on the 640 **cached calibration frames**
  (`local_data/level3/calibration`, scenarios 1001/1002/1003/1005), each checkpoint at detector floor 0.01, on the extended grid
  0.01-0.70 that Model B ended on (amendment 1 of `eval/level3_thresholds.json`). The grid was fixed before any v2c checkpoint was scored.
  The B2 arms keep their frozen thresholds and map rates (`level3_thresholds.json`, `v2_map_params.json`).
- Map rates s, f: the `eval/v2_map_params.py` formula (Laplace-smoothed recall and per-cell false rate at the chosen tau).
- Outputs: `eval/level3_v2c_thresholds.json`, `eval/v2c_map_params.json` (`eval/level3_v2c.py detect/select/params`).

## Questions and reading rules (written now)

1. *Model C vs Model B* (primary): `C100` vs `B2`, per ignition cell (4 clusters) and scenario (8), on (a) first visit of the ignition
   cell, (b) false-target diversion (HUD seconds), (c) first true detection, (d) coverage at 600 s; plus runs that never reached the
   ignition cell. Family value per scenario = mean over seeds. Direction counts only: with 4 clusters the smallest exact sign-flip p is
   0.125, so **nothing here can be significant**, and it is not reported as such.
2. *Scarce real data*: `C10` vs `R10`, same metrics and rule (R10 has 2 seeds, C10 has 3: seed means are compared, not seed pairs).
3. *Perception vs patrol*: each family vs `baseline` on (a).
4. *Map quality*: ignition-cell belief reaching 0.5; cells pushed to p >= 0.5 that never burned (Chebyshev > 1 from every burned cell).
5. *Reproducibility (descriptive)*: this queue's `baseline` and `B2` against the same arms in Level 3 v2.

## Known limitations (stated before the run)

Everything listed for Level 3 v2. In addition: the simulator's camera frames are rendered with the same 2.5D generator that made the
synthetic training images, so any detector trained with synthetic images is partly **in-domain** in the simulator. A C-over-B gain
here may reflect domain match with the simulator rather than better real-world perception; the offline Boreal/FireMan/FASDD numbers are
the real-imagery evidence. Under detector load SITL runs about 2% slower than the fire clock (measured in `level3_multi.md`); all detector
arms share this, the patrol does not. Thresholds differ by arm. 8 test clips behind the offline numbers; 4 ignition cells here.

---

## Calibration (calibration scenarios only; filled in before the first held-out run)

Run 2026-12-02 08:51-09:39 UTC (`eval/level3_v2c.py detect/select/params`; 640 cached frames per checkpoint, floor 0.01). Chosen by the frozen rule:

| arm | tau | precision | recall | false boxes / frame | empty-frame alarm rate | map s | map f | hits to divert |
|---|---|---|---|---|---|---|---|---|
| C100s0 | 0.2 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9963 | 0.00117 | 1 |
| C100s1 | 0.35 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9963 | 0.00117 | 1 |
| C100s2 | 0.15 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9963 | 0.00117 | 1 |
| C10s0 | 0.35 | 1.0 | 0.9962 | 0.0 | 0.0 | 0.9925 | 0.00117 | 1 |
| C10s1 | 0.15 | 0.9974 | 1.0 | 0.0016 | 0.0058 | 0.9963 | 0.00233 | 1 |
| C10s2 | 0.4 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9963 | 0.00117 | 1 |
| R10s0 | 0.05 | 0.7801 | 0.8835 | 0.3141 | 0.4181 | 0.8806 | 0.23561 | 4 |
| R10s1 | 0.01 | 0.7591 | 0.8609 | 0.7406 | 0.5029 | 0.8582 | 0.55403 | 11 |

Read before any held-out run:
- The mixed checkpoints (C100, C10) score like Model A on the simulator's rendered frames (precision and recall about 1.0): they need one hit to
  divert. This is the in-domain effect named under Known limitations, now measured: in the simulator they are effectively synthetic-domain detectors.
- The real-only r10 checkpoints are very noisy here. `R10s1` selects tau 0.01, the grid edge (as B2s0/B2s1 did), with a per-cell false rate
  of 0.55: under the frozen map formula it needs 11 consecutive hits to divert, so in flight it will behave close to a patrol. This is the
  frozen rule applied as written; it is not tuned.
- B2s0-2 keep their frozen V2 values (tau 0.01/0.01/0.02, 2-3 hits).

## Results

Run 2026-12-02 10:03 UTC to 2026-12-03 04:53 UTC (`local_data/level3_v2c/final/queue.log`): 96/96 runs ok, about 706 s wall each, no retries.
Generated by `python3 eval/level3_v2c_analyze.py --runs local_data/level3_v2c/final/results --out docs/experiments/level3_v2c`
(`summary.md`, `per_run.csv`, `contrasts.json`). Family value per scenario = mean over seeds; times capped at 600 s where not observed.

| metric (mean over 8 scenarios) | patrol | Model B (B2) | C100 (all real + synth) | R10 (2 clips) | C10 (2 clips + synth) |
|---|---|---|---|---|---|
| first visit of ignition cell (s) | 196 | 252 | **182** | 244 | 212 |
| first true detection (s) | none | 140 | 145 | 146 | 151 |
| ignition-cell belief reaches 0.5 (s) | - | 327 | **165** | 418 | 179 |
| false detection records per run | 0 | 27.5 | 0.25 | 64.9 | 1.1 |
| false-target diversion (HUD s) | 0 | 4.0 | 0 | 22.3 | 0.2 |
| true-target diversion (HUD s) | 0 | 163 | 276 | 52 | 258 |
| never-burning cells pushed to p >= 0.5 | - | 0.46 | 0 | 0.25 | 0.04 |
| coverage at 600 s | 0.22 | 0.18 | 0.18 | 0.20 | 0.18 |
| runs that never reached the ignition cell | 0/8 | 1/24 | 0/24 | 1/16 | 1/24 |

**1. Model C vs Model B (primary).** C100 reached the ignition cell 70 s sooner on average: sooner in 3 of 4 ignition cells and 5 of 8
scenarios. Its map was cleaner: near-zero false detections (0.25 vs 27.5 records per run), no false-target diversion, no never-burning
cell pushed hot, and the ignition cell's belief crossed 0.5 at 165 s vs 327 s. First true detection is the same (145 vs 140 s; the camera
sees the fire at about the same moment, the difference is what the map does next). By the pre-registered rule this is a direction count
only, and it must be read with the reproducibility check below: Model B's own family mean moved by 68 s between two queues.

**2. Scarce real data.** C10 reached the ignition cell 32 s sooner than R10 (3 of 4 cells, 5 of 8 scenarios), with 1 false record per run
instead of 65 and 0.2 s instead of 22 s of false-target diversion. R10's worst run (`R10s0m-2014`) spent 320 s on a false target and never
reached the ignition cell. C10's one censored run (`C10s0m-2005`) is different: it found the fire at 178 s and spent 398 s on true fire
cells, but on the spreading front, never the ignition cell itself.

**3. Against the patrol.** C100 is the first detector family whose map planner is not slower than the patrol on first visit
(-14 s, 2 of 4 cells either way: a tie). Model B (+56 s, 4/4 cells later) and R10 (+49 s, 8/8 scenarios later) were slower; C10 is a tie
(+17 s, 2/2 cells). Every detector family detects the fire (about 140-150 s) where the patrol never reports one; every one covers less
ground (0.18-0.20 vs 0.22) because it stays on the fire.

**4. Map quality.** Mixed-trained maps are the cleanest measured in any Level 3 run: belief at the ignition cell crosses 0.5 about twice as
fast as Model B's, and almost no false hot cells.

**5. Reproducibility (descriptive).** The patrol reproduced to within 4 s in every scenario (median |difference| 1.5 s). Model B did not:
for the same 24 (seed, scenario) pairs, the median |difference| in first visit was 34 s, 4 runs that never reached the ignition cell in
Level 3 v2 did reach it here (and 1 went the other way), and the family mean moved from 320 s to 252 s (false-target time 16.9 -> 4.0 s).
Nothing was changed between the queues (same code, checkpoints, thresholds and map rates). Detector arms are chaotic: a frame a second
later gives a different detection, which can send the drone a different way. **So a single queue's Model B number carries roughly
+/- 70 s of run-to-run noise, the same size as the C100-B gap.** The cleaner-map results (false records, false hot cells, belief at 0.5)
are far larger than that noise and are the robust part of this experiment; the 70 s first-visit gain is not distinguishable from it.

**Reading.** In the simulator, adding synthetic images to the training set makes the detector nearly noise-free, and the map planner then
gets to the fire about as fast as the patrol while reporting it at about 145 s (the patrol never reports it). **This is the in-domain effect stated before the run**:
the simulator renders frames with the same 2.5D generator that made the synthetic training images (calibration already showed precision
and recall about 1.0). It shows what the map planner does with a clean detector, not that mixed training makes better real-world
perception; for that, the offline evidence (Boreal: gain only with scarce real data; FireMan: smaller, inconsistent gain) is what counts.

Not done: the SITL clock-rate check of `level3_multi.md` was not repeated (single-UAV runs; all detector arms run the same detector load
and the slip measured there was 2-2.5% for every detector arm).

## Post-audit notes (Codex read-only audit, 2026-12-04; `docs/handoffs/v2_audit.md`, verdict ACCEPT WITH CORRECTIONS)

- **Supplemental, not pre-registered:** "false detection records per run" (the 27.5 -> 0.25 headline) and true-target diversion. They are
  descriptive; the registered outcomes are the ignition-cell visit, false-target diversion, coverage and first true detection.
- **Name the event:** 145 s is C100's *first correct detection*; 165 s is when its ignition-cell belief crossed 50%. "182 vs 196 s" (C100 vs
  patrol) is first visit of the ignition cell, capped at 600 s, an observed comparison with a 2/2 cell split. A C10 run detected smoke at 178 s
  and followed the spreading front without visiting the ignition cell, which is why the endpoint must be named.
