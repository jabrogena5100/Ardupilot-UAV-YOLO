# Level 3 v2c: do synthetic-supplemented detectors ("mixed" training) fly better? (pre-registration)

Written 2026-12-02, **before any held-out v2c run**. Status: planned. Calibration (below) uses calibration scenarios only; results will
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

(not yet run)
