# V2 experiment: does synthetic data help when real data is scarce? (pre-registration)

Written 2026-11-30, **before any training**. Status: planned. Results will be appended below the line; nothing above it changes after launch.

## Question

Model A (synthetic only) is far below Model B (real only) on real smoke (Boreal v2 test mAP50 0.512 vs 0.899). The practical question
for synthetic data is different: when only a little real footage exists, does **adding** our synthetic images to it help, and does the
benefit shrink as real data grows?

## Design (frozen)

| factor | levels |
|---|---|
| real data | nested whole-clip subsets of the frozen Boreal v2 **train** partition: r10 (2 clips, 417 frames, 12.0%), r25 (5 clips, 961, 27.8%), r50 (9 clips, 1,773, 51.2%), r100 (18 clips, 3,462) — `docs/experiments/v2_data_efficiency/subsets.json`, built by `eval/v2_data_efficiency_subsets.py` (seed 20261130, site round-robin) |
| condition | **real**: subset only. **mixed**: subset + all 3,479 `synth_smoke_v1` train images (frozen, unchanged) |
| seeds | 0, 1, 2 |
| reference | real r100 = the existing Model B v2 seeds (not retrained); synthetic-only = the existing Model A seeds |

21 new trainings (real r10/r25/r50, mixed r10/r25/r50/r100, 3 seeds each).

**Equal compute:** every run gets the image presentations of one Model B v2 training: `epochs = round(100 x 3462 / n_train)`
(real r10 830, r25 360, r50 195; mixed r10 89, r25 78, r50 66, r100 50); `patience = epochs`. A mixed run therefore sees fewer real
images per epoch-equivalent than a real-only run; this is the intended trade-off at a fixed budget. Everything else is the Model B v2
recipe (YOLOv8s from COCO, imgsz 640, batch 32, AdamW lr0 0.002, momentum 0.9, warmup_bias_lr 0.0, deterministic, `cache=ram` when the
host has the RAM, as in Boreal v2). Checkpoint = `best.pt` by fitness on the **full** Boreal v2 val split for every run.

**Evaluation:** `eval/run_matrix.py` (the one harness), conf floor 0.001, IoU 0.5, operating point 0.25, on `boreal_v2_test`,
`boreal_v2_test_pos`, `boreal_v2_test_neg`, `synth_test_pos`, `synth_test_all`, 1000 clip-clustered bootstrap resamples; external
FASDD smoke-positive (exploratory, as in V1) on the pod, FireMan primary locally on CPU.

**Primary outcome:** Boreal v2 test mAP50, mean and SD over 3 seeds, mixed minus real at each real fraction.
**Reading rule (written now):** a fraction "shows a benefit" only if all 3 seed pairs have mixed > real (paired by seed) and the
mean difference exceeds the larger of the two arms' seed SDs. Otherwise it is "no clear difference". Bootstrap intervals are test-set
sampling only (8 clips), as in V1. No significance claim with n = 3.

**Secondary:** empty-scene false positives on `boreal_v2_test_neg` (65 frames) and on synthetic negatives; synthetic test mAP50; FASDD.

## Known limitations (stated before the run)

- 8 test clips: wide intervals; the result depends on one clip assignment.
- r10 has 2 clips from 2 sites; which clips are chosen matters (one fixed draw, not resampled).
- Equal-compute epochs differ by condition (830 vs 89 at r10); the learning-rate schedule spans the run in both, but schedule length
  is confounded with dataset size by construction.
- The synthetic set keeps its known edge-touch mismatch (0.76 vs 0.30).

## Compute

One RunPod pod, 4x RTX 4090 (secure, US-IL-1, $3.56/h at creation check), one training per GPU, job
`eval/runpod/v2_data_efficiency_job.py` under `pod_supervisor.py` from a git checkout of the pinned commit. Hard timeout 9 h
(worst case about $33, under the owner's 2026-11-30 limits). Spend is recorded in `docs/project-status.md`.

**Attempt log (before any result):** 4x 4090 was not available in US-IL-1; attempt 1 (`v2_dataeff`, pod `lgjm00a80iqumd`, 2x RTX 4090,
$1.78/h) was stopped by hand after about 13 minutes because epochs took about 17 s with the GPUs about 3% busy (per-epoch checkpoint writes
to the network volume). Attempt 2 (`v2_dataeff_try2`) trains on the pod's local disk and copies each finished run to the volume, starts the
most important arms first (mixed r100, then mixed r50/r25/r10, then real r50/r25/r10), and stops STARTING trainings after 17.5 h so the
evaluation always runs (hard timeout 20 h, worst case about $36). No protocol setting changed; attempt 1 produced no checkpoint.

**Attempt 2 outcome (2026-11-30 05:39 to 2026-12-01 01:34 UTC, pod `bss6j84o2gbyvo`, commit bee3f0a):** 20 of 21 trainings completed
the full equal-compute schedule. `real_r10_seed2` started last (15.8 h in) and was cut by the job's own training limit at epoch 661 of 830;
it is **excluded** (incomplete), so real r10 has 2 seeds. Training on local disk ran at the expected speed (mixed ~4,300 s per run, real r10
~12,000 s). Evaluation then ran at only ~2.6 images/s because each model re-read the test images from the network volume; after 5 of 26
models the supervisor's 20 h hard timeout stopped the pod before export. Nothing was lost: checkpoints, training logs and
`models_evaluated.json` were on the volume (read back with a short reader pod, `local_data/v2_dataeff/reader1/`). One further defect: the job
listed the `.pt` checkpoints in the same export manifest as the results, and `results_server.py` refuses a whole manifest that names a
blocked file, so even a timely fetch would have received nothing. Fixed by the evaluation-only rerun below.

**Evaluation rerun (`eval/runpod/v2_dataeff_eval_job.py`, commit 3bcc7ac, pod `agj95tubc9c19m`, 1x RTX 4090 $0.89/h, hard timeout 5 h):**
the same 26 models (hashes re-verified), the same harness, datasets and bootstrap, with the test sets and checkpoints copied to local disk
first. Output in a new directory `eval_rerun_<n>/`; attempt-2 files are untouched. The checkpoint names are now on the server's opt-in
allowlist, so the checkpoints download with the results.

---

## Results (evaluated 2026-12-01; generated tables in `docs/experiments/v2_data_efficiency/results.md`, `results.json`)

Evaluation rerun completed in 72 min (job rc 0, internal and FASDD both rc 0, 26 models, 130 internal cells + 26 external cells).
The references reproduce V1 exactly through this harness (Model B v2 Boreal test 0.899 ± 0.027, Model A 0.512 ± 0.095, FASDD 0.224 / 0.408).
Real r10 has n = 2 seeds (seed 2 incomplete, excluded as recorded above).

**Primary: Boreal v2 test mAP50, mean ± SD over seeds**

| real data | real only | real + 3,479 synthetic | mixed - real (paired) | pre-registered reading |
|---|---|---|---|---|
| 0% | - | 0.512 ± 0.095 (Model A) | | reference |
| r10 (2 clips, 417 frames) | 0.525 ± 0.082 (n=2) | **0.855 ± 0.025** | +0.334 | mixed better |
| r25 (5 clips, 961) | 0.870 ± 0.016 | **0.943 ± 0.004** | +0.073 | mixed better |
| r50 (9 clips, 1,773) | 0.904 ± 0.019 | **0.954 ± 0.003** | +0.050 | mixed better |
| r100 (18 clips, 3,462) | 0.899 ± 0.027 (Model B v2) | 0.889 ± 0.016 | -0.010 | no clear difference |

**Secondary**
- Empty Boreal frames with a false box at 0.25: real r10 43% vs mixed r10 4%; real r50 15% vs mixed 2%; r25 and r100 no clear difference.
- Synthetic test mAP50: every mixed model 0.995 (they keep Model A's in-domain skill); real-only 0.26-0.64.
- FASDD smoke-positive (external, exploratory): mixed better than real at every fraction (+0.12 to +0.23). Mixed r100 0.348 vs Model B 0.224;
  Model A alone is still highest on FASDD (0.408).

**Reading.** By the pre-registered rule, adding the synthetic images helps clearly when real footage is scarce (r10, r25, r50) and makes no
clear difference once all 18 real clips are used. Adding them also cut seed-to-seed spread 3-6x at r10-r50. With 10% of the real clips plus synthetic
images, the model (0.855) comes within 0.05 of Model B trained on all real clips (0.899). At full data, the mixed model ("Model C") matches
Model B on Boreal while keeping synthetic-domain skill and doing better on FASDD.

**Caveats.** The 8 test clips make intervals wide: clip-clustered 95% bootstrap for seed 0, real r10 [0.29, 0.82] vs mixed r10
[0.77, 0.94]; for r50/r25 the per-seed intervals overlap, so the seed consistency (rule) is the evidence, not separation of intervals.
The results are not monotone in real data (r50 >= r100 in both conditions), which shows that clip composition matters as much as
quantity on this test set; r10 is one fixed draw of 2 clips. Equal compute means r10 runs used many more epochs (830 real / 89 mixed).
Checkpoints: `models/MODELS.md` (V2 data-efficiency section); local copies in `local_data/v2_dataeff/eval1/` (not committed).

## Follow-up: FireMan primary (exploratory, run 2026-12-02 on the laptop CPU; not pre-registered)

The 20 checkpoints on the 750 FireMan primary frames (one 2023 burn day, 5 videos), same harness and settings as the V1 external
evaluation (`eval/datasets_external_v2_dataeff.yaml`; report `docs/external_eval/v2_dataeff_fireman_primary.md`, generated by
`eval/v2_fireman_report.py`; predictions in `local_data/external_eval/runs/ext_v2_dataeff_fireman_primary/`). Descriptive only: one burn day.

| real fraction | mAP50 real only | mAP50 real + synthetic | reading rule (descriptive) |
|---|---|---|---|
| r10 | 0.698 ± 0.097 (n=2) | 0.668 ± 0.235 | no clear difference (0/2 seed pairs higher) |
| r25 | 0.562 ± 0.097 | 0.798 ± 0.043 | mixed higher (3/3) |
| r50 | 0.801 ± 0.112 | 0.847 ± 0.008 | no clear difference (2/3) |
| r100 | 0.683 ± 0.177 (= Model B v2) | 0.821 ± 0.125 | no clear difference (3/3 higher, but within seed SD) |
| synthetic only | | 0.462 ± 0.173 (= Model A) | |

Reading: on footage from a different team and year, the large Boreal gain at r10 (0.525 -> 0.855) **does not reappear** (seed spread is
very wide: the three mixed r10 seeds score 0.40, 0.75 and 0.85). Adding synthetic images raised FireMan mAP50 on average at r25, r50 and r100, and
by the rule only at r25. Where it helped, it mostly raised recall (r25: 0.36 -> 0.71) and also drew more false boxes per frame at r25 and
r50. So the external evidence for "synthetic as a supplement" is weaker and less consistent than on Boreal; Boreal's r10 result may
partly reflect what the two chosen Boreal clips lack. FASDD (scored in the GPU job) pointed the same way as Boreal at every fraction.

## Post-audit notes (Codex read-only audit, 2026-12-04; `docs/handoffs/v2_audit.md`, verdict ACCEPT WITH CORRECTIONS)

- **r10 was read under an amended rule.** The registered rule needs all 3 seed pairs to favour mixed. Real-only r10 seed 2 was
  incomplete (epoch 661/830) and excluded, so the analyzer (`eval/v2_data_efficiency_analyze.py`) applied the rule to the **2 available
  pairs**, with the larger SD taken from the available arm samples. Correct reading: "r10 favoured mixed on both completed pairs (available-pair
  reading)"; arm means 0.525 (n = 2) and 0.855 (n = 3), +0.334 over the 2 matched pairs. r25, r50 and r100 readings agree with the original rule.
- **False boxes on empty frames:** "43.1% -> 3.6%" is the share of empty frames with a false box at confidence 0.25 (r10). The direction is not
  general: at r25 false boxes per frame rose 0.072 -> 0.196; at r100 they fell 0.227 -> 0.184.
- **Budget wording:** runs had approximately matched image presentations, not identical compute.
- **r50 vs r100:** the ordering alone cannot establish how much clip composition matters; it is not claimed.
- The FireMan 20-checkpoint comparison was named in the plan but its reading was not separately pre-registered; it stays exploratory.
