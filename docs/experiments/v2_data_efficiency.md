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

## Results

(not yet run)
