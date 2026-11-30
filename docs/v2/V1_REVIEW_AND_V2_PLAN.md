# Wildfire Monitoring: what version 1 did, and the plan for version 2

Written 2026-11-30. **Status: proposal for discussion.** Nothing in the V2 sections has been built or run yet.
Every V1 number comes from a recorded artifact in this repo; the source file is named next to it.

---

## Part 1: Version 1 in one page

**Question.** If you train a smoke detector on computer-generated images instead of real drone footage, does it see smoke
differently, and does that change what an autonomous drone does when that detector steers it?

**What was built and run (frozen as the `baseline-L1-3-v1` freeze, pins in `docs/baseline/baseline_v1.json`):**

| piece | V1 state | source |
|---|---|---|
| Synthetic image generator | 2.5D: forest ground texture seen through a pinhole camera, flat smoke "billboards" placed on the ground, auto-labelled. 5,304 images (`synth_smoke_v1`). | `synthgen/`, `docs/datasets/synth_smoke_v1.md` |
| Model A | YOLOv8s trained on synthetic images, 3 seeds | `models/MODELS.md` |
| Model B | YOLOv8s trained on the real Boreal Forest Fire drone dataset (clip-disjoint v2 split), 3 seeds | `docs/experiments/boreal_v2_results.md` |
| Level 2: 2x2 matrix | One evaluation script for all four train/test combinations | `docs/report/final_report.md` §5 |
| External tests | FireMan (one Finnish controlled burn) and FASDD (mixed sources); neither model trained on them | `docs/external_eval/` |
| Level 3: drone runs | 56 ArduPilot SITL runs, single drone, 600 s each: no-detector patrol vs Model A vs Model B | `docs/experiments/level3_final.md` |
| Demos | Replay dashboard of the 56 runs; four-drone demo with the detector switched off | `docs/demo.md`, `demo_multi.py` |

**Headline results (mean of 3 seeds, mAP50):**

| train → test | mAP50 |
|---|---|
| Synthetic → Synthetic | 0.995 (saturated: the test is too easy to tell models apart) |
| Synthetic → Real (Boreal) | 0.512 |
| Real → Synthetic | 0.612 |
| Real → Real (Boreal) | 0.899 |
| External FireMan (A vs B) | 0.462 vs 0.683 |
| External FASDD pooled (A vs B) | 0.408 vs 0.224 (driven by one 720p group of unknown origin) |

Level 3 (capped at 600 s; from `docs/experiments/level3_final/per_run.csv` and `censoring.md`):

| | patrol (no detector) | Model A | Model B |
|---|---|---|---|
| first correct smoke detection | none (no detector) | 177 s | 297 s |
| first fly-over of the fire's start cell (mean, capped) | 221 s | 268 s | 488 s (at least; 14 of 24 runs never got there) |
| share of the 1-mile square flown over at 600 s | 20.9% | 18.3% | 14.8% |
| false detections per run | 0 | 0.3 | 55.7 |

**The honest conclusion of V1:** which model "wins" depends on which test set you use, and with the simple
"chase every detection" flight rule, adding a detector made the drone *slower* to reach the fire than just patrolling.

## Part 2: What V1 left weak or missing

These come from the report's own limitations section (§8) and the audit trail, ranked by how much they limit what
can be said.

1. **The planning brain was a placeholder.** The intended chain is camera → detector → *probability map* → priority →
   flight decision. The probability map (`mapping/probability_map.py`) is still an empty file. The drone instead
   chased the single most confident detection. A detection at confidence 0.01 pulled the drone exactly as hard as one at
   0.99, which is why Model B's 55.7 false alarms per run wrecked its coverage. **This is the main reason V1 Level 3
   could not show a benefit from perception.**
2. **The fire clock was tied to the computer's wall clock** (`fire_clock.md`): when the computer was busy (running a
   detector, or two simulations at once), the fire grew slightly slower. So runs did not face identical fires.
3. **One drone.** The four-drone demo exists but has no detector and no shared map; it is a demo, not an experiment.
4. **Model A's synthetic data has a known flaw:** 76% of its smoke boxes touch the image edge vs about 30% in real
   Boreal images. It was cleared as a *baseline* on the condition that any fix becomes a new, separately versioned
   dataset.
5. **Small statistics.** Only 4 distinct fire start cells in Level 3, so no difference can reach significance
   (smallest possible p = 0.125).
6. **No "mixed" model.** The most practical question in synthetic-data research, "does adding synthetic images to real
   ones help?", was never tested.

## Part 3: Version 2 plan

Guiding rule: V1 stays frozen and untouched. Everything V2 is new files, new dataset versions, new run directories.
V2 results are compared to V1 but never overwrite it.

### V2.1 Probability map planner (highest priority, $0, CPU only)

*What:* write `mapping/probability_map.py` as a log-odds grid. Each detection updates the belief that a cell is
burning, weighted by how trustworthy that model is (its measured hit rate and false-alarm rate from Level 2 and the
calibration scenarios). Low-confidence or repeatedly-unconfirmed cells fade. Swap only the body of
`PriorityPlanner.score()`, as the design always intended. Show the map as a heatmap on the dashboard.

*Why it matters:* this is the missing middle of the research chain, and it attacks V1's main failure directly. A
detector that cries wolf (Model B) should be down-weighted instead of steering the drone everywhere.

*Talking point it creates:* "With V1's naive rule, perception made the drone worse. With a probabilistic map, does it
make the drone better than patrolling?" Either answer is reportable.

### V2.2 Fair-fight fixes to the simulator ($0)

*What:* step the fire on simulation time instead of wall clock; run all arms one at a time (no parallel runs); add more
distinct fire start cells (for example 8 instead of 4) so the statistics have more independent cases.

*Why:* removes the two biggest confounds the audit found, so V2 comparisons are cleaner than V1's.

### V2.3 Level 3 v2 rerun ($0, laptop/VM time only, roughly a day of wall time)

*What:* same three arms (patrol, Model A, Model B) plus the new probability-map planner, on the fixed simulator, with the
same frozen checkpoints. Optionally a fourth arm with an "oracle" upper bound clearly labelled as not a perception
result.

*Output:* a V1-vs-V2 table: same models, different brain. This isolates the planner's effect, which V1 could not.

### V2.4 Multiple drones with perception and a shared map ($0)

*What:* turn the four-drone demo into an experiment: each drone runs the detector (or the ground station runs it per
drone, if the VM's 1.9 GB RAM cannot hold four detectors), detections feed one shared probability map, and drones split
the investigating. Compare 1 vs 2 vs 4 drones on time to reach the fire and coverage.

*Risk:* CPU and memory on the project VM. I would measure the load with 2 drones before committing to 4.

### V2.5 Better synthetic data and a mixed model (paid RunPod, about $5-10 estimated)

*What:* `synth_smoke_v2` as a **new** dataset (v1 stays frozen): smoke placement that matches Boreal's edge-touch rate,
more ground textures, and hard negatives (clouds, haze, dust) so the model learns what smoke is *not*. Train Model A-v2 (3
seeds). Also train **Model C = real + synthetic mixed** (3 seeds).

*Why:* answers "was V1's synthetic model weak because synthetic data is inherently worse, or because our generator had a
fixable flaw?" and "does synthetic data help when added to real data?"

*Budget:* the ledger shows about $12.4 spent of the $100 autonomous allowance (about $87.6 left) as of 2026-11-02, plus
storage accrual since then (about $0.12/day). I will re-read billing before any launch. Each V1 training run was about
40 minutes on an RTX 4090, so 6 runs fit well under the $20 per-experiment cap.

### V2.6 UI: a live "mission control" page ($0)

*What:* one page that shows, live: the drone(s) moving, the probability map heatmap, detections as they arrive, and a
running scoreboard (time to first detection, time to reach the fire, coverage, false alarms). This becomes the
presentation centrepiece instead of a replay of old runs.

### Suggested order (presentation-driven)

| order | item | why this order |
|---|---|---|
| 1 | V2.2 simulator fixes | small, and everything after depends on fair runs |
| 2 | V2.1 probability map | the core research upgrade |
| 3 | V2.6 live UI with the heatmap | makes 2 visible for the presentation |
| 4 | V2.3 Level 3 v2 rerun | produces the new numbers |
| 5 | V2.5 synth v2 + mixed model (GPU) | runs in parallel on RunPod while 4 runs locally |
| 6 | V2.4 multi-drone experiment | most impressive, highest risk; demo-level if time is short |

### Explicitly out of scope (unchanged from `CLAUDE.md`)

Reinforcement learning, realistic 3D smoke (Blender), fire-spread prediction beyond the existing 2D model, cloud
deployment / FastAPI / databases.

### Decisions needed from the owner

1. Presentation date (sets how far down the list we get).
2. Whether to spend on V2.5 (GPU training) or stay $0.
3. Whether V2 lives on a new branch (`v2`) merged to `main` later, or continues on `integration/yolo-perception-prep`.
