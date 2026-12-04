# Handoff to Codex: Version 2 results package (2026-12-04)

Read-only review request. Do not edit any file. Verify, do not trust: run `git status` and `git log --oneline -15` first.
Presentation is ~2026-12-14; the claims that will be spoken are in `docs/v2/V2_TALKING_POINTS.md`, `docs/v2/PRESENTATION_GUIDE.md`
and the slide deck (same numbers). V1 (`baseline-L1-3-v1`) is frozen and out of scope.

## What V2 did (each has a pre-registration written before its runs; check the commit order)
| item | doc (Results section) | generated tables | analyzer |
|---|---|---|---|
| Probability-map planner, Level 3 v2 (1 UAV) | `docs/experiments/level3_v2.md` | `docs/experiments/level3_v2/` | `eval/level3_v2_analyze.py` |
| Data efficiency (synthetic as supplement), Boreal + FireMan | `docs/experiments/v2_data_efficiency.md`, `docs/external_eval/v2_dataeff_fireman_primary.md` | `docs/experiments/v2_data_efficiency/` | `eval/v2_data_efficiency_analyze.py`, `eval/v2_fireman_report.py` |
| Multi-UAV, private vs shared map | `docs/experiments/level3_multi.md` | `docs/experiments/level3_multi/` | `eval/level3_multi_analyze.py` |
| Multi-UAV follow-up, "closer drone goes" per fire | `docs/experiments/level3_multi_fire.md` | `docs/experiments/level3_multi_fire/` | `eval/level3_multi_fire_analyze.py` |
| Mixed-trained detectors in flight (v2c) | `docs/experiments/level3_v2c.md` | `docs/experiments/level3_v2c/` | `eval/level3_v2c_analyze.py` |
| Live mission control (demonstration, not a result) | `demo_live.py`, `dashboard/static/live.html`, `tests/test_demo_live.py` | — | — |

Raw runs are gitignored under `local_data/` (e.g. `local_data/level3_multi_fire/final/results/`); if present you may recompute from them.

## Known limitations already stated (do not re-report unless the wording understates them)
- 8 held-out scenarios over 4 ignition cells: cells are the clusters, smallest sign-flip p = 0.125, nothing is claimed significant.
- Detector-arm flight times repeat only to about +/- 70 s between queues (v2c re-run of Model B: 320 -> 252 s); patrol repeats within 4 s.
- v2c in-domain caveat: the simulator renders frames with the same 2.5D generator that made the synthetic training images.
- FireMan is one burn day, exploratory. Flat billboard smoke, simulated frames, one 1-mile area.
- Multi-fire follow-up: one laptop crash at run 56; the partial run was moved to `.stale*` and re-flown (not analysed).

## Questions for the reviewer
1. Does any number in `docs/v2/V2_TALKING_POINTS.md` (sections 2-5b) differ from its source table, or say more than the source supports
   (direction counts, censoring, "same direction in 4/4 cells", "no cost")? List each with file:line and the source value.
2. Pre-registration discipline: for each item above, were the reading rules and arms fixed before the runs (git order), and does any
   Results section use a rule or metric that was not pre-registered without saying so?
3. Multi-UAV follow-up: is the claim "per-fire de-duplication keeps the second UAV on its own half at no cost in time to the fire" supported
   by `docs/experiments/level3_multi_fire/` (contrasts.json, per_run.csv)? Is the reproducibility claim (per-cell arms within ~5 s of the
   earlier queue) correctly computed?
4. Live demo: does `demo_live.py` build exactly the experiment config (see `tests/test_demo_live.py`), and does `live.html` present anything
   that could be mistaken for a result? Note `dashboard/server.py` "first drone over fire" is any burning cell, while the recorded
   comparison under it is the ignition-cell first visit.
5. Anything a careful examiner would challenge first.

## Output requested
A verdict (ACCEPT / ACCEPT WITH CORRECTIONS / REVISE), then numbered findings, each with severity (blocking / should-fix / minor),
file:line, the evidence you checked, and the correction you propose. Separate "verified" from "not checked".
