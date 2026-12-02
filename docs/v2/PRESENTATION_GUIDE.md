# V2 presentation guide (run-of-show)

For the 2026-12-14 presentation. Plain-language wording for each point is in `V2_TALKING_POINTS.md`; this file says **what to
show, in what order, and what to click**. Every number comes from a committed results file (named in the talking points).

Materials:
- Figures (PNG, white background, slide-ready): `docs/v2/figures/` — regenerate with `python3 eval/v2_figures.py`.
- Replay page: `docs/demo/v2_replay.html` (opens offline in any browser; nothing to install). Each preset button jumps to a chosen
  scenario and moment and shows a one-line "what to look for".
- V1 replay (if asked about V1): `docs/demo/level3_final_replay.html`.

## Suggested order (about 12 minutes)

| # | minutes | show | say (short) |
|---|---|---|---|
| 1 | 1 | title / one sentence of V1 | "V1: the real-trained detector is better on real smoke, but in the simulator a noisy detector made the drone *worse* than a plain patrol. V2 asks why, and what fixes it." |
| 2 | 2 | `figures/level3_v2_map.png` | The probability map: wait for repeated hits, remember empty looks. Model B 435 s → 320 s; 10 → 4 of 24 flights never reached the fire. The patrol (197 s) is still first. |
| 3 | 2 | replay preset **V1 rule vs V2 map · Model B** (scenario 2014, 240 s), press Play | Left drone circles false alarms and never gets there; right drone ignores single faint hits and is over the fire at 231 s. |
| 4 | 1 | replay preset **Patrol vs Model B map** (2006) | Honest counterpoint: even with the map, the lawnmower wins in a 1-mile area. |
| 5 | 2 | `figures/data_efficiency.png` | With 2 real clips, adding synthetic images lifts accuracy from 52% to 86%; with all 18 clips it doesn't matter. |
| 6 | 2 | `figures/multi_uav.png` | Two drones, shared map: not faster to the fire, but the second drone joins the first, so less area is watched. |
| 7 | 1 | replay preset **Private vs shared map · 2 UAVs · Model A** (2004, 300 s) | Both reach the fire at ~165 s; with sharing, UAV 2 (blue) leaves its half. Coverage 46% → 27% in this flight. |
| 8 | 1 | (if time) preset **1 UAV vs 2 UAVs · patrol** (2001) | A second drone halves the search: 88 s → 49 s here. |
| 9 | 1 | "what we will not claim" (talking points §6) + Model C/FireMan if finished | No significance claims (4 fire locations); simulated frames; one 1-mile area. |

Sections for the mixed-detector flights (Level 3 v2c) and the FireMan re-test are added to `V2_TALKING_POINTS.md` when those runs finish.

## Why these flights (picked from the per-run tables, not by eye)

Single flights are illustrations, not results; each was chosen because it shows the **average** effect cleanly, not the most extreme one.
- 2014, Model B seed 0: V1 rule never reaches the fire (56 s chasing false targets); map 231 s with 0 s on false targets
  (`docs/experiments/level3_v2/per_run.csv`). The family averages point the same way (435 → 320 s).
- 2006, baseline 324 s vs Model B map 471 s: matches the average direction (patrol first).
- 2004, Model A seed 0, two UAVs: same arrival (163 vs 168 s), true-diversion 66 → 495 s, coverage 0.46 → 0.27
  (`docs/experiments/level3_multi/per_run.csv`); the averages: arrival 144 vs 149 s, coverage 41% → 31%.
- 2001, Model B seed 0, two UAVs: 51 vs 83 s arrival, 91 → 387 s over burning cells. Model B's average also trends later with sharing.
- 2001 patrol: 1 UAV 88 s, 2 UAVs 49 s (average 197 → 157 s).

## Likely questions (short answers)

- **"So the detector is useless?"** Not in a bigger area or when the patrol reaches the fire late. In a 10×10 grid a lawnmower is hard
  to beat; the map shows a good decision rule turns a liability (V1 Model B) into something close to harmless.
- **"Is anything significant?"** No. 4 fire locations; the smallest possible p is 0.125. We report directions, decided before running.
- **"Why did sharing not help?"** The drone whose half has the fire sees it first either way; the other drone's camera has nothing to add
  yet. Sharing then pulls the second drone over, because our "closer drone goes" rule is per square and a fire covers several squares.
- **"Is the simulator fair to both models?"** The simulated camera uses the same generator as the synthetic training images, so
  synthetic-trained models are partly in-domain there. That is why the real-image tests (Boreal, FireMan, FASDD) matter.
- **"How much did it cost?"** About $37.50 of GPU time for V2 (20 trained models); all simulation ran on the laptop.
