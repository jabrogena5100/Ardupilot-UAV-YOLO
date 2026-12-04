# V2 presentation guide (run-of-show)

For the 2026-12-14 presentation. Plain-language wording for each point is in `V2_TALKING_POINTS.md`; this file says **what to
show, in what order, and what to click**. Every number comes from a committed results file (named in the talking points).

Materials:
- Figures (PNG, white background, slide-ready): `docs/v2/figures/` — regenerate with `python3 eval/v2_figures.py`.
- Replay page: `docs/demo/v2_replay.html` (opens offline in any browser; nothing to install). Each preset button jumps to a chosen
  scenario and moment and shows a one-line "what to look for".
- V1 replay (if asked about V1): `docs/demo/level3_final_replay.html`.
- Live mission control (optional, needs the laptop with SITL and the checkpoints): `python3 demo_live.py` then
  `http://localhost:8080/live.html`. One real two-drone flight (Model A, shared map, per-fire rule, scenario 2001 by default;
  `--model B`, `--model patrol`, `--dedup cell`, `--scenario <seed>`). Start it **~3 minutes before** you want to show it (2 min boot).
  The fire is found within about a minute in scenario 2001. It is one simulated demonstration shown alongside selected recorded
  benchmarks (same setup and scenario, same endpoints: first correct detection, first visit of the starting square capped at 10:00,
  coverage at 10:00). If the laptop struggles, fall back to the replay page.

## Suggested order (about 12 minutes)

| # | minutes | show | say (short) |
|---|---|---|---|
| 1 | 1 | title / one sentence of V1 | "V1: the real-trained detector is better on real smoke, but in the simulator a noisy detector made the drone *worse* than a plain patrol. V2 asks why, and what fixes it." |
| 2 | 2 | `figures/level3_v2_map.png` | The probability map: wait for repeated hits, remember empty looks. Model B first visit of the starting square (capped at 600 s) 435 s → 320 s; 10 → 4 of 24 flights never visited it. The patrol (197 s) is still first; Model B is 123 s behind it. |
| 3 | 2 | replay preset **V1 rule vs V2 map · Model B** (scenario 2014, 240 s), press Play | Left drone circles false alarms and never gets there; right drone ignores single faint hits and is over the fire at 231 s. |
| 4 | 1 | replay preset **Patrol vs Model B map** (2006) | Honest counterpoint: even with the map, the lawnmower wins in a 1-mile area. |
| 5 | 2 | `figures/data_efficiency.png` | With 2 real clips, adding synthetic images lifts accuracy from 52.5% to 85.5% (read on the 2 completed seed pairs); with all 18 clips it doesn't matter. |
| 6 | 2 | `figures/multi_uav.png` | Two drones, shared map: not faster to the fire, but the second drone also heads for the fire, so less area is watched. Then the follow-up (slide "per fire"): deciding per fire raises coverage about 12 points (A) and 6 (B), time to the fire barely changes. |
| 7 | 1 | replay preset **Private vs shared map · 2 UAVs · Model A** (2004, 300 s) | Both reach the fire at ~165 s; with sharing, UAV 2 (blue) leaves its half. Coverage 46% → 27% in this flight. |
| 8 | 1 | (if time) preset **1 UAV vs 2 UAVs · patrol** (2001) | A second drone halves the search: 88 s → 49 s here. |
| 9 | 1 | mixed-detector flights (talking points §4b) | Real + synthetic: almost no false alarms in flight, first visit of the starting square close to the patrol (182 vs 196 s, ahead in 2 of 4 locations) and a first correct detection at ~145 s. The 28 → 0.25 false records is an extra measure, not pre-registered. Say the home-ground caveat in the same breath. |
| 10 | 1 | FireMan (talking points §3, "Second opinion") | On another team's footage the synthetic boost is smaller and inconsistent: promising, not proven. |
| 11 | 1 | "what we will not claim" (talking points §6) | No significance claims (4 fire locations); simulated frames; one 1-mile area; flight times repeat only to about ±1 minute. |

With items 9-10 the talk runs about 14 minutes; drop item 8 to keep it at 13.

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

- **"If you re-ran it, would you get the same numbers?"** The patrol, yes (within 4 s). Detector-driven drones, only roughly: Model B
  re-flown with nothing changed moved from 320 s to 252 s on average (`level3_v2c.md`, reproducibility). Its direction (slower than the
  patrol) held; we read directions, not single numbers.

- **"So the detector is useless?"** In a 10×10 grid a lawnmower is hard to beat, and we did not test larger areas. The map makes a noisy
  detector much less harmful (Model B 115 s sooner), but Model B is still 123 s behind the patrol.
- **"Is anything significant?"** No. 4 fire locations; the smallest possible p is 0.125. We report directions, decided before running.
- **"Why did sharing not help?"** The drone whose half has the fire sees it first either way; the other drone's camera has nothing to add
  yet. Sharing then pulls the second drone over, because our "closer drone goes" rule is per square and a fire covers several squares.
- **"Is the simulator fair to both models?"** The simulated camera uses the same generator as the synthetic training images, so
  synthetic-trained models are partly in-domain there. That is why the real-image tests (Boreal, FireMan, FASDD) matter.
- **"How much did it cost?"** About $37.50 of GPU time for V2 (20 trained models); all simulation ran on the laptop.
