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

## Before the talk (10 minutes, on the laptop you present from)

1. Close other programs (the live demo needs most of the 2 GB RAM). Plug in the charger.
2. `python3 demo_live.py --dry-run` must print "Prerequisites look fine".
3. Browser tab 1: the slide deck (claude.ai artifact), presentation mode. It needs internet; keep a PDF export as a fallback.
4. Browser tab 2: `docs/demo/v2_replay.html` (works offline). Check the preset buttons load.
5. A terminal with `python3 demo_live.py` typed but **not yet run**. Press Enter during slide 6 (see below).
6. Projector at 1366 × 768 or larger: the replay and the live page are laid out for it.

## Run-of-show (follows the deck; about 15 minutes)

| slide | min | show | say (short) |
|---|---|---|---|
| 1 cover | 0.5 | title | Who you are, one sentence on the project. |
| 2 questions | 1 | the three V2 questions | "V1: the real-trained detector is better on real smoke, but in the simulator its false alarms made the drone *worse* than a plain patrol. V2 asks three follow-ups." |
| 3 map-how | 1.5 | how the map works | Each square keeps a chance of fire; a hit raises it, an empty look lowers it; the drone goes only above 50%. Smoke-alarm analogy (talking points §2). |
| 4 map-result | 1.5 | bar chart | Model B 435 s → 320 s to the fire's starting square; 10 → 4 of 24 flights never got there. The patrol (197 s) is still first; Model B is 123 s behind it. |
| 5 map-demo | 1.5 | **switch to tab 2**, preset **V1 rule vs V2 map · Model B**, Play | Left circles false alarms and never arrives; right ignores single faint hits, over the fire at 231 s. Back to the deck. |
| 6 data-eff | 1.5 | line chart. **Press Enter in the terminal now** | With 2 real clips, synthetic lifts accuracy 52.5% → 85.5% (read on 2 completed seed pairs); with all 18 clips it doesn't matter. |
| 7 multi-how | 1 | three ways for two drones | Patrol, private maps, shared map; "the closer drone goes". |
| 8 multi-result | 1 | two bar charts | Sharing didn't get there sooner; the second drone also headed for the fire, so less area was watched; the map got more accurate. |
| 9 multi-fire | 1 | three cards | Fix: decide per *fire*, not per square. Coverage +12 points (A), +6 (B); time to the fire barely changes; the price is a slightly less accurate map. |
| 10 live-demo | 2 | **switch to the live page** (localhost:8080/live.html) | "This is not a recording." Point at the heatmap, the flickering real fire, the green rings, and the recorded benchmark under each number. One demonstration, not evidence. Back to the deck. |
| 11 mixed-flight | 1 | two cards | Real + synthetic detectors are almost noise-free in flight. Say the home-ground caveat in the same breath. |
| 12 fireman | 0.5 | second opinion | On another team's footage the synthetic boost is smaller and inconsistent: promising, not proven. |
| 13 not-claimed | 0.5 | limits | No significance (4 fire locations); simulated frames; one 1-mile area; flight times repeat only to about ±1 minute. |
| 14 integrity | 0.5 | how V2 was run | Rules committed before runs; independent audit recomputed the tables; ≈ $37 GPU. |
| 15 close | — | questions | Use "Likely questions" below. |

Timing for the live slide: pressing Enter at slide 6 gives ~2 min boot, so by slide 10 the drones are ~2-3 min into the mission and
have found the fire (about 50 s in scenario 2001). The mission runs 10 minutes; if you are late, the page keeps the final state.
If the live page shows "Starting up" or the laptop freezes, skip to slide 11 and offer the replay afterwards. Short of time: drop slide 12
and shorten slide 5 to the preset's one-line note.

Extra replay presets (only if asked or time allows): **Patrol vs Model B map** (2006), the honest counterpoint (the patrol wins);
**Private vs shared map · 2 UAVs · Model A** (2004, 300 s), UAV 2 leaves its half with sharing; **1 UAV vs 2 UAVs · patrol** (2001), 88 s → 49 s.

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
  yet. Sharing then pulls the second drone over, because our "closer drone goes" rule is per square and a fire covers several squares. Deciding it per fire (slide 9) fixed most of that: coverage up about 12 points for Model A, 6 for Model B.
- **"Is the live demo a result?"** No. It is one flight; the results are the 104-flight experiments. The numbers under each tile are the
  recorded averages for the same setup, so the audience can see the flight is in line with them.
- **"Is the simulator fair to both models?"** The simulated camera uses the same generator as the synthetic training images, so
  synthetic-trained models are partly in-domain there. That is why the real-image tests (Boreal, FireMan, FASDD) matter.
- **"How much did it cost?"** About $37.50 of GPU time for V2 (20 trained models); all simulation ran on the laptop.
