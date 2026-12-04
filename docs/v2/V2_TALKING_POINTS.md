# Version 2 talking points (plain-language)

Companion to `V1_TALKING_POINTS.md`. Every number here comes from a committed results file, named in each section. All four
experiments are finished.

## 1. What V2 asked, in one breath

V1 found three things: the real-trained detector (Model B) beats the synthetic-trained one (Model A) on real smoke, but in the flight
simulator a noisy detector made the drone *worse* than a plain patrol, and synthetic data alone was not enough. V2 asked three follow-ups:
1. Can a smarter "brain" stop a noisy detector from dragging the drone around? (the **probability map**)
2. Is synthetic data useful as a **supplement** when real footage is scarce? (the **data-efficiency** experiment)
3. Do **two drones sharing one map** do better than two drones each keeping their own? (the **multi-UAV** experiment)

## 2. The probability map ("the drone's memory")

**V1 rule:** every detection, even one at 1% confidence, pulled the drone towards it. The detector never got to say "I looked
there and saw nothing".

**V2 map:** each of the 100 squares keeps a running probability that it is burning. A detection raises it, and a look that finds nothing
lowers it. How much each counts depends on how reliable that detector proved on **practice** scenarios, never the test scenarios. The drone
only diverts when a square passes 50%. For the clean Model A, one detection is enough. For the noisy Model B, it takes 2-3 in a row.

Analogy: V1 was a smoke alarm that sends the fire brigade on every beep. V2 waits for the second and third beep from the same room,
and remembers which rooms it already checked.

**Results** (`docs/experiments/level3_v2.md`; 104 simulated flights, 8 scenarios × 3 seeds per model):

| | patrol | Model A, V1 rule | Model A, V2 map | Model B, V1 rule | Model B, V2 map |
|---|---|---|---|---|---|
| first visit to the fire's starting square (capped at 600 s) | **197 s** | 231 s | 219 s | 435 s | 320 s |
| flights that never visited it by 600 s | 0 of 8 | 0 of 24 | 1 of 24 | 10 of 24 | 4 of 24 |
| seconds spent chasing false alarms | 0 | 0 | 0 | 53 | 17 |

How to say it: "The map fixed most of what was wrong with the noisy detector. It reached the fire about two minutes sooner, chased
false alarms about two-thirds less, and missed far fewer fires. It did not make perception beat a plain patrol in this small
1-mile area, because the patrol passes the fire early anyway. The map-mode drones first *see* real smoke at about 160-180 s; the patrol simply flies
over it at about 200 s regardless."

Be ready for: "So perception is useless?" Answer: in our 10×10 grid a lawnmower pattern is hard to beat, and we did not test larger
areas. The map cut Model B's delay by 115 s, but Model B is still 123 s behind the patrol (slower in all 8 scenarios). What the map shows
is that a better decision rule makes a noisy detector much less harmful; it does not make it beat the patrol here.

## 3. Synthetic data as a supplement (data efficiency)

V1 compared all-synthetic against all-real. V2 asked the practical question: if you only have a little real footage, does adding our
3,479 synthetic images help? We trained YOLO with 10%, 25%, 50% and 100% of the real training clips, each with and without the
synthetic images, with approximately matched training (image presentations) and 3 seeds each (one real-only 10% run did not finish, so that
cell has 2). Training ran on RunPod GPUs (`docs/experiments/v2_data_efficiency.md`).

Accuracy on real smoke (Boreal test, mAP50):

| real footage used | real only | real + synthetic |
|---|---|---|
| none | — | 51% (= Model A) |
| 10% (2 video clips) | 52.5% (2 seeds) | **85.5%** |
| 25% | 87% | **94%** |
| 50% | 90% | **95%** |
| 100% | 90% (= Model B) | 89% |

How to say it: "Synthetic data can't replace real data. But with only 2 real clips, adding synthetic images lifts accuracy from 52.5%
to 85.5%, nearly what all 18 real clips give. Once you have plenty of real footage the extra images stop helping. In the 2-clip case they
also cut the share of empty frames with a false box from 43% to 4%." (Not general: at 25% real, false boxes per frame went *up*, 0.07 → 0.20.)

Fair-play points: the rule for calling a difference was written before training (all 3 seed pairs must agree). For 10% only 2 pairs
finished, so that row was read on both completed pairs; we say so. The reference models reproduce their V1 scores exactly. Only 8 test
clips exist, so error bars are wide. The 50% models slightly beat the 100% ones; we don't read anything into that.

**Second opinion on different footage (FireMan, a 2023 burn filmed by another team; exploratory, one burn day):** the big jump
with 2 real clips does **not** reappear there (real only 70%, with synthetic 67%, and the seeds scatter from 40% to 85%). Adding synthetic
images helped on average with 25%, 50% and 100% of the real clips, clearly only at 25% (56% -> 80%), mostly by finding more smoke,
while also drawing more false boxes. How to say it: "On our main test set synthetic images are a big help when real footage is
scarce; on a second, independent set the help is smaller and less consistent. So: promising, not proven."
(`docs/experiments/v2_data_efficiency.md`, FireMan follow-up.)

## 4. Two drones, one shared map (multi-UAV)

**Design** (`docs/experiments/level3_multi.md`, written before the runs): two drones split the area into west and east halves. Each
drone's camera frames go through the same detector. Arms: two-drone patrol; two drones with **private** maps (each trusts only its own
camera); two drones with one **shared** map (every frame from either drone updates both maps). A small coordination rule stops both
drones chasing the same square: the closer one goes. 104 flights again, 21 hours of simulation, all 104 completed.

**Results** (`docs/experiments/level3_multi.md`; 8 scenarios × 3 seeds per model):

| | 2-drone patrol | Model A, private maps | Model A, shared map | Model B, private maps | Model B, shared map |
|---|---|---|---|---|---|
| first visit to the fire's starting square (capped at 600 s) | 157 s | 144 s | 149 s | 238 s | 280 s |
| flights that never visited it by 600 s | 0 of 8 | 0 of 24 | 0 of 24 | 2 of 24 | 1 of 24 |
| seconds heading for fire squares (both drones added) | 0 | 237 | 491 | 251 | 437 |
| share of the area flown over in 10 min | 47% | 41% | 31% | 36% | 30% |
| squares wrongly marked "probably burning" | – | 0.21 | 0.08 | 1.92 | 1.21 |

**In plain words:** sharing didn't get a drone to the fire sooner. It pulled the second drone onto the same fire, so less area was
watched. But it made the map more accurate: fewer squares were wrongly marked "probably burning" (Model A 0.21 → 0.08, Model B
1.92 → 1.21 per flight).

How to say it: "We expected sharing to get a drone to the fire faster, because two cameras supply the evidence twice as fast. It
didn't. The drone whose half holds the fire sees it first either way. What sharing did was bring the *second* drone over to the fire
as well. Time spent heading for fire squares roughly doubled, and the rest of the area got less attention. In exchange, the shared map was more
accurate, with fewer false 'probably burning' squares. Whether you want both drones on the fire is a mission choice: it is good for
tracking a fire, bad for finding a second one."

Why the second drone came: the "closer drone goes" rule was decided per *square*. A fire covers several squares, so when drone 1 headed
for one burning square, drone 2 took the next one.

**Follow-up: "closer drone goes" per fire** (`docs/experiments/level3_multi_fire.md`, written before the runs; 104 more flights, all
completed). Now a whole fire belongs to one drone, and the other drone is meant to keep searching its own half.

| shared map | Model A, per square | Model A, per fire | Model B, per square | Model B, per fire | 2-drone patrol |
|---|---|---|---|---|---|
| share of the area flown over in 10 min | 29% | 42% | 28% | 34% | 47% |
| seconds a drone was heading for fire squares in the *other* half | 254 | 19 | 265 | 174 | 0 |
| first visit to the fire's starting square (capped at 600 s) | 144 s | 149 s | 275 s | 276 s | 157 s |
| squares wrongly marked "probably burning" | 0.04 | 0.29 | 0.88 | 1.62 | – |

How to say it: "Once the rule was per fire, the second drone mostly stopped heading into the other half, and coverage went up: about
12 points for Model A (29% → 42%, against the patrol's 47%) and 6 points for Model B. The time to reach the fire barely changed. The price
is a slightly less accurate map; our guess is that only one drone now looks at the fire area." Same direction in all 4 fire locations for
both models; a trend, not a proven effect. With Model B the second drone still crosses over sometimes (174 s); we haven't pinned down why.
Scenario 2004 helped set one rule value in a test run before the experiment; leaving it out, every direction holds except Model B's
crossing-over, which drops in 3 of 4 fire locations instead of 4. The per-square comparison flights were re-flown in the same batch, so the
comparison is like for like; single detector flights still vary a lot between batches (Model B: median 62 s).

Honest details:
- With Model B, sharing was slower to the fire in all 4 fire locations (by 42 s on average). That is a trend, not a proven effect
  (5 of 8 scenarios agree, 3 point the other way). One plausible reason we measured: a drone now also chases the other drone's false alarms, which lie in
  the far half of the map.
- We checked that sharing really happened (a check added during the runs): with sharing, the two drones' maps differ by 0.0005-0.0007
  per square; without it, by 0.02-0.03.
- Two drones on patrol are even harder to beat than one (157 s vs 197 s). Model A matches the two-drone patrol, and Model B is behind it in
  every scenario.
- Limitation we measured afterwards: with the detector running, the simulator ran about 2% slower than the fire's clock (patrol runs:
  0.1%). That is a few seconds by the time the fire is found. It is the same for shared and private maps, so the main comparison is fair.

Engineering points worth mentioning:
- One detector process serves both drones, because two copies of the model don't fit in the laptop's 2 GB RAM. It returns
  bit-identical boxes to running the model inside each drone (checked).
- The shared map sends only what each camera frame looked at and where it saw smoke: one small radio message (under 300 bytes) per frame.

## 4b. Mixed-trained detectors in flight (Level 3 v2c)

Question: the detectors trained on real + synthetic images were much better offline when real footage was scarce. Do they fly better?
96 simulated flights (`docs/experiments/level3_v2c.md`), design and reading rule committed before any flight.

| | patrol | Model B (real only) | real + synthetic | 2 real clips | 2 real clips + synthetic |
|---|---|---|---|---|---|
| first visit to the fire's starting square (capped at 600 s) | 196 s | 252 s | **182 s** | 244 s | 212 s |
| false detection records per flight (extra measure) | 0 | 28 | **0.25** | 65 | 1 |
| fire square passes 50% on the map | - | 327 s | **165 s** | 418 s | 179 s |

How to say it: "With synthetic images in training, the detector is almost noise-free in our simulator, so the map is clean and the
drone reaches the fire's starting square about as fast as the patrol (182 vs 196 s; ahead in 2 of 4 fire locations), and its first correct
detection comes at about 145 s, which the patrol never makes. **But** the simulator's
camera draws its pictures with the same generator that made the synthetic training images, so these models are partly on home ground.
That was written down before we flew. This shows what the map does with a clean detector, not that mixed training sees real smoke better."

Second honest point (measured here, not planned): we flew Model B again with nothing changed, and its average moved from 320 s to 252 s.
The patrol repeated to within 4 s. A detector-driven drone is chaotic: one frame later, a different detection, a different path. So
gaps of about a minute between single queues are within noise. The clean-map result (28 → 0.25 false detection records, an extra
measure we added, not one of the pre-registered outcomes) is far bigger than that; the 70 s faster arrival is not. Model B was slower than the patrol in both queues, so that direction held.

## 5. The replay page (show, don't tell)

`docs/demo/v2_replay.html` opens in any browser, offline. It shows two runs side by side, with the drones' real simulated flight paths,
each drone's belief map as a heatmap, the true fire, and detections as rings (green = real smoke, red = false alarm). Use the preset
buttons:
- "V1 rule vs V2 map · Model B": the V1 drone circles false alarms while the V2 drone goes to the fire.
- "Private vs shared map · 2 UAVs": what changes when both cameras feed one map.

Note for questions: the paths come from the simulator's own logs. For two-drone runs, the drones' log clock is fitted to the
ground station's clock (the simulator ran 1-6% slow under detector load); the remaining mismatch is under 1 s typically and is shown on the page.

## 5b. Live mission control (one real flight, live)

`python3 demo_live.py` flies one two-drone flight on the laptop (ArduPilot simulator, real detector on the CPU) and shows it at
`http://localhost:8080/live.html`: drones and their paths, the drones' map as a heatmap with percentages, the real fire as a flickering
outline (hidden from the drones), each detection as a ring (green = right, red = wrong), and a scoreboard (first correct detection,
first drone over the fire's starting square, area flown over, right / wrong detections, squares wrongly marked "likely fire").

How to say it: "This is not a recording. These are two simulated drones flying now, and the detector is looking at each camera frame
as we watch. Next to it are recorded benchmarks: the average of the flights we recorded with the same setup and fire location." It is
one simulated demonstration, not evidence. Test flights: Model A (scenario 2001) first correct detection 44 s (recorded 43 s), over the
starting square 51 s (recorded 52 s); Model B 33 s (31 s) and 52 s (52 s), with 134 false detections (recorded 90). Detector flights vary
by a minute or more from run to run.

## 6. What we will not claim

- No statistical significance for flight results: 4 fire locations is too few, and we say so up front.
- Single runs on the replay page are illustrations, not results.
- Simulated camera frames, a 2D fire model, one 1-mile area; real-world performance is untested.
- The data-efficiency curve is from one set of clip choices and 8 test clips.
- Mixed-trained detectors flying well in the simulator is partly home ground (same image generator), not real-world evidence.
- Flight times of detector-driven drones repeat only to about ±1 minute between queues; we compare directions, not single numbers.

## 7. Things you can be proud of in V2

- Every experiment's design and reading rule was committed to GitHub **before** it ran; the few changes made later (one rule read on 2
  seed pairs instead of 3, one setting informed by a test run, extra measures) are written down in each experiment's file.
- An independent read-only audit (Codex) recomputed the multi-drone tables from the raw logs and they matched; its corrections are applied.
- Two V1 confounds (fire clock, parallel runs) were found and fixed, and V1's conclusions held after the fix.
- A failed GPU job was diagnosed, recovered from its stored checkpoints and re-evaluated, with nothing retrained and nothing lost.
- Total V2 GPU spend was about $37 for 20 trained models.
