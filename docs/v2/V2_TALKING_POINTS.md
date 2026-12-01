# Version 2 talking points (plain-language)

Companion to `V1_TALKING_POINTS.md`. Every number here comes from a committed results file, named in each section. Section 4
(two drones) is filled in when that experiment finishes; until then it describes only the design.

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
| time until the drone is over the fire | **197 s** | 231 s | 219 s | 435 s | 320 s |
| flights that never reached the fire (10 min) | 0 of 8 | 0 of 24 | 1 of 24 | 10 of 24 | 4 of 24 |
| seconds spent chasing false alarms | 0 | 0 | 0 | 53 | 17 |

How to say it: "The map fixed most of what was wrong with the noisy detector. It reached the fire about two minutes sooner, chased
false alarms about two-thirds less, and missed far fewer fires. It did not make perception beat a plain patrol in this small
1-mile area, because the patrol passes the fire early anyway. The map-mode drones first *see* real smoke at about 160-180 s; the patrol simply flies
over it at about 200 s regardless."

Be ready for: "So perception is useless?" Answer: not in a bigger area, or with a fire the patrol reaches late. In our 10×10 grid a
lawnmower pattern is hard to beat. What the map shows is that a good decision rule turns a liability (V1's Model B) into
something close to harmless.

## 3. Synthetic data as a supplement (data efficiency)

V1 compared all-synthetic against all-real. V2 asked the practical question: if you only have a little real footage, does adding our
3,479 synthetic images help? We trained YOLO with 10%, 25%, 50% and 100% of the real training clips, each with and without the
synthetic images. Every run got the same amount of compute, with 3 seeds each. Training ran on RunPod GPUs (`docs/experiments/v2_data_efficiency.md`).

Accuracy on real smoke (Boreal test, mAP50):

| real footage used | real only | real + synthetic |
|---|---|---|
| none | — | 51% (= Model A) |
| 10% (2 video clips) | 53% | **86%** |
| 25% | 87% | **94%** |
| 50% | 90% | **95%** |
| 100% | 90% (= Model B) | 89% |

How to say it: "Synthetic data can't replace real data. But with only 2 real clips, adding synthetic images lifts accuracy from 53%
to 86%, nearly what all 18 real clips give. Once you have plenty of real footage the extra images stop helping. They also cut false
alarms on empty frames from 43% to 4% in the 10% case."

Fair-play points: the rule for calling a difference was written before training. The reference models reproduce their V1 scores
exactly. Only 8 test clips exist, so error bars are wide. The 50% models slightly beating the 100% ones shows that which clips you
have matters as much as how many.

## 4. Two drones, one shared map (multi-UAV)

**Design** (`docs/experiments/level3_multi.md`, written before the runs): two drones split the area into west and east halves. Each
drone's camera frames go through the same detector. Arms: two-drone patrol; two drones with **private** maps (each trusts only its own
camera); two drones with one **shared** map (every frame from either drone updates both maps). A small coordination rule stops both
drones chasing the same square: the closer one goes. 104 flights again, about 21 hours of simulation.

**Results:** to be filled in from `docs/experiments/level3_multi.md` when the runs finish.

Engineering points worth mentioning:
- One detector process serves both drones, because two copies of the model don't fit in the laptop's 2 GB RAM. It returns
  bit-identical boxes to running the model inside each drone (checked).
- The shared map sends only what each camera frame looked at and where it saw smoke: one small radio message (under 300 bytes) per frame.

## 5. The replay page (show, don't tell)

`docs/demo/v2_replay.html` opens in any browser, offline. It shows two runs side by side, with the drones' real simulated flight paths,
each drone's belief map as a heatmap, the true fire, and detections as rings (green = real smoke, red = false alarm). Use the preset
buttons:
- "V1 rule vs V2 map · Model B": the V1 drone circles false alarms while the V2 drone goes to the fire.
- "Private vs shared map · 2 UAVs": what changes when both cameras feed one map.

Note for questions: the paths come from the simulator's own logs. For two-drone runs, the drones' log clock is fitted to the
ground station's clock (a measured 5% slip under load); the remaining mismatch is under 1 s typically and is shown on the page.

## 6. What we will not claim

- No statistical significance for flight results: 4 fire locations is too few, and we say so up front.
- Single runs on the replay page are illustrations, not results.
- Simulated camera frames, a 2D fire model, one 1-mile area; real-world performance is untested.
- The data-efficiency curve is from one set of clip choices and 8 test clips.

## 7. Things you can be proud of in V2

- Every experiment's design and reading rule was committed to GitHub **before** it ran.
- Two V1 confounds (fire clock, parallel runs) were found and fixed, and V1's conclusions held after the fix.
- A failed GPU job was diagnosed, recovered from its stored checkpoints and re-evaluated, with nothing retrained and nothing lost.
- Total V2 GPU spend was about $37 for 20 trained models.
