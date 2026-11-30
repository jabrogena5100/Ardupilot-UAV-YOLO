# Version 1 talking points (plain-language)

Written 2026-11-30 for the presentation. Each answer is short enough to say out loud. Numbers come from
`docs/report/final_report.md` and `docs/experiments/level3_final/`; nothing here is new measurement.

---

## 1. What is the project, in one sentence?

We taught a computer to spot wildfire smoke in drone camera images, trained one version on fake (computer-generated)
pictures and one on real drone footage, and checked whether that choice changes how well a simulated drone finds a fire.

**Why it matters:** real wildfire footage is rare, expensive and dangerous to collect. If fake images worked just as
well, anyone could make unlimited training data. Our results say: not yet, and it depends on what you test on.

## 2. Why ArduPilot?

- **It is real drone software.** ArduPilot is the open-source autopilot that flies many real hobby, research and
  commercial drones. It is not a toy simulator.
- **SITL ("software in the loop")** runs that same flight code on a laptop with a simulated aircraft. Our drone takes
  off, flies waypoints and reacts the way the real autopilot would, so the code we wrote (the mission and the
  "go investigate that smoke" logic) talks to the same interface a real drone uses.
- **It speaks MAVLink**, the standard drone communication protocol, so the step to real hardware is a configuration
  change rather than a rewrite.
- **Safe and free.** We could fly 56 ten-minute missions around a simulated fire with no aircraft, no permits and no
  risk.

## 3. What dataset did we train on, and why does it matter?

**The real dataset is the Boreal Forest Fire dataset** (Pesonen et al., *Scientific Data*, 2025; CC BY 4.0 licence).

- **Where it came from:** drone (DJI) video of smoke from fires in Finnish boreal forest, recorded at several sites
  (Evo, Heinola, Karkkila, Ruokolahti). 4,954 frames from 31 video clips, with boxes drawn around the smoke.
- **Why it was a good pick, even if picked quickly:** (a) it is shot *from a drone*, which is exactly our camera's
  point of view; most fire datasets are ground or tower cameras; (b) it is peer-reviewed and published, so the labels
  are citable; (c) it is open licence, so we can use and share results.
- **Its weakness, which we found ourselves:** only 31 clips. Frames from the same clip are nearly identical, so the
  first train/test split we used accidentally put pieces of the same 3 clips in both training and test. We caught it,
  built a new split where no clip appears in two places ("clip-disjoint", Boreal v2), and retrained. **Talking point:
  we found and fixed a data leak in the dataset's own standard split**, a common and easy-to-miss mistake with video data.

**The synthetic dataset** is ours: 5,304 images from our own generator. A forest texture is laid on a flat ground, a
virtual camera looks at it from a chosen height and angle, and smoke images are placed on the ground. Because the
computer placed the smoke, it knows exactly where it is, so labels are free and perfect. It is "2.5D": the camera
geometry is real 3D, but the smoke is a flat cut-out, not a 3D cloud.

## 4. What is "mAP50" and how do I read the percentages?

- The detector draws a box where it thinks smoke is and gives a confidence score.
- A box counts as **correct** if it overlaps the true smoke box by at least 50% (that is the "50").
- **mAP50** sums up, over all confidence levels, how well the model balances *finding all the smoke* against
  *not drawing boxes on things that are not smoke*. 1.0 (100%) is perfect, 0 is useless.
- Rough way to say it: "0.90 means the model is about 90% of the way to perfect on that test."

## 5. The four-way comparison (the "2x2 matrix")

Each model was tested on its own kind of images and on the other kind (mean of 3 training runs):

| trained on → tested on | score (mAP50) | plain reading |
|---|---|---|
| Fake → Fake | 99.5% | Too easy; the test cannot tell models apart. |
| Fake → Real | 51.2% | The fake-trained model is roughly half-way to perfect on real smoke. |
| Real → Fake | 61.2% | The real-trained model does somewhat better on fake images than the reverse. |
| Real → Real | 89.9% | The best realistic number: real-trained, real-tested. |

**Point to make:** every model is best on its own kind of data. The gap from 89.9% to 51.2% is the "reality gap"
between our synthetic images and real footage.

**Why three training runs ("seeds")?** Training has randomness. Running it three times and reporting the average
and spread shows the result is not a lucky run. Fake → Real varied a lot between runs (±9.5 points); Real → Real
barely varied (±2.7).

## 6. Why external validation?

Testing Model B on Boreal is a "home game": the test images come from the same forests, same drones, same people
drawing boxes as its training images. That flatters it.

**External validation = testing both models on datasets neither ever saw**, from other teams:

| external test | fake-trained (A) | real-trained (B) |
|---|---|---|
| FireMan (one controlled burn in Finland, 2023) | 46.2% | 68.3% |
| FASDD, all smoke images (mixed cameras) | 40.8% | 22.4% |
| FASDD, drone top-down shots only | 43.7% | 42.3% (about equal) |

**The punchline:** on its home turf the real-trained model wins big; on a stranger's data the ranking can flip or
tie. So "real data is better" is not a universal rule, and we only know that *because* we tested externally.
Caveat to say honestly: the FASDD result is driven by one group of 720p images whose camera type is unknown, so it is
reported as descriptive, not proof.

## 7. What is the "baseline"? Is it a model without smoke?

No. The word is used in two ways in this project:

1. **In the drone experiment, "baseline" = the same drone with no detector at all.** It flies a fixed patrol
   ("lawnmower" style sweep, nearest unvisited square next) and never reacts to smoke. It is the **control group**,
   like a placebo in a drug trial: it tells you what you get for free just by flying around. If a smart detector cannot
   beat "just fly the pattern", the detector is not helping.
2. **"Model A is a baseline"** means it is the first, unoptimised version of the synthetic approach, the reference
   point future improved versions must beat. It is not a claim that synthetic data is as good as it can get.

(There is also a frozen "baseline-L1-3-v1" snapshot of all V1 code and results, which just means "the version we
froze and reported.")

## 8. What does "coverage" mean? Are we just covering the geofence?

- The search area is a **1 mile × 1 mile square** split into a **10 × 10 grid** (100 squares, each about 160 m
  across). The drone flies at 120 m with an angled camera.
- **Coverage = the share of those 100 squares the drone has flown over by the end of the 10-minute (600 s) mission.**
  It is about the *area*, not the fire.
- **Time-to-fire is measured separately**, by two other numbers: *when the drone first correctly detected smoke*, and
  *when it first flew over the square where the fire started*.

| (10-minute mission) | patrol, no detector | fake-trained A | real-trained B |
|---|---|---|---|
| area covered | 20.9% | 18.3% | 14.8% |
| first correct smoke detection | none (no detector) | 177 s | 297 s |
| first fly-over of the fire's start square | 221 s | 268 s | 488 s or later (14 of 24 runs never got there) |
| false alarms per mission | 0 | 0.3 | 55.7 |

**So is more coverage better?** Not by itself. Coverage measures how much ground you looked at; the goal is finding
the fire fast. In our runs the patrol covered the most *because it ignores everything*. The detector drones break off
the patrol to go look at anything they detect, which costs coverage. That trade is only worth it if the detections
are trustworthy:

- Model A rarely raised false alarms, so its detours were mostly toward real smoke.
- Model B raised about 56 false alarms per mission (it was tested on fake images it never trained on), so it kept
  chasing nothing and fell behind.

**The honest headline:** with our simple "chase the most confident detection" rule, neither detector beat plain
patrolling at reaching the fire. That is the main thing version 2 fixes, with a probability map that weighs how
trustworthy each detection is.

## 9. What we will not claim (say this before someone asks)

- Not "synthetic data is better" or "real data is better": the ranking depends on the test set.
- Not statistically significant drone results: only 4 different fire start locations, so the smallest possible
  p-value is 0.125.
- Not a real flight: simulated drone, simulated smoke images.
- The smoke in our fake images is a flat cut-out, not a 3D cloud.

## 10. Things you can be proud of

- One evaluation script for every comparison, so no comparison is apples-to-oranges.
- Found and fixed a data leak in a published dataset's standard split.
- Every number is tied to a file and a checkpoint hash; anyone can re-check it.
- Independent review (a second AI acting as auditor) twice sent the work back, and the claims were narrowed rather
  than inflated.
- A working pipeline end to end: image generator → training → evaluation → autonomous drone in ArduPilot → dashboard.
