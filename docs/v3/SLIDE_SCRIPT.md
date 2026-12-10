# Speaker script, deck "Wildfire UAV monitoring — Version 2" (V2, V3, V3.1), 22 slides

Each section's text is also the slide's speaker notes in the deck. About 18-22 minutes at a calm pace; the times are rough
guides. Lines in [brackets] are stage directions, not spoken. "If asked" lines are for questions, not the talk.
Numbers come from `docs/experiments/` (V2: `level3_v2.md`, `v2_data_efficiency.md`, `level3_multi.md`, `level3_multi_fire.md`,
`level3_v2c.md`; V3: `level3_v3.md`; V3.1: `level3_v31.md`).

## 1 · `cover` · Title (30 s)

Hello, I'm Joshua. This project asks one question: does it matter whether a smoke detector is trained on synthetic images or on real footage, and does that difference carry through to a drone flying on its own? Version 1 answered the first half. Today is Versions 2 and 3: what the drone should believe, and, since our last review, what it should do once it has found a fire. Everything runs in ArduPilot's flight simulator on a laptop.

## 2 · `questions` · From V1 to V2 (45 s)

Quick recap of V1. Model A is trained on our synthetic smoke images, Model B on real Boreal Forest footage. On real smoke, B is clearly better. But in the simulator B made the drone worse than a plain lawnmower patrol, because every faint detection pulled it off course. So V2 asked three questions: can a better decision rule tame a noisy detector; do synthetic images help when real footage is scarce; and do two drones do better sharing one map. For every experiment the design and the rule for reading the result were committed before it ran.

## 3 · `map-how` · The probability map (60 s)

The first answer is a probability map. The area is a 10 by 10 grid, and every square holds a belief: how likely is it that this square is burning. It starts at 1 percent. Each camera frame updates the squares in view: a detection pushes them up, an empty look pushes them down, weighted by how reliable that detector was on practice scenarios, never on the test scenarios. The drone only diverts once a square passes 50 percent. For Model A that takes one detection; for the noisy Model B, two or three in a row. Think of a smoke alarm: V1 called the fire brigade on every beep; V2 waits for the second and third beep from the same room, and remembers which rooms it already checked. In V2 a belief also faded back with a two-minute half-life when nobody looked; V3 removes that, and I'll come back to it.

## 4 · `map-result` · Map result (60 s)

Results over 104 flights. Each bar is the time until a drone first flies over the fire's starting square, capped at 10 minutes. The map rescued Model B: about two minutes sooner, about two-thirds less time chasing false alarms, and far fewer misses, 10 of 24 flights down to 4. But the plain patrol is still first: in a one-mile area a lawnmower passes the fire early anyway. Model B with the map is still 123 seconds behind the patrol, in all 8 scenarios.
If asked "so perception is useless?": not for finding the fire in an area this small; we did not test larger areas. V3 asks what perception is good for once the fire is found.

## 5 · `map-demo` · Replay (60-90 s)

[Switch to the browser: docs/demo/v2_replay.html, press "V1 rule vs V2 map · Model B", then Play.] One flight to make it concrete. Same scenario, same Model B. On the left, the V1 rule: the red rings are false detections, and each one pulls the drone; it never reaches the fire in 10 minutes. On the right, the map: single faint hits don't push a belief past 50 percent, the heatmap stays dark except at the fire, and the drone is over the fire at 231 seconds. This is one flight chosen to illustrate; the averages were on the last slide.
[If time: "Patrol vs Model B map", scenario 2006, as the honest counterpoint: the patrol passes the fire at 324 s, the map drone at 471 s.]

## 6 · `data-eff` · Synthetic data as a supplement (60 s)

Second question: synthetic data as a supplement. We trained 20 detectors on RunPod using 10, 25, 50 and 100 percent of the real clips, each with and without our 3,479 synthetic images. With only 2 real clips, adding synthetic images lifts accuracy from 52.5 to 85.5 percent, nearly what all 18 clips give. Once there is plenty of real footage, the extra images stop helping. In the 2-clip case they also cut empty frames with a false box from 43 to 4 percent. Fair-play notes: the rule was written before training; one real-only 10 percent run failed, so that row uses 2 seed pairs and we say so; there are only 8 test clips, so the error bars are wide.

## 7 · `multi-how` · Two drones, one map (45 s)

Third question: two drones. Three setups. A patrol, where each drone sweeps its own half with no detector. Private maps, where each drone trusts only its own camera. And a shared map, where every frame from either drone updates both maps, through one small radio message under 300 bytes. A rule stops both drones chasing the same square: the closer one goes. One detector process serves both drones because the laptop has 2 GB of RAM, and we checked that its boxes are bit-identical. Our expectation, written beforehand: sharing should help Model B most, since it needs two or three hits.

## 8 · `multi-result` · Sharing result (60 s)

Sharing did not make any drone faster: the drone whose half holds the fire sees it first either way. What sharing did was pull the second drone onto the same fire, so less area was watched; time heading for fire squares roughly doubled. On the plus side, the map became more accurate: fewer squares wrongly marked "probably burning", Model A 0.21 to 0.08 per flight, Model B 1.92 to 1.21. Whether you want both drones on one fire is a mission choice: good for tracking it, bad for finding a second one.
If asked: Model B with sharing was 42 s later, but only 5 of 8 scenarios agree, so that is a trend, not a finding. The simulator ran about 2 percent slow with the detector on, the same for both setups.

## 9 · `multi-fire` · Deciding per fire (60 s)

So we changed the coordination rule. Before, "the closer drone goes" was decided per square, and a fire covers several squares, so drone 2 simply took the next one. Now a whole fire belongs to one drone. Area watched went up, 29 to 42 percent for Model A, and time heading into the other drone's half dropped from 254 to 19 seconds. Time to the starting square barely changed. The price is a slightly less accurate map, because one drone instead of two looks at the fire. Model B's second drone still crosses over sometimes, and we haven't pinned down why. This per-fire rule is what V3 builds on.

## 10 · `live-demo` · Live flight (90 s)

[Start `python3 demo_live.py --v31 --scenario 4018` about 3 minutes before this slide; it needs 2 minutes to boot. Open localhost:8080/live.html. Never while an experiment queue is running. Fallback: the replay files.] This is not a recording. Two simulated drones are flying now, and the detector reads every camera frame on this laptop. The coloured squares are the drones' map; the orange outline is the real fire, which the drones cannot see. Watch both drones turn to face the centre, find the fire within seconds, and then each work its own half of it, stepping to new squares as it spreads. The Fire covered tile counts the squares that caught fire that a camera has seen while burning, next to the recorded average for this map. In the approval flight on 8 December: first detection 7 seconds, balance 0.90 between the drones, fire covered 53 percent. One flight varies; read nothing into it.

## 11 · `mixed-flight` · Mixed-trained detectors in flight (60 s)

Back to synthetic data, now in flight. We flew detectors trained on real plus synthetic images. With all real clips, the mixed model reached the starting square at 182 seconds against Model B's 252, and made almost no false detections: 0.25 records per flight against 28. With only 2 real clips, adding synthetic images: 212 against 244 seconds, false records 1 against 65. The robust result is the clean map; the time gaps are about the size of Model B's own run-to-run change, so they are directions only. A big caveat, written before the runs: the simulator draws its camera frames with the same generator as our synthetic training images, so this is home ground for synthetic training.

## 12 · `fireman` · FireMan second opinion (45 s)

For a second opinion away from home ground we tested on FireMan-UAV: 750 drone frames of a 2023 burn, from another team, never used in training. Here the help is smaller. With 2 real clips the Boreal jump does not reappear: 70 to 67 percent, with seeds scattered from 40 to 85. At 25 percent of the real clips all seeds agree: 56 to 80 percent, mostly by finding more smoke. With all clips, higher for every seed but within the spread. So: promising, not proven. FireMan is one burn day, so it is descriptive only.

## 13 · `v3-why` · Version 3 (45 s)

That was V2. Our last review raised four points, and they became Version 3. One: once the drone finds a fire it should stay with it, instead of marking the square checked and flying off. Two: the map should not forget a fire just because nobody is looking; belief should change only when a camera looks. Three: the fire should behave like a fire: wind, fuel, roads it cannot cross, embers. Four: the fire should be able to start anywhere, not only where the patrol happens to fly. As before, the design, the metrics and the reading rule were committed on 5 December, before any test flight.

## 14 · `v3-fire` · The test fire (60 s)

Here is the new fire, test scenario 4001. Each square is forest, grass, or road, water or rock. Grass catches twice as easily as forest; the road never burns, and you can see it holding the fire on the west side. Spreading with the wind, the arrow at the top right, is 1.6 times as likely, against it 0.4 times. Forest burns 4 to 12 minutes, grass 2 to 6, then it is a burnt scar. Rarely an ember jumps 2 or 3 squares downwind: the orange arrows. The number in each square is the minute it caught fire. We set the spread speed on 12 practice maps so that about a fifth of the map burns in 15 minutes. Our first two versions of that rule found no setting that passed; we changed the rule twice and wrote down why, before looking at any test map.
If asked: one test fire, 4020, never spreads. We kept it: swapping test maps after looking would be cherry-picking. It is a simple grid model, not a real fire-behaviour model like FARSITE.

## 15 · `v3-track` · Staying on the fire (60 s)

Staying on the fire needed one design trick. The camera looks forward and down, so directly overhead it sees nothing; the drone holds back 70 metres and faces the square. It leaves only when its looks lower the belief. With two drones, the fire belongs to one; the other keeps searching. But watching the flights showed a flaw I have to be upfront about: the drone only moved between squares the map already believed were burning. From 70 metres the camera holds about one square, so the neighbours catching fire never reached the map, and the drone stayed put. In 38 of 103 tracking flights a drone stayed on one square for five minutes or more. The V3 results that follow are as recorded, with this limitation; the fix is Version 3.1, two slides on. Also from the practice flight: Model B kept seeing smoke on empty squares, so the pre-written back-up map rule was switched on for every model.

## 16 · `v3-result` · V3 result (75 s)

These are the V3 results as recorded, with the TRACK limitation from the last slide. Results: 120 flights, 8 test maps with random start squares, 15 minutes each. First row: once A or C100 detects the fire, the fire is in camera view about 90 percent of the time; for B, 43 percent. Second row: B spends almost 600 drone-seconds, a third of the flight, sitting on false alarms; A and C100 about 10. Both hold in every test map. Detection time is the same for all three, about 7 minutes. And the patrol still covers the most ground: a drone watching a fire has stopped searching. So the answer to "does the training domain carry into flight" is now sharper: it is not about who finds the fire first, it is about whether the detector is clean enough for the drone to stay on the right fire.
If asked: A and C100 do not differ on any measure. No model beats the patrol at seeing newly burning squares within 2 minutes. Each model misses the fire in 3-4 of 24 flights.

## 17 · `v3-c10` · Synthetic data in flight, V3 (45 s)

And the scarce-data question in flight. Both detectors saw only 2 real clips; C10 also saw our synthetic images. Without them, R10 behaves like Model B: 636 drone-seconds on false alarms, and the fire in view only 31 percent of the time after detection. With synthetic images: 114 seconds, and 84 percent. False alarms are lower in all 8 test maps, fire in view higher in 6 of 7. First detection is about the same; the 69-second gap is under our noise line. Same caveat as before: the simulator draws frames with the synthetic generator, so this is home ground, and FireMan showed a smaller benefit on independent footage.

## 18 · `v31-fix` · Version 3.1: the fix (60 s)

So we fixed it, and called it Version 3.1. Three changes. One: TRACK now also visits the squares around the fire; when one shows smoke it joins the fire on the map and the drone moves on, so it follows the spread. Two: both drones go to the fire and split its squares equally along its longer side, because in V3 one drone often had nothing to do. Three: we changed what we measure to what matters for monitoring: how much of the fire the drones actually saw. "Fire covered" is the share of the squares that caught fire that a camera saw while they burned. The fire starts in the centre so both drones can reach it, and flights are 10 minutes. Everything was written down before the 120 test flights, and every adjustment was made on separate practice maps.

## 19 · `v31-result` · V3.1 result (75 s)

The 120 flights. First row, fire covered: the patrol sees about a third of the squares that burn; the detector-guided drones see 55 to 63 percent. That holds on 8 of 8 maps for Model A, 7 for C100 and 6 for B. In V3 the patrol actually covered more of the fire than Model A; fixing TRACK turned that around. The false-alarm row is the V3 finding again: Model B spends a quarter of its drone time on false alarms, on every map; A and C100 almost none. And the scarce-data result holds too: with only 2 real clips, adding synthetic images, C10, puts almost twice as much of the fire on the map as real-only R10, on all 8 maps.
If asked / honest limits: A versus B on fire covered agrees on only 5 of 8 maps, so no ranking; both drones tracked in about 70 percent of flights; and two drones still see only about 60 percent of a fire that embers spread.

## 20 · `not-claimed` · Limits (45 s)

What we will not claim. V3.1 was designed after watching V3 fly; it was adjusted only on practice maps, its rules were fixed before its test flights, and V3 stays reported as recorded, including the flights where a drone got stuck. No statistical significance for flight results: V2 had 4 fire locations and V3 has 8 test maps, so we report directions and how consistent they are, and we decided that before running. Single flights in the replay or the live demo are illustrations. Everything is simulated: camera frames, a grid fire model, a one-mile area, and in V3 the smoke in the images does not follow the wind. The data-efficiency curve is one choice of clips and 8 test clips. Detector flights repeat only to about a minute. And the simulator ran about 2 percent slow under detector load.

## 21 · `integrity` · How it was run (45 s)

How it was run. All six experiments, four in V2 plus V3 and V3.1, had their design and reading rule committed before they ran, and every later change is written down; in V3 that is two amendments to the fire-tuning rule and the back-up map rule the practice flight triggered. Two V1 harness problems were found and fixed, and V1's conclusions held. GPU spend was about 37 dollars for 20 trained models; all simulation ran on a laptop virtual machine, and V3 alone was 120 flights over about a day and a half. An independent read-only audit recomputed the V2 two-drone tables from the raw logs and they matched. Flights lost to machine restarts in V3 and V3.1 were flown again unchanged, and every one is recorded.

## 22 · `close` · In one breath (20 s)

In one breath: a noisy detector needs a memory; scarce real footage needs synthetic help; two drones need a better reason to share; and a drone that stays on a fire needs a detector that doesn't cry wolf, and that looks around it. Thank you. I'm happy to take questions, and I can open any flight in the replay.
