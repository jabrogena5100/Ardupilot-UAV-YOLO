# Level 3 v3 in plain words (for the professor)

Details and rules: `docs/experiments/level3_v3.md`. Figures: `docs/experiments/level3_v3/figures/arrival_*.png`.

## How the test fire works now (about one minute to say)

- **The map.** The area is one mile square, cut into a 10 x 10 grid of squares about 160 m wide. Each square is grass, forest,
  or ground that cannot burn (a road, a patch of water or rock). Every test map has one straight road across it, one small
  water or rock patch and two grass patches; the rest is forest.
- **Where it starts.** A computer draws one start square at random from anywhere on the map that can burn, except right next
  to where the drones take off. The draw is fixed by a seed number, so every drone setup we compare faces exactly the same
  fire in the same place. We did not pick the squares, and they are not chosen from where the drones happen to fly.
- **How it spreads.** Every second, each burning square has a small chance to light each of its 8 neighbours (the diagonal
  ones a bit less, because they are farther away). Grass catches twice as easily as forest; roads, water and rock never catch.
- **Wind.** Each test has a wind direction. Spreading with the wind is 1.6 times as likely, sideways is normal, against the
  wind only 0.4 times. So the fire runs mostly one way, like a real fire front.
- **How long a square burns.** Not a fixed time any more: forest burns 4 to 12 minutes, grass 2 to 6 minutes, picked at
  random for each square. Then the square is burnt out (black scar on the map) and no longer smokes.
- **Embers.** Rarely (about one forest square in 7 over its whole burn, one grass square in 14), a burning square throws an ember 2-3 squares downwind and starts a
  new spot fire there. That is how a fire can jump a road.
- **How we set the numbers.** Before running anything, we wrote down a rule: pick the spread speed so that on average about
  a fifth of the map has burned after 15 minutes, and a fire is still burning at the end. We tested candidates on 12 practice
  maps only, never on the test maps. (The first two versions of the rule found no setting that passed; we changed the rule
  twice and wrote down why each time, before looking again.)
- **What it is not.** It is a simple grid model with made-up but fixed rates, not a real fire-behaviour model like FARSITE.
  It is there to give the drones a moving, spreading target that is the same for every drone setup.

## The map change: no more "forgetting with time" (about 30 seconds)

- Before, the drone's map of "how likely is fire here" slowly faded back to "probably nothing" whenever no drone was looking,
  with a 2-minute half-life. You were right that this makes little sense: a fire does not go out because the drone left.
- Now the map only changes when a camera actually looks at a square. Smoke seen: the chance goes up. Looked and saw no smoke:
  the chance goes down. Nobody looking: nothing changes.
- Why that is still safe against false alarms: a wrong "fire" square stays on the map until a drone goes back and looks,
  and one or a few clear looks remove it. We wrote down a back-up rule in advance (only squares seen several times are kept
  forever; single sightings still fade), to be used only if the practice flight showed drones stuck on false alarms.
- Nothing else in the map changed: the detector's measured hit and false-alarm rates are the same numbers as before, because
  the camera images are made exactly as before.

## The drone behaviour: staying on the fire

- Before, a drone that reached a fire square marked it "checked" and flew on. Now, once its map says a square is probably
  fire (50% or more) and it has arrived, it **stays**: it moves between the squares the map already calls fire. (Found later by watching: it rarely looked at the squares
  just catching fire, so in about a third of tracking flights it stayed on one square while the fire spread. Version 3.1 fixes
  this by also checking the squares around the fire; see `docs/experiments/level3_v31.md`.)
- The camera looks forward and down, so the drone holds back about 70 m from the square and turns to face it, instead of
  hovering on top (where it would see nothing).
- It leaves only when its looks show no more smoke anywhere in that fire (burned out, or a false alarm).
- With two drones, one stays on the fire and the other keeps searching its half.
