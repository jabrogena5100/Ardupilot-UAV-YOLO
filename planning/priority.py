#!/usr/bin/env python3
"""
planning/priority.py — turning evidence of fire into somewhere to fly.

Extracted from the block inside step_grid() that used to chase HAZARD_UPDATE
cells. That block worked, but it took ground-truth fire as input, so it was
really an oracle follower. Same control logic here, fed from a source that can
be either:

    • DETECTION messages — this drone's own network output, or a neighbour's
    • HAZARD_UPDATE — ground truth, only when fire_model.oracle_hazards is on

which means you can run identical flight code in oracle mode and in perception
mode and compare the two fairly. That comparison is the Level 3 result.

Evidence decays
---------------
Each cell's evidence carries a TTL. A detection is a claim about a moment, not
a standing fact: smoke seen 90 seconds ago on a cell nobody has revisited is
weak evidence, and without decay a single false positive would pin a drone to
an empty cell for the rest of the run.

Upgrade path to mapping/probability_map.py
------------------------------------------
This class scores a cell as `max(conf)` over live detections, with a small
bonus for repeat sightings. That is a deliberate placeholder. The principled
version is a log-odds Bayesian grid:

    logit += log(sensitivity / (1 - specificity))       on a positive look
    logit += log((1 - sensitivity) / specificity)       on a negative look

which needs your Level 2 confusion matrices to supply sensitivity and
specificity per model — so it is worth writing *after* the eval matrix is run,
not before. When you do, swap the body of score() and leave choose() alone.

Version 2: map mode (2026-11-30)
--------------------------------
`enable_map()` attaches a mapping.probability_map.ProbabilityMap. In map mode the
planner is fed whole frames (`on_frame`: the cells the camera looked at plus the
detections), so a look that finds nothing *lowers* a cell's belief; a cell becomes
a target only when its posterior reaches `p_go`, and a committed target is dropped
when it falls below `p_keep`. Arrival, cooldown and the score-then-distance ranking
are unchanged. With no map attached every method behaves exactly as in V1, so the
frozen V1 configs reproduce.

Level 3 v3: TRACK (docs/experiments/level3_v3.md section 5)
-----------------------------------------------------------
`enable_track()` (map mode only). A UAV that arrives at its target while p >= p_go starts tracking that fire instead of clearing it.
The fire = cells at p >= p_keep linked within `track_link` (Chebyshev), carried forward from the previous step's group. The waypoint is
a FRONT cell (a fire cell with an in-grid 8-neighbour at p < p_keep; all fire cells if none), least recently looked at first, ties to the
nearest; the UAV dwells `track_dwell_s` there (the caller decides when it has arrived, at its stand-off point), then moves on. Tracking
ends when no cell of the fire is at p >= p_keep. Without enable_track() nothing here changes (V2 configs reproduce).

Level 3 v3.1 additions (docs/experiments/level3_v31.md; both off by default, so v3 configs reproduce):
  probe=True   the waypoint candidates also include PROBE cells: in-grid 8-neighbours of the fire not at p >= p_keep. v3 looked only at
               cells already believed hot, and from the stand-off point the camera sees one square, so spread never reached the map and
               a UAV could watch one square for the rest of the flight. A probe that shows smoke turns hot and joins the fire: the UAV
               follows the spread. Probes dwell `track_probe_dwell_s`. With probe on, a waypoint is also done once it has been in
               `track_looks` camera frames (own or peer) since it was chosen: the camera sees ~300 m wide, so the target is usually
               in view before the UAV reaches its stand-off point; every square in a frame counts as looked at (oldest-first order).
  area=cells   candidates are restricted to these cells (the UAV's own half); tracking ends when the fire has no cell there.
  split=(k, n) the n UAVs on one fire share it equally: candidates are sorted along the fire's longer extent (ties by the other
               coordinate) and UAV k takes the k-th of n equal slices; with too few candidates for its slice it takes them all.
               Every UAV computes this from the shared map, so the split agrees without messages.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

Cell = Tuple[int, int]

BURNING, BURNT = 1, 2


class Evidence:
    __slots__ = ("conf", "expires_at", "hits", "cls", "source", "last_t")

    def __init__(self, conf: float, expires_at: float, cls: str, source: str, t: float):
        self.conf = float(conf)
        self.expires_at = float(expires_at)
        self.hits = 1
        self.cls = cls
        self.source = source
        self.last_t = t


class PriorityPlanner:
    def __init__(
        self,
        detection_ttl_s: float = 20.0,
        hazard_ttl_s: float = 8.0,
        burnt_ttl_s: float = 20.0,
        conf_threshold: float = 0.45,
        arrive_radius_m: float = 1.0,
        repeat_bonus: float = 0.05,
        investigate_cooldown_s: float = 0.0,
    ):
        self.detection_ttl_s = detection_ttl_s
        self.hazard_ttl_s = hazard_ttl_s
        self.burnt_ttl_s = burnt_ttl_s
        self.conf_threshold = conf_threshold
        self.arrive_radius_m = arrive_radius_m
        self.repeat_bonus = repeat_bonus
        # After the UAV has flown to a flagged cell and cleared it, new detections of that cell are ignored for this long (they are
        # still broadcast and scored by fog). 0 = off = the original behaviour, in which fresh detections of the same smoke re-flag
        # the cell at once and the UAV can dwell on one fire indefinitely. The Level 3 configs set it identically for every arm.
        self.investigate_cooldown_s = float(investigate_cooldown_s)
        self.cooldown_until: Dict[Cell, float] = {}

        self.evidence: Dict[Cell, Evidence] = {}
        self.target: Optional[Cell] = None
        self.investigated: Set[Cell] = set()
        self.map = None                      # V2: mapping.probability_map.ProbabilityMap, or None = V1 reactive mode
        self.p_go = 0.5
        self.p_keep = 0.25
        self._now = 0.0
        # v3 TRACK (off unless enable_track)
        self.track_enabled = False
        self.track_link = 2
        self.track_dwell_s = 16.0
        self.track_fire: Optional[Set[Cell]] = None
        self.track_wp: Optional[Cell] = None
        self.track_wp_since: Optional[float] = None
        self.track_last_look: Dict[Cell, float] = {}
        self.n_track_starts = 0
        self.track_probe = False
        self.track_probe_dwell_s = 8.0
        self.track_area: Optional[Set[Cell]] = None
        self.track_split: Optional[Tuple[int, int]] = None
        self.track_cands: Set[Cell] = set()
        self.track_looks = 2
        self._wp_seen = 0

    # ---------------- V2 map mode ----------------

    def enable_map(self, pmap, p_go: float = 0.5, p_keep: float = 0.25) -> None:
        if not (0.0 < p_keep <= p_go < 1.0):
            raise ValueError(f"need 0 < p_keep <= p_go < 1, got {p_keep}, {p_go}")
        self.map, self.p_go, self.p_keep = pmap, float(p_go), float(p_keep)

    # ---------------- v3 TRACK ----------------

    def enable_track(self, link: int = 2, dwell_s: float = 16.0, probe: bool = False, probe_dwell_s: float = 8.0,
                     area: Optional[Iterable[Cell]] = None, split: Optional[Tuple[int, int]] = None) -> None:
        if self.map is None:
            raise ValueError("TRACK needs map mode")
        self.track_enabled, self.track_link, self.track_dwell_s = True, int(link), float(dwell_s)
        self.track_probe, self.track_probe_dwell_s = bool(probe), float(probe_dwell_s)
        self.track_area = None if area is None else {(int(i), int(j)) for i, j in area}
        self.track_split = None if split is None else (int(split[0]), max(1, int(split[1])))

    @property
    def tracking(self) -> bool:
        return self.track_fire is not None

    def _hot(self, now: float) -> Set[Cell]:
        return {c for c, _p in self.map.cells_above(self.p_keep, now)}

    def _grow(self, seeds: Iterable[Cell], hot: Set[Cell]) -> Set[Cell]:
        k = self.track_link
        group = set(c for c in seeds if c in hot)
        stack = list(group)
        while stack:
            i, j = stack.pop()
            for c in hot:
                if c not in group and max(abs(c[0] - i), abs(c[1] - j)) <= k:
                    group.add(c)
                    stack.append(c)
        return group

    def start_track(self, cell: Cell, now: float) -> None:
        self._now = max(self._now, float(now))
        hot = self._hot(self._now) | {cell}
        self.track_fire = self._grow([cell], hot)
        self.track_wp, self.track_wp_since = cell, None
        self.target = None
        self._wp_seen = 0
        self.n_track_starts += 1

    def stop_track(self) -> None:
        self.track_fire, self.track_wp, self.track_wp_since = None, None, None
        self._wp_seen = 0
        self.track_cands = set()

    def track_front(self, now: float) -> List[Cell]:
        """Front cells of the tracked fire (see module doc). Updates the carried-forward group."""
        if self.track_fire is None:
            return []
        hot = self._hot(now)
        k = self.track_link
        seeds = [c for c in hot if any(max(abs(c[0] - f[0]), abs(c[1] - f[1])) <= k for f in self.track_fire)]
        group = self._grow(seeds, hot)
        self.track_fire = group if group else None
        if not group:
            return []
        n = self.map.N
        front = [c for c in group
                 if any(0 <= c[0] + di < n and 0 <= c[1] + dj < n and (c[0] + di, c[1] + dj) not in hot
                        for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))]
        cands = set(front or group)
        if self.track_probe:
            cands |= {(c[0] + di, c[1] + dj) for c in group for di in (-1, 0, 1) for dj in (-1, 0, 1)
                      if 0 <= c[0] + di < n and 0 <= c[1] + dj < n and (c[0] + di, c[1] + dj) not in hot}
        if self.track_area is not None:
            cands &= self.track_area
        if self.track_split is not None and cands:
            k, m = self.track_split
            ext = [max(c[a] for c in group) - min(c[a] for c in group) for a in (0, 1)]
            ax = 0 if ext[0] >= ext[1] else 1
            order = sorted(cands, key=lambda c: (c[ax], c[1 - ax]))
            lo, hi = (len(order) * k) // m, (len(order) * (k + 1)) // m
            mine = order[lo:hi]
            cands = set(mine) if mine else set(order)
        return sorted(cands)

    def track_update(self, cur_cell: Optional[Cell], now: float, at_waypoint: bool) -> Optional[Cell]:
        """One TRACK step. `at_waypoint`: the UAV is at its stand-off point for the current waypoint. Returns the waypoint cell, or
        None when tracking has ended (no cell of the fire at p >= p_keep)."""
        self._now = max(self._now, float(now))
        front = self.track_front(self._now)
        if self.track_fire is None or not front:          # fire gone, or (with an area) none of it left in this UAV's area
            self.stop_track()
            return None
        self.track_cands = set(front)
        wp = self.track_wp
        if self.track_probe or self.track_area is not None or self.track_split is not None:
            need_new = wp is None or wp not in self.track_cands or (self.track_probe and self._wp_seen >= self.track_looks)
            if need_new and wp is not None and self._wp_seen >= self.track_looks:
                self.track_last_look[wp] = self._now
        else:                                              # v3 rule, unchanged
            need_new = wp is None or wp not in self.track_fire
        dwell = self.track_dwell_s if (wp in self.track_fire or not self.track_probe) else self.track_probe_dwell_s
        if not need_new and at_waypoint:
            if self.track_wp_since is None:
                self.track_wp_since = self._now
            elif self._now - self.track_wp_since >= dwell:
                self.track_last_look[wp] = self._now
                need_new = True
        if need_new:
            def rank(c: Cell) -> Tuple[float, int]:
                dist = 0 if cur_cell is None else max(abs(c[0] - cur_cell[0]), abs(c[1] - cur_cell[1]))
                return (self.track_last_look.get(c, -math.inf), dist)
            new = min(front, key=rank)
            self._wp_seen = 0
            if new != wp:
                self.track_wp, self.track_wp_since = new, None
            else:
                self.track_wp_since = None if not at_waypoint else self._now
        return self.track_wp

    @property
    def mode(self) -> str:
        return "reactive" if self.map is None else "map"

    def on_frame(self, looked: Optional[Iterable[Cell]], detections: Iterable[Tuple[int, int, float]], now: float) -> List[Cell]:
        """Map mode: one perception frame. `detections` = (i, j, conf); those below conf_threshold are not hits. Returns the hit
        cells. In reactive mode this just forwards each detection to on_detection (V1 behaviour)."""
        self._now = max(self._now, float(now))
        if self.map is None:
            for i, j, conf in detections:
                self.on_detection(i, j, "smoke", conf, now, source="self")
            return []
        hits = sorted({(int(i), int(j)) for i, j, conf in detections if float(conf) >= self.conf_threshold})
        self.map.update_frame(looked, hits, now)
        self._track_saw(looked)
        return hits

    def _track_saw(self, looked: Optional[Iterable[Cell]]) -> None:
        """v3.1 (track_probe): squares in a camera frame count as looked at; the current waypoint counts its looks."""
        if not (self.track_probe and self.tracking) or looked is None:
            return
        for c in looked:
            c = (int(c[0]), int(c[1]))
            self.track_last_look[c] = self._now
            if c == self.track_wp:
                self._wp_seen += 1

    def on_peer_frame(self, looked: Optional[Iterable[Cell]], hits: Iterable[Cell], now: float) -> None:
        """Map mode, shared map: apply a peer's frame (its footprint and its already-thresholded hits) exactly as our own."""
        if self.map is None:
            return
        self._now = max(self._now, float(now))
        self.map.update_frame(looked, [(int(i), int(j)) for i, j in hits], now)
        self._track_saw(looked)

    def has_belief(self) -> bool:
        return bool(self.map.L) if self.map is not None else bool(self.evidence)

    # ---------------- inputs ----------------

    def on_detection(self, i: int, j: int, cls: str, conf: float, now: float,
                     source: str = "nn") -> bool:
        """Record a neural-network detection. Returns True if it was strong
        enough to keep. Sub-threshold detections are dropped here rather than
        at the detector, so the DETECTION message still goes on the bus and
        fog still scores it — you want your false positives in the CSV, not
        quietly filtered out before anyone counts them."""
        if conf < self.conf_threshold:
            return False
        if self.map is not None:              # map mode: a peer's report is a hit with no footprint (no negative looks)
            self._now = max(self._now, float(now))
            self.map.update_frame(None, [(int(i), int(j))], now)
            return True
        key = (int(i), int(j))
        if now < self.cooldown_until.get(key, float("-inf")):
            return False
        ev = self.evidence.get(key)
        if ev is None:
            self.evidence[key] = Evidence(conf, now + self.detection_ttl_s, cls, source, now)
        else:
            ev.conf = max(ev.conf, float(conf))
            ev.expires_at = now + self.detection_ttl_s
            ev.hits += 1
            ev.last_t = now
        return True

    def on_hazard(self, i: int, j: int, state: int, now: float) -> None:
        """Ground-truth fire, oracle mode only."""
        key = (int(i), int(j))
        ttl = self.burnt_ttl_s if int(state) == BURNT else self.hazard_ttl_s
        conf = 0.5 if int(state) == BURNT else 1.0
        ev = self.evidence.get(key)
        if ev is None:
            self.evidence[key] = Evidence(conf, now + ttl, "fire", "oracle", now)
        else:
            ev.conf = max(ev.conf, conf)
            ev.expires_at = now + ttl
            ev.last_t = now

    # ---------------- maintenance ----------------

    def prune(self, now: float) -> None:
        self._now = max(self._now, float(now))
        if self.map is not None:
            if self.target is not None and self.map.prob(self.target, now) < self.p_keep:
                self.target = None
            return
        for key in [k for k, ev in self.evidence.items() if ev.expires_at <= now]:
            self.evidence.pop(key, None)
        if self.target is not None and self.target not in self.evidence:
            self.target = None

    def score(self, cell: Cell) -> float:
        if self.map is not None:
            return self.map.prob(cell, self._now)
        ev = self.evidence.get(cell)
        if ev is None:
            return 0.0
        return min(1.0, ev.conf + self.repeat_bonus * (ev.hits - 1))

    def clear(self, cell: Cell, now: Optional[float] = None) -> None:
        """Called on arrival: the cell has been looked at, drop it and move on (and, with a cooldown, do not re-flag it for a while)."""
        self.evidence.pop(cell, None)
        self.investigated.add(cell)
        if now is not None and self.investigate_cooldown_s > 0.0:
            self.cooldown_until[cell] = float(now) + self.investigate_cooldown_s
        if self.target == cell:
            self.target = None

    # ---------------- output ----------------

    def choose(self, cur_cell: Optional[Cell],
               avoid: Optional[Iterable[Cell]] = None) -> Optional[Cell]:
        """Pick the cell worth diverting to, or None to carry on with coverage.

        Ranking is score first, then distance. Score-first is what makes this a
        *priority* planner rather than a nearest-hazard follower: a confident
        detection across the map outranks a marginal one next door, which is
        the behaviour you want to be able to point at in a demo.

        Sticky targets: once committed, the drone keeps its target while the
        evidence lives, even if a slightly better cell appears. Re-ranking every
        tick makes drones oscillate between two similar candidates and arrive
        at neither."""
        avoid_set = set(avoid or ())
        if self.map is not None:
            return self._choose_map(cur_cell, avoid_set)
        if self.target is not None and self.target in self.evidence and self.target not in avoid_set:
            return self.target

        candidates = [c for c in self.evidence if c not in avoid_set]
        if not candidates:
            self.target = None
            return None

        def rank(c: Cell) -> Tuple[float, int]:
            dist = 0 if cur_cell is None else max(abs(c[0] - cur_cell[0]), abs(c[1] - cur_cell[1]))
            return (-self.score(c), dist)

        self.target = min(candidates, key=rank)
        return self.target

    def _choose_map(self, cur_cell: Optional[Cell], avoid_set: Set[Cell]) -> Optional[Cell]:
        now = self._now
        def cooling(c: Cell) -> bool:
            return now < self.cooldown_until.get(c, float("-inf"))
        t = self.target
        if t is not None and t not in avoid_set and not cooling(t) and self.map.prob(t, now) >= self.p_keep:
            return t
        candidates = [c for c, _p in self.map.cells_above(self.p_go, now) if c not in avoid_set and not cooling(c)]
        if not candidates:
            self.target = None
            return None

        def rank(c: Cell) -> Tuple[float, int]:
            dist = 0 if cur_cell is None else max(abs(c[0] - cur_cell[0]), abs(c[1] - cur_cell[1]))
            return (-self.map.prob(c, now), dist)

        self.target = min(candidates, key=rank)
        return self.target

    # ---------------- reporting ----------------

    def belief_grid(self, n_cells: int) -> List[List[float]]:
        """Current evidence as an N x N grid, for the BELIEF message. This is
        the placeholder the dashboard's probability layer draws; replace with
        the real posterior once probability_map.py lands."""
        if self.map is not None:
            return self.map.grid(self._now)
        grid = [[0.0] * n_cells for _ in range(n_cells)]
        for (i, j) in self.evidence:
            if 0 <= i < n_cells and 0 <= j < n_cells:
                grid[i][j] = self.score((i, j))
        return grid

    def live_cells(self) -> List[Cell]:
        if self.map is not None:
            return [c for c, _p in self.map.cells_above(self.p_keep, self._now)]
        return list(self.evidence.keys())