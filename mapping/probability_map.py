#!/usr/bin/env python3
"""
mapping/probability_map.py — a log-odds belief grid: "how likely is it that this cell is burning?"

Version 2 replacement for the V1 placeholder (`PriorityPlanner.score() = max(conf)`), which let a detection at confidence 0.01
pull the UAV exactly as hard as one at 0.99 and ignored every frame in which the camera saw a cell and found nothing.

Model (one binary hypothesis per cell, B = "cell is burning / smoking")
-----------------------------------------------------------------------
Each perception frame is a *look* at the cells in the camera footprint. For a looked-at cell the detector either reports smoke
there (a hit, after the arm's confidence threshold) or it does not. With

    s = P(hit in cell | B, cell in view)        the arm's per-frame sensitivity
    f = P(hit in cell | not B, cell in view)    the arm's per-cell false-hit rate

the Bayes update in log-odds is

    hit:      L += log(s / f)
    no hit:   L += log((1 - s) / (1 - f))

Both rates are measured per arm on the CALIBRATION scenarios only (eval/v2_map_params.py -> eval/v2_map_params.json); the held-out
scenarios never inform them. A detection reported in a cell outside the computed footprint (the box anchor can land just past the
footprint polygon) is still a hit for that cell.

Two deliberate departures from the textbook filter, both because frames are not independent and the world changes:
  * forgetting: L decays toward the prior with half-life `half_life_s` (fire states change; consecutive frames are correlated);
  * clamping: L is kept in [l_min, l_max], so neither a long run of hits nor of misses makes a cell impossible to revise.
At most one update per cell per frame (several boxes on one cell in one frame are one hit).

Level 3 v3 (docs/experiments/level3_v3.md section 4): `decay_mode` chooses the forgetting.
  "all"          (default, V2) every cell decays toward the prior with half-life `half_life_s`
  "none"         no forgetting with time: belief moves only when a frame looks at the cell (a fire does not go out because the UAV left)
  "unconfirmed"  cells with >= `confirm_hits` hits never decay; the others decay as in "all" (pre-registered fallback)

This module knows nothing about flight. planning/priority.py reads `prob()` and decides where to go.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Cell = Tuple[int, int]


def logit(p: float) -> float:
    p = min(1.0 - 1e-12, max(1e-12, float(p)))
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class ProbabilityMap:
    def __init__(self, n_cells: int, sensitivity: float, false_rate: float, prior: float = 0.01,
                 half_life_s: float = 120.0, l_min: float = -6.0, l_max: float = 6.0, decay_mode: str = "all",
                 confirm_hits: int = 3):
        if not (0.0 < false_rate < sensitivity < 1.0):
            raise ValueError(f"need 0 < false_rate < sensitivity < 1, got f={false_rate} s={sensitivity}")
        self.N = int(n_cells)
        self.s, self.f = float(sensitivity), float(false_rate)
        self.prior = float(prior)
        self.l0 = logit(prior)
        self.half_life_s = float(half_life_s)
        if decay_mode not in ("all", "none", "unconfirmed"):
            raise ValueError(f"decay_mode must be all|none|unconfirmed, got {decay_mode!r}")
        self.decay_mode = decay_mode
        self.confirm_hits = int(confirm_hits)
        self.hits: Dict[Cell, int] = {}
        self.l_min, self.l_max = float(l_min), float(l_max)
        self.l_hit = math.log(self.s / self.f)
        self.l_miss = math.log((1.0 - self.s) / (1.0 - self.f))
        self.L: Dict[Cell, float] = {}          # sparse: absent = prior
        self.t_last: Dict[Cell, float] = {}
        self.n_frames = 0

    # ---------------- updates ----------------

    def _decayed(self, c: Cell, now: float) -> float:
        L = self.L.get(c)
        if L is None:
            return self.l0
        if self.half_life_s <= 0.0 or self.decay_mode == "none":
            return L
        if self.decay_mode == "unconfirmed" and self.hits.get(c, 0) >= self.confirm_hits:
            return L
        dt = max(0.0, now - self.t_last.get(c, now))
        return self.l0 + (L - self.l0) * 0.5 ** (dt / self.half_life_s)

    def _set(self, c: Cell, L: float, now: float) -> None:
        L = min(self.l_max, max(self.l_min, L))
        self.L[c] = L
        self.t_last[c] = now

    def update_frame(self, looked: Optional[Iterable[Cell]], hits: Iterable[Cell], now: float) -> None:
        """One perception frame: `looked` = cells in the camera footprint (None = unknown: hits only), `hits` = cells with a
        detection at or above the arm's threshold."""
        hit_set = {(int(i), int(j)) for i, j in hits if 0 <= int(i) < self.N and 0 <= int(j) < self.N}
        look_set = set() if looked is None else {(int(i), int(j)) for i, j in looked if 0 <= int(i) < self.N and 0 <= int(j) < self.N}
        for c in hit_set:
            self._set(c, self._decayed(c, now) + self.l_hit, now)
            self.hits[c] = self.hits.get(c, 0) + 1
        for c in look_set - hit_set:
            self._set(c, self._decayed(c, now) + self.l_miss, now)
        self.n_frames += 1

    def reset(self, c: Cell, now: float) -> None:
        self.L.pop(c, None)
        self.t_last.pop(c, None)
        self.hits.pop(c, None)

    # ---------------- queries ----------------

    def prob(self, c: Cell, now: float) -> float:
        return sigmoid(self._decayed(c, now))

    def cells_above(self, p_min: float, now: float) -> List[Tuple[Cell, float]]:
        out = [(c, self.prob(c, now)) for c in self.L]
        return [(c, p) for c, p in out if p >= p_min]

    def grid(self, now: float) -> List[List[float]]:
        g = [[self.prior] * self.N for _ in range(self.N)]
        for (i, j) in self.L:
            g[i][j] = self.prob((i, j), now)
        return g

    def hits_to_go(self, p_go: float) -> int:
        """How many consecutive hits from the prior (no decay) push a cell to p_go: a one-number summary of how trusting the map is."""
        need = logit(p_go) - self.l0
        return max(1, math.ceil(need / self.l_hit - 1e-12))


def from_params(n_cells: int, params: Dict[str, float]) -> ProbabilityMap:
    return ProbabilityMap(n_cells, sensitivity=float(params["sensitivity"]), false_rate=float(params["false_rate"]),
                          prior=float(params.get("prior", 0.01)), half_life_s=float(params.get("half_life_s", 120.0)),
                          l_min=float(params.get("l_min", -6.0)), l_max=float(params.get("l_max", 6.0)),
                          decay_mode=str(params.get("decay_mode", "all")), confirm_hits=int(params.get("confirm_hits", 3)))
