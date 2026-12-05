#!/usr/bin/env python3
"""
eval/level3_v3_figures.py — one arrival-time map per v3 held-out scenario (colour = minute each square caught fire), plus a 2 x 4 panel.

The fire is stepped offline with the frozen v3 settings (eval/level3_v3_fire.json). FireSim is deterministic given its seed and does not
depend on the drones, so this is the same fire every arm flew (checked against the flown fire_burn_*.csv by --check once runs exist).

    python3 eval/level3_v3_figures.py [--out docs/experiments/level3_v3/figures] [--check local_data/level3_v3/final/results]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval import level3_v3_fire_calibration as FC  # noqa: E402
from eval import level3_v3_scenarios as SC3  # noqa: E402
from wildfire_sim import FUEL_GRASS, FUEL_NONE  # noqa: E402

N, T = 10, 900
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # one hue, light (early) -> dark (late)
CMAP = LinearSegmentedColormap.from_list("arrival", RAMP)
INK, DIM = "#1a1a1a", "#6b6b6b"


def arrival(scen, fire):
    sim, _ = FC.simulate(fire, scen, T)
    arr = {}
    for i in range(N):
        for j in range(N):
            c = sim.cells[i][j]
            if c.ignited_at is not None:
                arr[(i, j)] = (c.ignited_at, c.burnt_at)
    return arr, sim


def draw(ax, scen, fire, title=True, labels=True):
    arr, sim = arrival(scen, fire)
    fuel = scen["fuel"]
    for i in range(N):
        for j in range(N):
            f = int(fuel[i * N + j])
            if f == FUEL_NONE:
                ax.add_patch(Rectangle((i, j), 1, 1, facecolor="#d9d9d9", edgecolor="#a6a6a6", hatch="///", lw=0))
            elif (i, j) in arr:
                t0 = arr[(i, j)][0]
                ax.add_patch(Rectangle((i, j), 1, 1, facecolor=CMAP(min(1.0, t0 / T)), edgecolor="white", lw=1.5))
                if labels:
                    ax.text(i + 0.5, j + 0.5, f"{t0 / 60:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if t0 / T > 0.45 else INK)
            else:
                ax.add_patch(Rectangle((i, j), 1, 1, facecolor="white", edgecolor="#eeeeee", lw=1))
            if f == FUEL_GRASS:
                ax.add_patch(Rectangle((i + 0.06, j + 0.06), 0.88, 0.88, fill=False, edgecolor="#5a9e2f", lw=1.2, ls=(0, (2, 2))))
    for (i, j) in scen["ignitions"]:
        ax.add_patch(Rectangle((i, j), 1, 1, fill=False, edgecolor=INK, lw=2.5))
    for _t, fi, fj, ti, tj in sim.embers:
        ax.annotate("", xy=(ti + 0.5, tj + 0.5), xytext=(fi + 0.5, fj + 0.5),
                    arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.2, ls="--"))
    a = math.radians(scen["wind_dir_deg"])
    ax.add_patch(FancyArrow(10.9 - 0.45 * math.sin(a), 9.1 - 0.45 * math.cos(a), 0.9 * math.sin(a), 0.9 * math.cos(a),
                            width=0.08, head_width=0.3, head_length=0.25, color=INK, length_includes_head=True, clip_on=False))
    ax.text(10.9, 8.2, "wind", ha="center", fontsize=7, color=DIM)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    burned = len(arr)
    if title:
        ax.set_title(f"scenario {scen['seed']}: {burned} square{'s' if burned != 1 else ''} burned by 15:00", fontsize=9, color=INK, loc="left")
    return arr


def legend(fig):
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, T / 60))
    cb = fig.colorbar(sm, ax=fig.axes, fraction=0.025, pad=0.04)
    cb.set_label("minute the square caught fire", color=INK, fontsize=9)
    cb.outline.set_visible(False)
    fig.text(0.01, 0.01, "Black outline = start square.  White = never burned by 15:00.  Grey hatched = road / water / rock (does not burn).  "
             "Green dashed = grass (spreads fast).  Orange dashed arrow = ember jump.  Simulated fire, identical in every flight of the scenario.",
             fontsize=7.5, color=DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "experiments", "level3_v3", "figures"))
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    fire = json.load(open(FC.OUT))
    held = SC3.load()["heldout"]
    os.makedirs(a.out, exist_ok=True)
    for s in held:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        draw(ax, s, fire)
        legend(fig)
        fig.savefig(os.path.join(a.out, f"arrival_{s['seed']}.png"), dpi=160, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for ax, s in zip(axes.flat, held):
        draw(ax, s, fire, labels=False)
    legend(fig)
    fig.suptitle("Level 3 v3 test fires: when each square caught fire (held-out scenarios)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.savefig(os.path.join(a.out, "arrival_all.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", a.out)
    if a.check:
        bad = 0
        for s in held:
            arr, _ = arrival(s, fire)
            for d in glob.glob(os.path.join(a.check, f"v3-*-{s['seed']}")):
                if ".stale" in d:
                    continue
                f = glob.glob(os.path.join(d, "fire_burn_*.csv"))
                if not f:
                    continue
                flown = {(int(r["i"]), int(r["j"])): float(r["ignite_t"]) for r in csv.DictReader(open(f[0]))}
                off = {c: t for c, (t, _b) in arr.items() if t <= max(flown.values(), default=0)}
                if set(flown) - set(arr) or any(abs(flown[c] - off.get(c, -1e9)) > 1.01 for c in flown):
                    bad += 1
                    print("MISMATCH", d)
        print("check done,", bad, "mismatching runs")


if __name__ == "__main__":
    main()
