#!/usr/bin/env python3
"""
eval/v2_figures.py — slide figures for V2, drawn only from committed result files (no number is typed in here):
  docs/experiments/level3_v2/summary.md            -> docs/v2/figures/level3_v2_map.png
  docs/experiments/v2_data_efficiency/results.json -> docs/v2/figures/data_efficiency.png
  docs/experiments/level3_multi/summary.md         -> docs/v2/figures/multi_uav.png

    python3 eval/v2_figures.py
Colours: validated categorical pair (blue #257de0, orange #f47230; dataviz validator, light surface), grey for the patrol reference.
Orange is below 3:1 contrast on white, so every bar and point carries a direct value label.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "v2", "figures")
BLUE, ORANGE, GREY, INK, DIM, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": DIM, "axes.labelcolor": INK, "xtick.color": DIM,
                     "ytick.color": DIM, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 15, "axes.titlelocation": "left"})


def table(path, label):
    """Row `label` of the first markdown table in `path` whose header starts with '| metric |' -> {column: float or None}."""
    lines = open(path).read().splitlines()
    head = None
    for ln in lines:
        if ln.startswith("| metric |"):
            head = [c.strip() for c in ln.strip("|").split("|")]
        elif head and ln.startswith(f"| {label} |"):
            vals = [c.strip() for c in ln.strip("|").split("|")]
            return {h: (None if v in ("-", "") else float(v)) for h, v in zip(head[1:], vals[1:])}
    raise KeyError(label)


def censored(path):
    m = re.search(r"censored\): (.*)", open(path).read())
    return {k: v for k, v in (x.split(" ") for x in m.group(1).split(", "))}


def bars(ax, labels, values, colors, notes=None, unit=" s"):
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yy, v, n in zip(y, values, notes or [""] * len(values)):
        ax.text(v + max(values) * 0.015, yy, f"{v:.0f}{unit}" + (f"  {n}" if n else ""), va="center", color=INK, fontsize=12)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def fig_level3_v2():
    p = os.path.join(ROOT, "docs/experiments/level3_v2/summary.md")
    v = table(p, "first visit of ignition cell (s)")
    c = censored(p)
    keys = ["baseline", "A", "Am", "B", "Bm"]
    labels = ["Patrol (no detector)", "Model A · V1 rule", "Model A · V2 map", "Model B · V1 rule", "Model B · V2 map"]
    colors = [GREY, BLUE, ORANGE, BLUE, ORANGE]
    notes = ["" if c[k].startswith("0/") else f"({c[k]} not visited by 600 s)" for k in keys]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars(ax, labels, [v[k] for k in keys], colors, notes)
    ax.set_xlim(0, 640)
    ax.set_xlabel("first visit of the fire's starting square, s (mean of 8 scenarios; capped at 600 s)")
    ax.set_title("One drone: the map rescues Model B; the patrol is still first")
    h = [plt.Rectangle((0, 0), 1, 1, color=x) for x in (GREY, BLUE, ORANGE)]
    ax.legend(h, ["patrol", "V1 rule (every detection pulls)", "V2 probability map"], frameon=False, loc="upper right", fontsize=11)
    fig.tight_layout()
    return fig


def fig_data_efficiency():
    d = json.load(open(os.path.join(ROOT, "docs/experiments/v2_data_efficiency/results.json")))["primary"]
    fr = ["r10", "r25", "r50", "r100"]
    x = [10, 25, 50, 100]
    fig, ax = plt.subplots(figsize=(10, 5))
    series = (("real", BLUE, "real footage only"), ("mixed", ORANGE, "real + 3,479 synthetic images"))
    means = {k: [sum(d[f][k].values()) / len(d[f][k]) for f in fr] for k, _c, _n in series}
    for kind, col, name in series:
        for xx, f in zip(x, fr):
            seeds = list(d[f][kind].values())
            ax.scatter([xx] * len(seeds), seeds, s=36, color=col, alpha=0.45, edgecolor="white", linewidth=1, zorder=3)
        ax.plot(x, means[kind], color=col, lw=2.5, marker="o", ms=9, markeredgecolor="white", markeredgewidth=2, zorder=4, label=name)
        other = means["mixed" if kind == "real" else "real"]
        for xx, m, o in zip(x, means[kind], other):
            ax.annotate(f"{m * 100:.0f}%", (xx, m), xytext=(0, 12 if m >= o else -20), textcoords="offset points", ha="center",
                        color=INK, fontsize=12)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.06), fontsize=12)
    ax.set_xscale("log")
    ax.set_xticks(x, ["10%\n(2 clips)", "25%", "50%", "100%\n(18 clips)"])
    ax.minorticks_off()
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0], ["40%", "60%", "80%", "100%"])
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("share of the real Boreal training clips used")
    ax.set_ylabel("accuracy on real smoke (Boreal test mAP50)")
    ax.set_title("Synthetic images help most when real footage is scarce")
    ax.text(0.99, 0.02, "lines = mean of seeds, dots = individual seeds", transform=ax.transAxes, ha="right", color=DIM, fontsize=10)
    fig.tight_layout()
    return fig


def fig_multi():
    p = os.path.join(ROOT, "docs/experiments/level3_multi/summary.md")
    ign = table(p, "first visit of ignition cell, either UAV (s)")
    cov = table(p, "coverage at 600 s")
    keys = ["patrol2", "AI", "AS", "BI", "BS"]
    labels = ["2-drone patrol", "Model A · private maps", "Model A · shared map", "Model B · private maps", "Model B · shared map"]
    colors = [GREY, BLUE, ORANGE, BLUE, ORANGE]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5))
    bars(a1, labels, [ign[k] for k in keys], colors)
    a1.set_xlim(0, 400)
    a1.set_xlabel("first visit of the fire's starting square, s (capped at 600 s)")
    a1.set_title("Sharing did not get there sooner…")
    bars(a2, labels, [cov[k] * 100 for k in keys], colors, unit="%")
    a2.set_yticks([])
    a2.set_xlim(0, 60)
    a2.set_xlabel("share of the area flown over in 10 min")
    a2.set_title("…it pulled the second drone onto the fire")
    h = [plt.Rectangle((0, 0), 1, 1, color=x) for x in (GREY, BLUE, ORANGE)]
    a2.legend(h, ["patrol", "private maps", "shared map"], frameon=False, loc="lower right", fontsize=11)
    fig.text(0.01, 0.015, "Means of 8 scenarios × 3 seeds. Directional only (4 fire locations).", color=DIM, fontsize=10)
    fig.subplots_adjust(left=0.165, right=0.98, bottom=0.2, top=0.9, wspace=0.08)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("level3_v2_map", fig_level3_v2), ("data_efficiency", fig_data_efficiency), ("multi_uav", fig_multi)):
        fig = f()
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=160, facecolor="white")
        plt.close(fig)
        print("wrote", os.path.join(OUT, f"{name}.png"))


if __name__ == "__main__":
    main()
