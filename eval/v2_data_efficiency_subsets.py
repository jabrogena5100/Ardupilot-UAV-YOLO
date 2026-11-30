#!/usr/bin/env python3
"""
eval/v2_data_efficiency_subsets.py — nested, clip-level subsets of the frozen Boreal v2 TRAIN partition for the V2 data-efficiency
experiment ("does synthetic data help when real data is scarce?").

Rules (fixed before any training):
  * Unit = normalised source clip (the Boreal v2 rule): a subset contains whole clips, so "less real data" means fewer fires/scenes,
    not fewer near-identical neighbouring frames.
  * Nested: every smaller subset is a prefix of the same clip order, so 10% is inside 25% is inside 50% is inside 100%.
  * Order: seeded shuffle within each site (seed 20261130), then round-robin over sites in a seeded site order, so small subsets still
    span several sites.
  * A subset is the shortest prefix whose frame count reaches the target fraction of train frames.
  * val and test are NOT subsampled: every run selects its checkpoint on the full Boreal v2 val and is tested on the frozen test.

    python3 eval/v2_data_efficiency_subsets.py      # writes docs/experiments/v2_data_efficiency/subsets.json
"""
import collections
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.boreal_v2_split import clip_site, parse  # noqa: E402

FILELISTS = os.path.join(ROOT, "docs", "experiments", "boreal_v2", "filelists.json")
OUT = os.path.join(ROOT, "docs", "experiments", "v2_data_efficiency", "subsets.json")
SEED = 20261130
TARGETS = {"r10": 0.10, "r25": 0.25, "r50": 0.50, "r100": 1.0}


def build():
    train = json.load(open(FILELISTS))["train"]
    clips = collections.OrderedDict()
    for f in train:
        v, _ = parse(f["name"])
        clips.setdefault(v, []).append(f)
    rng = random.Random(SEED)
    by_site = collections.defaultdict(list)
    for c in sorted(clips):
        by_site[clip_site(c)].append(c)
    sites = sorted(by_site)
    rng.shuffle(sites)
    for s in sites:
        rng.shuffle(by_site[s])
    order = []
    while any(by_site.values()):
        for s in sites:
            if by_site[s]:
                order.append(by_site[s].pop(0))
    total = len(train)
    out = {"seed": SEED, "source": "docs/experiments/boreal_v2/filelists.json (train partition)", "train_frames": total,
           "clip_order": order, "subsets": {}}
    for name, frac in TARGETS.items():
        acc, chosen = 0, []
        for c in order:
            if acc >= frac * total - 1e-9:
                break
            chosen.append(c)
            acc += len(clips[c])
        names = sorted(f["name"] for c in chosen for f in clips[c])
        files = [f for c in chosen for f in clips[c]]
        out["subsets"][name] = {
            "target_fraction": frac, "clips": chosen, "n_clips": len(chosen), "frames": len(names),
            "fraction_actual": round(len(names) / total, 4), "boxes": sum(f["n_boxes"] for f in files),
            "background_frames": sum(1 for f in files if f["n_boxes"] == 0),
            "sites": dict(collections.Counter(clip_site(c) for c in chosen)),
            "filelist_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(), "files": names}
    return out


def main():
    out = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    for n, s in out["subsets"].items():
        print(f"{n}: {s['n_clips']} clips, {s['frames']} frames ({s['fraction_actual']:.1%}), {s['boxes']} boxes, "
              f"{s['background_frames']} background, sites {s['sites']}")


if __name__ == "__main__":
    main()
