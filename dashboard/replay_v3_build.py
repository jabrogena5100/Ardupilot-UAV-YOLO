#!/usr/bin/env python3
"""
dashboard/replay_v3_build.py — one self-contained HTML replay of a recorded Level 3 v3 / v3.1 flight (no server, no network).

Reads saved artifacts only, nothing interpolated or invented:
  pose_<tag>.csv        fog's 2 Hz record of each UAV (position, heading, planner mode P/I/T, target square), thinned to 1 Hz
  fire_burn_<tag>.csv   each square's ignition and burn-out time (the simulator's truth)
  fire_world_<tag>.json fuel map and wind
  belief_<tag>.csv      each UAV's probability map as logged by fog (sparse, every ~2 s)
  detections_<tag>.csv  detections, scored against the truth at arrival
Camera footprints are computed from the logged pose with the same projection as the analysis (eval/level3_v3_analyze.py), so the
"fire covered" counter is the analysis measure F5 (squares that caught fire seen while burning), replayed over time.

    python3 dashboard/replay_v3_build.py --run local_data/level3_v3/final/results/v3-A0-4009 --outdir ~/transfer/replays
"""
import argparse
import csv
import glob
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.level3_v3_analyze import pose_footprint  # noqa: E402

ARM = {"patrol2": "patrol (no detector)", "A": "Model A (synthetic-trained)", "B": "Model B (real Boreal)",
       "C100": "Model C (synthetic + 100% real fine-tune)", "C10": "Model C10 (synthetic + 10% real)", "R10": "Model R10 (10% real only)"}


def one(d, pat):
    return glob.glob(os.path.join(d, pat))[0]


def build(d):
    tag = dict(l.strip().split("=", 1) for l in open(one(d, "experiment_end_*.txt")) if "=" in l).get("tag") or os.path.basename(os.path.normpath(d))
    cfg = yaml.safe_load(open(one(d, "*.yaml")))
    world = json.load(open(one(d, "fire_world_*.json")))
    end = dict(l.strip().split("=", 1) for l in open(one(d, "experiment_end_*.txt")) if "=" in l)
    T = float(cfg["fog_tracker"]["max_seconds"])
    N = int(cfg["grid"]["cells"])
    poses, last = [], {}
    for r in csv.DictReader(open(one(d, "pose_*.csv"))):
        t = float(r["t"])
        if t > T or r["lat"] in ("", "None") or t - last.get(r["sys"], -9) < 1.0:
            continue
        last[r["sys"]] = t
        lat, lon, alt, hdg = float(r["lat"]), float(r["lon"]), float(r["alt"] or 120), float(r["hdg"] or 0)
        fp = sorted(pose_footprint(lat, lon, alt, hdg))
        poses.append([round(t, 1), int(r["sys"]), round(lat, 7), round(lon, 7), round(hdg), r["pm"],
                      [int(r["inv_i"]), int(r["inv_j"])] if r["inv_i"] != "" else None, [list(c) for c in fp]])
    fire = [[int(r["i"]), int(r["j"]), float(r["ignite_t"]), float(r["burnt_t"]) if r["burnt_t"] != "" else None]
            for r in csv.DictReader(open(one(d, "fire_burn_*.csv")))]
    bel = {}
    for r in csv.DictReader(open(one(d, "belief_*.csv"))):
        if float(r["t"]) <= T:
            bel.setdefault((r["sys"], r["t"]), []).append([int(r["i"]), int(r["j"]), round(float(r["p"]), 2)])
    belief = sorted([[float(t), int(s), v] for (s, t), v in bel.items()])
    dets = [[round(float(r["t"]), 1), int(r["sys"]), int(r["i"]), int(r["j"]), int(r["correct"])]
            for r in csv.DictReader(open(one(d, "detections_*.csv"))) if 0 <= float(r["t"]) <= T]
    parts = tag.replace("live-", "").split("-")         # v3-A0-4009, v31-A0-4001, live-v31-A0-3001
    arm = parts[1]
    fam = next((f for f in ("patrol2", "C100", "C10", "R10", "A", "B") if arm.startswith(f)), arm)
    return {"tag": tag, "arm": arm, "arm_label": ARM.get(fam, arm), "scenario": parts[-1], "map_kind": "practice map" if parts[-1].startswith("3") else "test map", "T": T, "N": N,
            "miles": cfg["grid"]["miles"], "origin": cfg["origin"], "fuel": world["fuel"], "wind_deg": world.get("wind_dir_deg"),
            "poses": poses, "fire": fire, "belief": belief, "dets": dets,
            "end": {k: end.get(k) for k in ("first_detection_t", "det_true", "det_false", "visited_frac")}}


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Replay __TAG__</title>
<style>
body{margin:0;background:#111418;color:#e6e8eb;font:14px/1.45 system-ui,sans-serif}
.wrap{display:flex;gap:18px;padding:16px;flex-wrap:wrap}
canvas{background:#000;border-radius:6px;max-width:100%}
.side{min-width:300px;max-width:380px}
h1{font-size:17px;margin:0 0 4px}.dim{color:#9aa3ad}
.tile{background:#1b2027;border-radius:6px;padding:8px 10px;margin:8px 0}
.tile b{font-size:20px}
.ctl{display:flex;gap:8px;align-items:center;margin:10px 0;flex-wrap:wrap}
button,select{background:#2a313a;color:#e6e8eb;border:1px solid #3a434e;border-radius:5px;padding:5px 10px;font:inherit;cursor:pointer}
input[type=range]{width:100%}
.key span{display:inline-block;margin-right:10px}.key i{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:-2px;border-radius:2px}
</style></head><body><div class="wrap">
<div><canvas id="cv" width="720" height="720"></canvas>
<div class="ctl"><button id="play">Play</button>
<select id="spd"><option value="5">5x</option><option value="10" selected>10x</option><option value="30">30x</option><option value="1">1x</option></select>
<span id="clock" class="dim"></span></div>
<input type="range" id="seek" min="0" max="900" step="1" value="0">
<div class="key dim"><span><i style="background:#ff5722"></i>burning (truth)</span><span><i style="background:#5a3a2a"></i>burnt</span>
<span><i style="border:2px solid #ffd400"></i>drones' map: fire likely</span><span><i style="background:rgba(255,255,255,.25)"></i>camera view</span>
<span><i style="background:#7a8ea8"></i>road / no fuel</span></div></div>
<div class="side"><h1>Recorded flight __TAG__</h1>
<div class="dim" id="sub"></div>
<div class="tile">Fire covered<br><b id="cov">—</b><div class="dim" id="covsub">squares that caught fire, seen by a camera while burning</div></div>
<div class="tile">Burning now / on the drones' map<br><b id="burn">—</b></div>
<div class="tile" id="uav1"></div><div class="tile" id="uav2"></div>
<div class="tile">Detections so far<br><b id="det">—</b></div>
<p class="dim">Replay of saved logs only (fog's 2 Hz pose record thinned to 1 Hz, the fire simulator's truth, the logged maps). Camera
views use the analysis projection. One flight, shown for illustration; results are the recorded experiment means.</p></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById("cv"), g = cv.getContext("2d"), N = D.N, S = cv.width / N;
const side = D.miles * 1609.344, R = 6378137, d2r = Math.PI / 180;
const COL = {1: "#4fc3f7", 2: "#f06292"}, MODE = {P: "searching", I: "going to check a square", T: "staying on the fire"};
const el = (id) => document.getElementById(id);
el("sub").textContent = `${D.arm_label} · ${D.map_kind || "test map"} ${D.scenario} · ${Math.round(D.T / 60)}-minute flight`;
el("seek").max = D.T;
function px(lat, lon) { const n = (lat - D.origin.lat) * d2r * R, e = (lon - D.origin.lon) * d2r * R * Math.cos(D.origin.lat * d2r);
  return [((e + side / 2) / side) * cv.width, cv.height - ((n + side / 2) / side) * cv.height]; }
const bySys = {}; for (const p of D.poses) (bySys[p[1]] = bySys[p[1]] || []).push(p);
// fire covered over time: a square counts once a camera held it while it burned
const burnAt = (c, t) => c[2] <= t && (c[3] == null || t < c[3]);
const fireMap = new Map(D.fire.map((c) => [c[0] + "," + c[1], c]));
const coveredAt = new Map();
for (const p of D.poses) for (const [i, j] of p[7]) { const c = fireMap.get(i + "," + j), k = i + "," + j;
  if (c && burnAt(c, p[0]) && !coveredAt.has(k)) coveredAt.set(k, p[0]); }
function last(arr, t, key = (x) => x[0]) { let lo = 0, hi = arr.length - 1, r = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (key(arr[m]) <= t) { r = m; lo = m + 1; } else hi = m - 1; } return r; }
const belBy = {}; for (const b of D.belief) (belBy[b[1]] = belBy[b[1]] || []).push(b);
let t = 0, playing = false, lastFrame = null;
function draw() {
  g.fillStyle = "#000"; g.fillRect(0, 0, cv.width, cv.height);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const x = i * S, y = (N - 1 - j) * S, fu = +D.fuel[i * N + j];
    g.fillStyle = fu === 0 ? "rgba(110,140,175,0.45)" : fu === 1 ? "rgba(150,200,70,0.22)" : "rgba(30,90,45,0.32)"; g.fillRect(x, y, S, S);
    const c = fireMap.get(i + "," + j);
    if (c && c[2] <= t) { if (c[3] != null && t >= c[3]) { g.fillStyle = "rgba(90,58,42,0.95)"; g.fillRect(x, y, S, S); }
      else { g.fillStyle = "rgba(255,87,34,0.55)"; g.fillRect(x, y, S, S); } }
  }
  const mapNow = new Set();
  for (const s in belBy) { const k = last(belBy[s], t); if (k >= 0 && t - belBy[s][k][0] < 5) for (const [i, j, p] of belBy[s][k][2]) if (p >= 0.25) mapNow.add(i + "," + j); }
  g.lineWidth = 3; g.strokeStyle = "#ffd400"; for (const k of mapNow) { const [i, j] = k.split(",").map(Number); g.strokeRect(i * S + 3, (N - 1 - j) * S + 3, S - 6, S - 6); }
  g.strokeStyle = "rgba(255,255,255,0.08)"; g.lineWidth = 1; for (let k = 1; k < N; k++) { g.beginPath(); g.moveTo(k * S, 0); g.lineTo(k * S, cv.height); g.moveTo(0, k * S); g.lineTo(cv.width, k * S); g.stroke(); }
  for (const s in bySys) { const a = bySys[s], k = last(a, t); if (k < 0) continue; const p = a[k];
    g.fillStyle = "rgba(255,255,255,0.16)"; for (const [i, j] of p[7]) g.fillRect(i * S, (N - 1 - j) * S, S, S);
    g.strokeStyle = COL[s]; g.globalAlpha = 0.6; g.lineWidth = 2; g.beginPath();
    for (let m = Math.max(0, k - 600); m <= k; m++) { const [x, y] = px(a[m][2], a[m][3]); m === Math.max(0, k - 600) ? g.moveTo(x, y) : g.lineTo(x, y); } g.stroke(); g.globalAlpha = 1;
    const [x, y] = px(p[2], p[3]);
    if (p[6]) { g.setLineDash([6, 5]); g.beginPath(); g.moveTo(x, y); g.lineTo((p[6][0] + 0.5) * S, (N - 0.5 - p[6][1]) * S); g.stroke(); g.setLineDash([]); }
    g.save(); g.translate(x, y); g.rotate(p[4] * d2r); g.fillStyle = COL[s]; g.beginPath(); g.moveTo(0, -11); g.lineTo(8, 8); g.lineTo(-8, 8); g.closePath(); g.fill();
    g.strokeStyle = "#000"; g.lineWidth = 1.5; g.stroke(); g.restore();
    g.fillStyle = "#fff"; g.font = "bold 13px sans-serif"; g.fillText("UAV " + s, x + 11, y - 9);
    el("uav" + s).innerHTML = `<span style="color:${COL[s]}">&#9679;</span> UAV ${s}: <b style="font-size:15px">${MODE[p[5]] || p[5]}</b>`
      + (p[6] ? ` <span class="dim">square (${p[6][0]},${p[6][1]})</span>` : ""); }
  if (D.wind_deg != null) { const a = D.wind_deg * d2r, cx = cv.width - 46, cy = 46;          // arrow points where the wind blows to
    g.strokeStyle = "#fff"; g.lineWidth = 3; g.beginPath(); g.moveTo(cx - 22 * Math.sin(a), cy + 22 * Math.cos(a)); g.lineTo(cx + 22 * Math.sin(a), cy - 22 * Math.cos(a)); g.stroke();
    g.beginPath(); g.arc(cx + 22 * Math.sin(a), cy - 22 * Math.cos(a), 5, 0, 7); g.fillStyle = "#fff"; g.fill(); g.font = "11px sans-serif"; g.fillText("wind", cx - 14, cy + 36); }
  const started = D.fire.filter((c) => c[2] <= t), burning = started.filter((c) => burnAt(c, t));
  const cov = [...coveredAt.values()].filter((x) => x <= t).length;
  el("cov").textContent = started.length ? Math.round(100 * cov / started.length) + "%" : "—";
  el("covsub").textContent = `${cov} of ${started.length} squares that caught fire were seen by a camera while burning`;
  el("burn").textContent = `${burning.length} / ${[...mapNow].filter((k) => fireMap.has(k) && burnAt(fireMap.get(k), t)).length}`;
  const ds = D.dets.filter((d) => d[0] <= t); el("det").textContent = `${ds.filter((d) => d[4]).length} correct · ${ds.filter((d) => !d[4]).length} wrong`;
  el("clock").textContent = `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")} / ${Math.floor(D.T / 60)}:00`;
  el("seek").value = t;
}
function frame(ts) { if (playing && lastFrame != null) { t = Math.min(D.T, t + (ts - lastFrame) / 1000 * +el("spd").value); if (t >= D.T) { playing = false; el("play").textContent = "Play"; } draw(); }
  lastFrame = ts; requestAnimationFrame(frame); }
el("play").onclick = () => { if (t >= D.T) t = 0; playing = !playing; el("play").textContent = playing ? "Pause" : "Play"; };
el("seek").oninput = (e) => { t = +e.target.value; draw(); };
draw(); requestAnimationFrame(frame);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for d in a.run:
        data = build(d)
        out = os.path.join(a.outdir, f"replay_{data['tag']}.html")
        open(out, "w").write(PAGE.replace("__TAG__", data["tag"]).replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        print(out, f"{os.path.getsize(out) // 1024} KB")


if __name__ == "__main__":
    main()
