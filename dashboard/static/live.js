/* dashboard/static/live.js: mission control for one live two-UAV flight (demo_live.py).
 * Reads /api/state (the read-only bus mirror), /api/trails and /api/demo (static metadata from demo_live.py). Nothing is invented:
 * positions are MAVLink telemetry (POSE), coverage, fire truth, the drones' map and scored detections come from fog's FOG_STATE,
 * "first drone over fire" is the dashboard server's own observation of that stream. Recorded numbers come from the committed
 * per-run CSV of the experiment, for the same arm family and scenario. */
const el = (id) => document.getElementById(id);
const cv = el("map"), g = cv.getContext("2d");
let META = null, STATE = null;
const trails = new Map();           // sys -> [[x, y], ...] canvas px
const lastSeen = new Map();
const pings = [];                   // {i, j, ok, born}
const seenDet = new Map();          // key -> scored detection, all seen this page session
let lastT = null, PRIMED = false;
const PING_MS = 2600;

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const mmss = (t) => (t == null ? "—" : Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0"));
const secs = (t) => (t == null ? "—" : Math.round(t) + " s");
const pctf = (x) => (x == null ? "—" : Math.round(100 * x) + "%");
function bitmapToSet(hex, N) {
  const out = new Set(); if (!hex) return out;
  let b; try { b = BigInt("0x" + hex); } catch (e) { return out; }
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if ((b >> BigInt(i * N + j)) & 1n) out.add(i + "," + j);
  return out;
}
const fireAt = (s, N, i, j) => { const c = s ? s.charCodeAt(i * N + j) : NaN; return isNaN(c) ? 0 : c - 48; };   // bit/char index i*N + j
function toPx(lat, lon) {           // flat-earth projection as mission/geo.py; grid centred on origin, cell (0,0) south-west
  const R = 6378137, d2r = Math.PI / 180, side = META.miles * 1609.344;
  const n = (lat - META.origin.lat) * d2r * R, e = (lon - META.origin.lon) * d2r * R * Math.cos(META.origin.lat * d2r);
  return [((e + side / 2) / side) * cv.width, cv.height - ((n + side / 2) / side) * cv.height];
}
const uavOf = (sid) => META.uavs.find((u) => String(u.sys) === String(sid));
const colOf = (sid) => (uavOf(sid) || { color: "#fff" }).color;

function ingest(state) {
  const w = state.world || {};
  if (lastT != null && w.t != null && w.t + 5 < lastT) { trails.clear(); seenDet.clear(); pings.length = 0; }   // a new run started
  if (w.t != null) lastT = w.t;
  for (const [sid, a] of Object.entries(state.agents || {})) {
    if (a.lat == null || a.lon == null || a.stale || lastSeen.get(sid) === a.last_t) continue;
    lastSeen.set(sid, a.last_t);
    const p = toPx(a.lat, a.lon), t = trails.get(sid) || [], q = t[t.length - 1];
    if (!q || Math.hypot(q[0] - p[0], q[1] - p[1]) > 1.5) { t.push(p); if (t.length > 4000) t.shift(); }
    trails.set(sid, t);
  }
  const primed = PRIMED; PRIMED = true;          // detections already present when the page opens are listed, not animated
  for (const d of w.recent_det || []) {
    const k = [d.t, d.sys, d.i, d.j, d.conf].join("|");
    if (seenDet.has(k)) continue;
    seenDet.set(k, d);
    if (primed && !state.ended && pings.length < 40) pings.push({ i: d.i, j: d.j, ok: !!d.correct, born: performance.now() });
  }
}

function drawUav(x, y, hdg, num, sub, color, faded) {
  const W = cv.width;
  g.save(); g.globalAlpha = faded ? 0.4 : 1;
  if (hdg != null) {
    const a = (hdg * Math.PI) / 180, ux = Math.sin(a), uy = -Math.cos(a), px = -uy, py = ux;
    g.fillStyle = color; g.beginPath();
    g.moveTo(x + ux * 36, y + uy * 36); g.lineTo(x + ux * 17 + px * 10, y + uy * 17 + py * 10); g.lineTo(x + ux * 17 - px * 10, y + uy * 17 - py * 10); g.closePath(); g.fill();
  }
  g.shadowColor = color; g.shadowBlur = faded ? 0 : 24; g.fillStyle = color; g.strokeStyle = "#000"; g.lineWidth = 3;
  g.beginPath(); g.arc(x, y, 16, 0, 7); g.fill(); g.stroke(); g.shadowBlur = 0;
  g.fillStyle = "#000"; g.font = "bold 18px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(num), x, y + 1);
  if (sub) {
    g.font = "bold 17px sans-serif"; const bw = g.measureText(sub).width + 16, bh = 28, right = x + 26 + bw < W - 4;
    const bx = right ? x + 26 : x - 26 - bw, by = Math.min(Math.max(y - bh - 12, 4), W - bh - 4);
    g.fillStyle = "rgba(0,0,0,.85)"; g.strokeStyle = color; g.lineWidth = 2;
    g.beginPath(); g.roundRect ? g.roundRect(bx, by, bw, bh, 6) : g.rect(bx, by, bw, bh); g.fill(); g.stroke();
    g.fillStyle = color; g.textAlign = "left"; g.fillText(sub, bx + 8, by + bh / 2 + 1);
  }
  g.restore();
}

function draw(now) {
  if (!STATE) return;
  const w = STATE.world || {}, N = w.N || META.N, S = cv.width / N;
  const showB = el("l-belief").checked, showT = el("l-truth").checked;
  g.fillStyle = "#000"; g.fillRect(0, 0, cv.width, cv.height);
  const vis = bitmapToSet(w.vis, N);
  const belief = new Map(); for (const [bi, bj, p] of w.belief || []) belief.set(bi + "," + bj, p);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const x = i * S, y = (N - 1 - j) * S, f = fireAt(w.fire, N, i, j);
    if (w.fuel) {                                               // v3 fuel map (simulation truth): grass / forest / does not burn
      const fu = fireAt(w.fuel, N, i, j);
      g.fillStyle = fu === 0 ? "rgba(110,140,175,0.42)" : fu === 1 ? "rgba(150,200,70,0.20)" : "rgba(30,90,45,0.28)";
      g.fillRect(x, y, S, S);
    }
    if (vis.has(i + "," + j)) { g.fillStyle = "rgba(255,255,255,0.12)"; g.fillRect(x, y, S, S); }
    if (showT && f === 2) { g.fillStyle = "rgba(70,45,35,0.92)"; g.fillRect(x, y, S, S);           // burnt scar: dark, hatched
      g.strokeStyle = "rgba(0,0,0,0.5)"; g.lineWidth = 2; g.beginPath();
      for (let k = -S; k < S; k += S / 6) { g.moveTo(x + Math.max(0, k), y + Math.max(0, -k)); g.lineTo(x + Math.min(S, S + k), y + Math.min(S, S - k)); }
      g.stroke(); }
    if (showT && f === 1) { g.fillStyle = "rgba(255,87,34,0.30)"; g.fillRect(x, y, S, S); }      // burning now
    const p = belief.get(i + "," + j);
    if (showB && p != null) {                                   // yellow (unsure) -> red (sure)
      const r = 255, gg = Math.round(212 * (1 - Math.min(1, p))), a = 0.18 + 0.7 * Math.min(1, p);
      g.fillStyle = `rgba(${r},${gg},0,${a})`; g.fillRect(x + 1, y + 1, S - 2, S - 2);
      if (p >= 0.1) { g.fillStyle = p >= 0.5 ? "#fff" : "rgba(255,255,255,.75)"; g.font = `bold ${Math.round(S * 0.24)}px sans-serif`;
        g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(Math.round(100 * p) + "%", x + S / 2, y + S / 2); }
    }
  }
  g.strokeStyle = "rgba(255,255,255,0.08)"; g.lineWidth = 1;
  for (let k = 0; k <= N; k++) { g.beginPath(); g.moveTo(k * S, 0); g.lineTo(k * S, cv.height); g.stroke(); g.beginPath(); g.moveTo(0, k * S); g.lineTo(cv.width, k * S); g.stroke(); }
  if (showT) {                                                  // real fire: flickering outline, so the drones' map underneath stays visible
    const fl = 0.75 + 0.25 * Math.sin(now / 140);
    g.strokeStyle = `rgba(255,87,34,${fl})`; g.lineWidth = 5;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (fireAt(w.fire, N, i, j) === 1) g.strokeRect(i * S + 4, (N - 1 - j) * S + 4, S - 8, S - 8);
  }
  g.lineWidth = 2; g.setLineDash([8, 7]); g.globalAlpha = 0.5;       // each drone's half
  for (const u of META.uavs) {
    const own = new Set(u.cells.map((c) => c[0] + "," + c[1])); g.strokeStyle = u.color; g.beginPath();
    for (const [i, j] of u.cells) {
      const x = i * S, y = (N - 1 - j) * S;
      if (!own.has(i + "," + (j + 1))) { g.moveTo(x, y); g.lineTo(x + S, y); }
      if (!own.has(i + "," + (j - 1))) { g.moveTo(x, y + S); g.lineTo(x + S, y + S); }
      if (!own.has((i - 1) + "," + j)) { g.moveTo(x, y); g.lineTo(x, y + S); }
      if (!own.has((i + 1) + "," + j)) { g.moveTo(x + S, y); g.lineTo(x + S, y + S); }
    }
    g.stroke();
  }
  g.setLineDash([]); g.globalAlpha = 1;
  for (const [sid, t] of trails) {
    if (t.length < 2) continue;
    g.strokeStyle = colOf(sid); g.lineWidth = 3; g.lineJoin = g.lineCap = "round";
    const recent = Math.max(1, t.length - 60);
    g.globalAlpha = 0.22; g.beginPath(); for (let k = 0; k <= recent; k++) (k ? g.lineTo(t[k][0], t[k][1]) : g.moveTo(t[k][0], t[k][1])); g.stroke();
    g.globalAlpha = 0.9; g.beginPath(); for (let k = recent; k < t.length; k++) (k > recent ? g.lineTo(t[k][0], t[k][1]) : g.moveTo(t[k][0], t[k][1])); g.stroke();
    g.globalAlpha = 1;
  }
  for (let k = pings.length - 1; k >= 0; k--) {                  // detections: a ring that grows and fades where the drone saw smoke
    const pg = pings[k], age = (now - pg.born) / PING_MS;
    if (age >= 1) { pings.splice(k, 1); continue; }
    const cx = pg.i * S + S / 2, cy = (N - 1 - pg.j) * S + S / 2;
    g.strokeStyle = pg.ok ? `rgba(53,208,127,${1 - age})` : `rgba(244,86,74,${1 - age})`; g.lineWidth = 4;
    g.beginPath(); g.arc(cx, cy, S * (0.2 + 0.55 * age), 0, 7); g.stroke();
  }
  for (const [sid, a] of Object.entries(STATE.agents || {})) {   // diverting to check smoke: dashed line to that square
    if (!a.inv || a.stale || a.lat == null) continue;
    const [x, y] = toPx(a.lat, a.lon), cx = a.inv[0] * S + S / 2, cy = (N - 1 - a.inv[1]) * S + S / 2;
    g.strokeStyle = colOf(sid); g.lineWidth = 3; g.setLineDash([6, 6]); g.beginPath(); g.moveTo(x, y); g.lineTo(cx, cy); g.stroke(); g.setLineDash([]);
    g.strokeRect(a.inv[0] * S + 6, (N - 1 - a.inv[1]) * S + 6, S - 12, S - 12);
  }
  for (const [sid, a] of Object.entries(STATE.agents || {})) {
    const u = uavOf(sid); if (!u || a.lat == null || a.lon == null) continue;
    const [x, y] = toPx(a.lat, a.lon);
    drawUav(x, y, a.hdg, u.n, a.pm === "T" ? "on the fire" : a.inv ? "checking smoke" : "", u.color, a.stale);
  }
  if (w.wind_dir_deg != null) drawWind(w.wind_dir_deg);
}

function drawWind(deg) {                                         // v3: the fire's wind, arrow points where the fire is pushed
  const W = cv.width, cx = W - 64, cy = 64, r = 44, a = (deg * Math.PI) / 180, ux = Math.sin(a), uy = -Math.cos(a);
  g.save(); g.fillStyle = "rgba(0,0,0,.72)"; g.strokeStyle = "rgba(255,255,255,.5)"; g.lineWidth = 2;
  g.beginPath(); g.arc(cx, cy, r + 8, 0, 7); g.fill(); g.stroke();
  g.strokeStyle = "#7fd4ff"; g.fillStyle = "#7fd4ff"; g.lineWidth = 6; g.lineCap = "round";
  g.beginPath(); g.moveTo(cx - ux * r * 0.75, cy - uy * r * 0.75); g.lineTo(cx + ux * r * 0.45, cy + uy * r * 0.45); g.stroke();
  const tx = cx + ux * r * 0.85, ty = cy + uy * r * 0.85, px = -uy, py = ux;
  g.beginPath(); g.moveTo(tx, ty); g.lineTo(tx - ux * 22 + px * 13, ty - uy * 22 + py * 13); g.lineTo(tx - ux * 22 - px * 13, ty - uy * 22 - py * 13); g.closePath(); g.fill();
  g.fillStyle = "#fff"; g.font = "bold 14px sans-serif"; g.textAlign = "center"; g.fillText("WIND", cx, cy + r + 26);
  g.restore();
}

function tile(k, v, rec, hit) {
  return `<div class="stat${hit ? " hit" : ""}"><div class="k">${k}</div><div class="v">${v}</div><div class="r">${rec || "&nbsp;"}</div></div>`;
}

function render() {
  const s = STATE, w = s.world || {}, N = w.N || META.N, agents = s.agents || {}, R = META.recorded || {};
  for (const e of document.querySelectorAll(".v3k")) e.style.display = w.fuel ? "" : "none";   // fuel legend only for v3 flights
  const live = META.uavs.filter((u) => agents[u.sys] && !agents[u.sys].stale).length;
  const running = s.fog_connected && !s.ended && w.t > 0;
  el("livetag").className = "live" + (running ? "" : " off");
  el("conn").textContent = s.ended ? "flight over (" + s.ended + ")" : live + "/" + META.uavs.length + " drones reporting";
  el("conn").className = "badge " + (s.ended ? "badge-warn" : live === META.uavs.length ? "badge-ok" : "badge-bad");
  let st = "";
  if (!s.fog_connected && !s.ended) st = live ? "Waiting for the ground station…" : "Starting up: simulator booting, drones connecting (about 2 min).";
  else if (!(w.t > 0) && !s.ended) st = "Drones climbing to altitude; the clock and the fire start when both are up.";
  el("status").textContent = st;

  // Recorded benchmarks use the experiment's own endpoints: times capped at 10:00 (never reached = 10:00, a lower bound), coverage at 10:00.
  const rec = (v, f, cens) => (R.n ? "recorded avg " + (v == null ? "—" : f(v)) + (cens ? ` (${cens} of ${R.n} never: counted as ${mmss(R.cap_s)})` : "") : "");
  const L = s.live || {}, visitT = L.first_visit_t, detT = w.first_detection_t;
  const visitLabel = L.first_visit_of === "burning cell" ? "First drone over a burning square" : "First drone over the ignition square";
  let wrong = 0;
  for (const [i, j, p] of w.belief || []) if (p >= 0.5 && fireAt(w.fire, N, i, j) === 0) wrong++;
  const perc = META.perception;
  el("score").innerHTML = [
    tile("Mission clock", mmss(w.t) + `<span style="font-size:14px;color:var(--ink-dim)"> / ${mmss(META.duration_s)}</span>`, `scenario ${META.scenario}`),
    tile("First correct detection", perc ? secs(detT) : "no detector", perc ? rec(R.first_true_det_s, secs, R.first_true_det_censored) : "", detT != null),
    tile(visitLabel, secs(visitT), L.first_visit_of === "burning cell" ? "" : rec(R.ign_first_visit_s, secs, R.ign_first_visit_censored), visitT != null),
    tile("Fire covered", L.fire_total ? pctf(L.fire_seen / L.fire_total) : "—",
      (L.fire_total ? `${L.fire_seen} of ${L.fire_total} squares that caught fire were seen while burning` : "squares seen while burning")
      + (R.n && R.burning_ever_seen != null ? ` · recorded avg at ${mmss(R.cap_s || 600)}: ` + pctf(R.burning_ever_seen) : "")),
    tile("Detections right / wrong", perc ? `${w.det_true ?? 0} / <span style="color:${(w.det_false || 0) ? "var(--bad)" : "inherit"}">${w.det_false ?? 0}</span>` : "—",
      perc ? (R.n ? `recorded avg wrong by ${mmss(R.cap_s || 600)}: ` + (R.det_false == null ? "—" : Math.round(R.det_false)) : "") : ""),
    tile("Squares wrongly 'likely fire'", perc ? String(wrong) : "—", perc ? "map ≥ 50% on unburnt ground, now (no recorded comparison)" : ""),
  ].join("");
  el("recnote").textContent = R.n ? `One simulated demonstration flight${perc ? " (checkpoint seed 0)" : ""} next to recorded benchmarks: the mean of ${R.n} recorded flight${R.n > 1 ? "s" : ""} `
    + `of this setup in this scenario${R.n > 1 && perc ? " (3 checkpoint seeds)" : ""}, ${R.source}. A single flight can differ by a minute or more.` : "";

  const vis = bitmapToSet(w.vis, N);
  el("fleet").innerHTML = META.uavs.map((u) => {
    const a = agents[u.sys] || {}, own = u.cells.filter((c) => vis.has(c[0] + "," + c[1])).length;
    const spd = a.vx != null && a.vy != null ? Math.hypot(a.vx, a.vy).toFixed(1) : "—";
    const doing = s.ended ? "flight over" : a.lat == null ? "not connected yet" : a.pm === "T" && a.inv ? `staying on the fire, watching square (${a.inv[0]}, ${a.inv[1]})`
      : a.inv ? `checking smoke at square (${a.inv[0]}, ${a.inv[1]})` : "searching its half";
    return `<div class="uav${a.stale ? " stale" : ""}" title="MAVLink sysid ${u.sys}; last packet ${a.age_s != null ? a.age_s + " s ago" : "—"}">
      <span class="badge-n" style="background:${u.color}">${u.n}</span>
      <div class="name" style="color:${u.color}">${esc(u.label)}<small>${esc(u.region)}</small></div>
      <div class="nums"><b>${a.alt != null ? a.alt.toFixed(0) : "—"}</b> m · <b>${spd}</b> m/s · <b>${own}/${u.cells.length}</b> own squares seen</div>
      <div class="doing${a.inv ? " inv" : ""}">${esc(doing)}</div></div>`;
  }).join("");

  const all = [...seenDet.values()].sort((x, y) => y.t - x.t);
  el("detcount").textContent = perc ? `(${all.length} seen on this page)` : "";
  el("feed").innerHTML = !perc ? `<span class="dim">No detector in the patrol run.</span>`
    : all.length ? all.slice(0, 7).map((d) => `<div><span class="dim">${mmss(d.t)}</span><span class="${d.correct ? "ok" : "no"}">${d.correct ? "✓" : "✗"}</span>`
      + `<span style="color:${colOf(d.sys)}">UAV ${esc(d.sys)} · square (${d.i}, ${d.j})</span><span class="dim">${Number(d.conf).toFixed(2)}</span></div>`).join("")
    : `<span class="dim">None yet.</span>`;
}

function frame(now) { try { draw(now); } catch (e) { /* keep animating */ } requestAnimationFrame(frame); }

async function tick() {
  try {
    STATE = await (await fetch("/api/state", { cache: "no-store" })).json();
    ingest(STATE); render();
  } catch (e) { el("conn").textContent = "dashboard unreachable"; el("conn").className = "badge badge-bad"; }
}

(async () => {
  try { META = await (await fetch("/api/demo")).json(); } catch (e) { META = null; }
  if (!META || !META.uavs) { document.body.innerHTML = "<p style='padding:20px'>Start this page with <code>python3 demo_live.py</code> (it supplies the flight's metadata).</p>"; return; }
  el("arm").innerHTML = `<b>${esc(META.model)}</b> ${esc(META.model_sub)}` + (META.dedup ? ` · shared map · ${esc(META.dedup)}` : "")
    + (META.weights ? ` · <span title="detector threshold ${META.conf_threshold}">${esc(META.weights)}</span>` : "");
  el("truth").innerHTML = META.truth.map((t) => `<p><b>${esc(t[0])}</b> ${esc(t[1])}</p>`).join("");
  try {
    const h = await (await fetch("/api/trails", { cache: "no-store" })).json();
    for (const [sid, pts] of Object.entries(h)) trails.set(sid, pts.map((q) => toPx(q[1], q[2])));
  } catch (e) { /* trail starts now */ }
  setInterval(tick, 250); tick(); requestAnimationFrame(frame);
  const metaText = JSON.stringify(META);          // a new demo flight (new metadata: length, scenario, labels) reloads the page
  setInterval(async () => {
    try { const m = await (await fetch("/api/demo", { cache: "no-store" })).json(); if (m && m.uavs && JSON.stringify(m) !== metaText) location.reload(); }
    catch (e) { /* server restarting */ }
  }, 5000);
})();
