/* dashboard/static/multi.js: the four-UAV demonstration page. Reads /api/state (the same read-only feed as the main dashboard)
 * and /api/demo (static metadata written by demo_multi.py). Nothing here invents data: positions come from MAVLink via the agents'
 * POSE packets, coverage and fire from fog, trails are only the positions received so far, regions are the agents' configured partitions. */
const el = (id) => document.getElementById(id);
const cv = el("map"), g = cv.getContext("2d");
let META = null, STATE = null;
const trails = new Map();            // sys -> [[x, y], ...] in canvas px, only positions actually received
const lastSeen = new Map();          // sys -> last_t of the last sample stored
const MAXTRAIL = 4000;

function bitmapToSet(hex, N) {
  const out = new Set(); if (!hex) return out;
  let b; try { b = BigInt("0x" + hex); } catch (e) { return out; }
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if ((b >> BigInt(i * N + j)) & 1n) out.add(i + "," + j);
  return out;
}
const fireAt = (s, N, i, j) => { const c = s ? s.charCodeAt(i * N + j) : NaN; return isNaN(c) ? 0 : c - 48; };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function toPx(lat, lon, N) {   // same flat-earth projection as mission/geo.py; grid is centred on the origin, (0,0) = south-west
  const R = 6378137, d2r = Math.PI / 180, side = META.miles * 1609.344;
  const n = (lat - META.origin.lat) * d2r * R, e = (lon - META.origin.lon) * d2r * R * Math.cos(META.origin.lat * d2r);
  return [((e + side / 2) / side) * cv.width, cv.height - ((n + side / 2) / side) * cv.height];
}

function ingestTrails(state, N) {
  for (const [sid, a] of Object.entries(state.agents || {})) {
    if (a.lat == null || a.lon == null || a.stale) continue;
    if (lastSeen.get(sid) === a.last_t) continue;
    lastSeen.set(sid, a.last_t);
    const p = toPx(a.lat, a.lon, N), t = trails.get(sid) || [];
    const q = t[t.length - 1];
    if (!q || Math.hypot(q[0] - p[0], q[1] - p[1]) > 1.5) { t.push(p); if (t.length > MAXTRAIL) t.shift(); }
    trails.set(sid, t);
  }
}

// A moving UAV: glow, numbered marker, heading arrow and a label tag that travels with it (flipped to stay on the canvas).
function drawUav(x, y, hdg, num, name, sub, color, faded) {
  const W = cv.width;
  g.save(); g.globalAlpha = faded ? 0.4 : 1;
  if (hdg != null) {
    const a = (hdg * Math.PI) / 180, ux = Math.sin(a), uy = -Math.cos(a), px = -uy, py = ux;
    g.fillStyle = color; g.beginPath();
    g.moveTo(x + ux * 34, y + uy * 34); g.lineTo(x + ux * 16 + px * 9, y + uy * 16 + py * 9); g.lineTo(x + ux * 16 - px * 9, y + uy * 16 - py * 9); g.closePath(); g.fill();
  }
  g.shadowColor = color; g.shadowBlur = faded ? 0 : 22;
  g.fillStyle = color; g.strokeStyle = "#000"; g.lineWidth = 3;
  g.beginPath(); g.arc(x, y, 15, 0, 7); g.fill(); g.stroke(); g.shadowBlur = 0;
  g.fillStyle = "#000"; g.font = "bold 17px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(num), x, y + 1);
  g.font = "bold 18px sans-serif"; const w1 = g.measureText(name).width;
  g.font = "16px ui-monospace,monospace"; const w2 = sub ? g.measureText(sub).width : 0;
  const bw = w1 + (sub ? w2 + 14 : 0) + 18, bh = 30, right = x + 24 + bw < W - 4;
  const bx = right ? x + 24 : x - 24 - bw, by = Math.min(Math.max(y - bh - 12, 4), W - bh - 4);
  g.fillStyle = "rgba(0,0,0,.85)"; g.strokeStyle = color; g.lineWidth = 2;
  g.beginPath(); g.roundRect ? g.roundRect(bx, by, bw, bh, 6) : g.rect(bx, by, bw, bh); g.fill(); g.stroke();
  g.textAlign = "left"; g.fillStyle = color; g.font = "bold 18px sans-serif"; g.fillText(name, bx + 9, by + bh / 2 + 1);
  if (sub) { g.fillStyle = "#fff"; g.font = "16px ui-monospace,monospace"; g.fillText(sub, bx + 9 + w1 + 14, by + bh / 2 + 1); }
  g.restore();
}

function draw(state) {
  const w = state.world || {}, N = w.N || META.N, S = cv.width / N;
  g.fillStyle = "#000"; g.fillRect(0, 0, cv.width, cv.height);
  const vis = bitmapToSet(w.vis, N);
  for (const u of META.uavs) {                                       // region tint (faint)
    g.fillStyle = u.color + "12";
    for (const [i, j] of u.cells) g.fillRect(i * S, (N - 1 - j) * S, S, S);
  }
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const x = i * S, y = (N - 1 - j) * S;
    if (vis.has(i + "," + j)) { g.fillStyle = "rgba(255,255,255,0.13)"; g.fillRect(x, y, S, S); }
    const f = fireAt(w.fire, N, i, j);
    if (f === 1) { g.fillStyle = "rgba(255,87,34,0.88)"; g.fillRect(x, y, S, S); }
    else if (f === 2) { g.fillStyle = "rgba(110,62,40,0.8)"; g.fillRect(x, y, S, S); }
  }
  g.strokeStyle = "rgba(255,255,255,0.08)"; g.lineWidth = 1;
  for (let k = 0; k <= N; k++) { g.beginPath(); g.moveTo(k * S, 0); g.lineTo(k * S, cv.height); g.stroke(); g.beginPath(); g.moveTo(0, k * S); g.lineTo(cv.width, k * S); g.stroke(); }
  // region borders: each owned cell's outer edges in the drone's colour, thin and dashed so the UAVs stay the focus
  g.lineWidth = 2; g.setLineDash([8, 7]); g.globalAlpha = 0.55;
  for (const u of META.uavs) {
    const own = new Set(u.cells.map((c) => c[0] + "," + c[1]));
    g.strokeStyle = u.color; g.beginPath();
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
  const col = (sid) => (META.uavs.find((u) => String(u.sys) === String(sid)) || { color: "#fff" }).color;
  for (const [sid, t] of trails) {                                   // trajectories: recent part bright, older part faded
    if (t.length < 2) continue;
    g.strokeStyle = col(sid); g.lineWidth = 3; g.lineJoin = g.lineCap = "round";
    const recent = Math.max(1, t.length - 60);
    g.globalAlpha = 0.25; g.beginPath(); for (let k = 0; k <= recent; k++) (k ? g.lineTo(t[k][0], t[k][1]) : g.moveTo(t[k][0], t[k][1])); g.stroke();
    g.globalAlpha = 0.9; g.beginPath(); for (let k = recent; k < t.length; k++) (k > recent ? g.lineTo(t[k][0], t[k][1]) : g.moveTo(t[k][0], t[k][1])); g.stroke();
    g.globalAlpha = 1;
  }
  for (const [sid, a] of Object.entries(state.agents || {})) {       // the cell each UAV is flying to (its own claim), linked to the UAV
    if (!a.claim || a.stale) continue;
    const cx = a.claim[0] * S, cy = (N - 1 - a.claim[1]) * S;
    g.strokeStyle = col(sid); g.lineWidth = 3; g.strokeRect(cx + 5, cy + 5, S - 10, S - 10);
    if (a.lat != null && a.lon != null) {
      const [x, y] = toPx(a.lat, a.lon, N);
      g.setLineDash([4, 6]); g.lineWidth = 2; g.globalAlpha = 0.8; g.beginPath(); g.moveTo(x, y); g.lineTo(cx + S / 2, cy + S / 2); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
    }
  }
  for (const [sid, a] of Object.entries(state.agents || {})) {       // UAVs at their reported lat/lon
    if (a.lat == null || a.lon == null) continue;
    const u = META.uavs.find((q) => String(q.sys) === String(sid)); if (!u) continue;
    const [x, y] = toPx(a.lat, a.lon, N);
    const spd = a.vx != null && a.vy != null ? Math.hypot(a.vx, a.vy).toFixed(1) + " m/s" : "";
    drawUav(x, y, a.hdg, u.n, u.label, [a.alt != null ? a.alt.toFixed(0) + " m" : "", spd].filter(Boolean).join(" · "), u.color, a.stale);
  }
}

function render(state) {
  const w = state.world || {}, N = w.N || META.N, agents = state.agents || {};
  const vis = bitmapToSet(w.vis, N);
  const live = META.uavs.filter((u) => agents[u.sys] && !agents[u.sys].stale).length;
  const conn = el("conn");
  conn.textContent = state.ended ? "run ended: " + state.ended : (live === META.uavs.length ? "4/4 UAVs reporting" : live + "/" + META.uavs.length + " UAVs reporting");
  conn.className = "badge " + (live === META.uavs.length && !state.ended ? "badge-ok" : "badge-bad");
  const t = w.t != null ? w.t : null;
  el("stats").innerHTML = [
    ["Sim time", t == null ? "—" : Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0")],
    ["Coverage", w.visited_frac != null ? (100 * w.visited_frac).toFixed(0) + "%" : "—"],
    ["Fire: burning / burnt", (w.burning_cnt ?? "—") + " / " + (w.burnt_cnt ?? "—")],
  ].map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  let st = "";
  if (!state.fog_connected && !state.ended) st = live ? "Waiting for the ground station…" : "Starting up: SITL is booting and the UAVs are connecting (about 2 min).";
  else if (t !== null && t < 1 && !state.ended && w.burning_cnt === 0) st = "Waiting for all four UAVs to reach altitude; then the clock and the fire start.";
  el("status").className = "status" + (st ? " bad" : ""); el("status").textContent = st;
  el("fleet").innerHTML = META.uavs.map((u) => {
    const a = agents[u.sys] || {}, own = u.cells.filter((c) => vis.has(c[0] + "," + c[1])).length;
    const spd = a.vx != null && a.vy != null ? Math.hypot(a.vx, a.vy).toFixed(1) : "—";
    const where = a.lat != null ? "SITL position " + a.lat.toFixed(5) + ", " + a.lon.toFixed(5) : "not yet connected";
    return `<div class="uav${a.stale ? " stale" : ""}" title="${esc(where)} · MAVLink sysid ${u.sys} · last packet ${a.age_s != null ? a.age_s + " s ago" : "—"}">
      <span class="badge-n" style="background:${u.color}">${u.n}</span>
      <div class="name" style="color:${u.color}">${esc(u.label)}<small>${esc(u.region)}</small></div>
      <div class="nums"><div><b>${a.alt != null ? a.alt.toFixed(0) : "—"}</b><span>m alt</span></div><div><b>${spd}</b><span>m/s</span></div><div><b>${own}/${u.cells.length}</b><span>region</span></div></div>
      <div class="kv">${a.lat != null ? "mode " + esc(a.mode ?? "—") : "not yet connected"}</div></div>`;
  }).join("");
  const dets = state.detections || [];
  el("dets").innerHTML = dets.length
    ? "<b>Reported by the running system:</b><br>" + dets.slice(-8).reverse().map((d) => `UAV ${esc(d.sys)} · cell (${d.i},${d.j}) · ${esc(d.cls)} ${Number(d.conf).toFixed(2)}`).join("<br>")
    : (META.perception ? "None received yet." : "Detector <b>off</b> in this demo, so none are shown.");
  el("truth").innerHTML = META.truth.map((t) => `<p><b>${esc(t[0])}</b> ${esc(t[1])}</p>`).join("");
}

async function tick() {
  try {
    STATE = await (await fetch("/api/state", { cache: "no-store" })).json();
    ingestTrails(STATE, (STATE.world && STATE.world.N) || META.N);
    draw(STATE); render(STATE);
  } catch (e) { el("conn").textContent = "dashboard unreachable"; el("conn").className = "badge badge-bad"; }
}
(async () => {
  try { META = await (await fetch("/api/demo")).json(); } catch (e) { META = null; }
  if (!META || !META.uavs) { document.body.innerHTML = "<p style='padding:20px'>This page needs <code>python3 demo_multi.py</code> (the launcher supplies the demo metadata).</p>"; return; }
  try {                                // history so far (positions the dashboard has actually received), for a page opened mid-run
    const h = await (await fetch("/api/trails", { cache: "no-store" })).json();
    for (const [sid, pts] of Object.entries(h)) trails.set(sid, pts.map((q) => toPx(q[1], q[2])));
  } catch (e) { /* no history: the trail simply starts now */ }
  if (META.banner) { el("banner").title = META.banner.join(" "); el("caveat").textContent = META.banner[1] + " Fire is simulated; no performance claim."; }
  setInterval(tick, 250); tick();
})();
