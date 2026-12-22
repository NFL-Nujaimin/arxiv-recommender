"use strict";

const map = { data: null, loading: null, sel: null, px: null, py: null, grid: null, colors: new Map() };
const CELL = 10;

function topicColor(t, alpha = 1) {
  const key = `${t}|${alpha}`;
  if (!map.colors.has(key)) {
    map.colors.set(key, t < 0 ? `hsla(0,0%,60%,${alpha})` : `hsla(${(t * 137.508) % 360},65%,55%,${alpha})`);
  }
  return map.colors.get(key);
}

function normalisePoints(p) {
  if (Array.isArray(p)) return p;
  const cols = Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Array.isArray(v) ? v : Object.values(v)]));
  const keys = Object.keys(cols);
  const n = cols[keys[0]].length;
  return Array.from({ length: n }, (_, i) => Object.fromEntries(keys.map((k) => [k, cols[k][i]])));
}

const shortLabel = (t) => (t?.label || "").split(", ").slice(0, 2).join(", ");

window.initMap = async function () {
  if (!map.loading) {
    map.loading = (async () => {
      $("#map-status").textContent = "Loading 50,000 papers…";
      map.data = await getJSON("map.json");
      map.data.points = normalisePoints(map.data.points);
      map.topicById = new Map(map.data.topics.map((t) => [t.id, t]));
      buildControls();
      setupCanvas();
      $("#map-status").textContent = "";
    })().catch((err) => {
      $("#map-status").textContent = `Could not load the map (${err.message}).`;
      map.loading = null;
    });
  }
  await map.loading;
  draw();
};

function buildControls() {
  const topics = map.data.topics;
  $("#map-topic").innerHTML = `<option value="">All topics</option>` +
    [...topics].sort((a, b) => a.label.localeCompare(b.label))
      .map((t) => `<option value="${t.id}">${esc(t.label)}</option>`).join("");
  $("#map-topic").addEventListener("change", (e) => select(e.target.value === "" ? null : Number(e.target.value)));

  const withGrowth = topics.filter((t) => typeof t.growth_pp_per_year === "number");
  const up = [...withGrowth].sort((a, b) => b.growth_pp_per_year - a.growth_pp_per_year).slice(0, 8);
  const down = [...withGrowth].sort((a, b) => a.growth_pp_per_year - b.growth_pp_per_year).slice(0, 8);
  const item = (t) => `<li><button class="topic-btn" data-topic="${t.id}">
      <span class="dot" style="background:${topicColor(t.id)}"></span>
      <span>${esc(t.label)} <span class="muted">${t.growth_pp_per_year > 0 ? "+" : ""}${t.growth_pp_per_year.toFixed(2)} pp/yr</span></span>
    </button></li>`;
  $("#map-legend").innerHTML =
    `<div><h3>Fastest rising topics (share of papers, 2021-2025)</h3><ul>${up.map(item).join("")}</ul></div>
     <div><h3>Fastest falling topics</h3><ul>${down.map(item).join("")}</ul></div>`;
  $("#map-legend").addEventListener("click", (e) => {
    const b = e.target.closest("[data-topic]");
    if (b) select(Number(b.dataset.topic));
  });
}

function select(topic) {
  map.sel = topic;
  $("#map-topic").value = topic === null ? "" : String(topic);
  const t = map.topicById.get(topic);
  if (t) {
    const kw = Array.isArray(t.keywords) ? t.keywords.slice(0, 8).join(", ") : (t.keywords || "");
    const growth = typeof t.growth_pp_per_year === "number"
      ? ` · ${t.growth_pp_per_year > 0 ? "+" : ""}${t.growth_pp_per_year.toFixed(2)} pp/yr` : "";
    $("#map-topic-info").innerHTML =
      `${Number(t.papers || 0).toLocaleString()} papers${growth} ${sparkline(t.trend)} · keywords: ${esc(kw)}`;
  } else {
    $("#map-topic-info").textContent = "";
  }
  draw();
}

function sparkline(trend) {
  if (!trend || typeof trend !== "object") return "";
  const pts = Object.entries(trend).map(([y, v]) => [Number(y), Number(v)])
    .filter(([y, v]) => Number.isFinite(y) && Number.isFinite(v) && y >= 2000).sort((a, b) => a[0] - b[0]);
  if (pts.length < 2) return "";
  const W = 120, H = 24;
  const [ya, yb] = [pts[0][0], pts[pts.length - 1][0]];
  const vmax = Math.max(...pts.map((p) => p[1])) || 1;
  const xy = pts.map(([y, v]) => `${((y - ya) / (yb - ya || 1) * W).toFixed(1)},${(H - 2 - v / vmax * (H - 4)).toFixed(1)}`);
  return `<svg class="spark" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-label="share of papers per year, ${ya}-${yb}">
    <polyline points="${xy.join(" ")}" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>
    <span class="muted">${ya}-${yb}</span>`;
}

function draw() {
  if (!map.data) return;
  const cv = $("#map-canvas");
  const w = cv.parentElement.clientWidth;
  if (!w) return;
  const h = Math.round(Math.min(720, Math.max(420, w * 0.75)));
  const dpr = window.devicePixelRatio || 1;
  cv.style.width = `${w}px`;
  cv.style.height = `${h}px`;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pts = map.data.points;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of pts) {
    if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x;
    if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y;
  }
  const pad = 16;
  const s = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0));
  const ox = (w - s * (x1 - x0)) / 2;
  const oy = (h - s * (y1 - y0)) / 2;
  map.px = new Float32Array(pts.length);
  map.py = new Float32Array(pts.length);
  map.grid = new Map();
  const centre = new Map();

  const sel = map.sel;
  pts.forEach((p, i) => {
    const X = ox + (p.x - x0) * s;
    const Y = oy + (y1 - p.y) * s;
    map.px[i] = X;
    map.py[i] = Y;
    const key = Math.floor(X / CELL) + Math.floor(Y / CELL) * 100000;
    if (!map.grid.has(key)) map.grid.set(key, []);
    map.grid.get(key).push(i);
    const c = centre.get(p.topic) || [0, 0, 0];
    c[0] += X; c[1] += Y; c[2] += 1;
    centre.set(p.topic, c);
    if (sel !== null && p.topic === sel) return;
    ctx.fillStyle = topicColor(p.topic, sel === null ? 0.55 : 0.07);
    ctx.fillRect(X - 1, Y - 1, 2, 2);
  });
  if (sel !== null) {
    ctx.fillStyle = topicColor(sel, 0.95);
    pts.forEach((p, i) => { if (p.topic === sel) ctx.fillRect(map.px[i] - 1.5, map.py[i] - 1.5, 3, 3); });
  }

  const css = getComputedStyle(document.documentElement);
  const labelTopics = sel !== null ? [sel]
    : [...centre.entries()].filter(([t]) => t >= 0).sort((a, b) => b[1][2] - a[1][2]).slice(0, 20).map(([t]) => t);
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.lineWidth = 3;
  ctx.strokeStyle = css.getPropertyValue("--panel").trim() || "#fff";
  ctx.fillStyle = css.getPropertyValue("--text").trim() || "#000";
  const W = ctx.canvas.clientWidth;
  const placed = [];
  for (const t of labelTopics) {
    const c = centre.get(t);
    if (!c) continue;
    const text = shortLabel(map.topicById.get(t));
    const tw = ctx.measureText(text).width;
    const x = Math.min(Math.max(c[0] / c[2], tw / 2 + 4), W - tw / 2 - 4);
    const y = c[1] / c[2];
    const box = [x - tw / 2 - 3, y - 10, x + tw / 2 + 3, y + 5];
    if (placed.some((b) => b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3])) continue;
    placed.push(box);
    ctx.strokeText(text, x, y);
    ctx.fillText(text, x, y);
  }
}

function nearest(X, Y) {
  let best = -1, bestD = 36;
  const cx = Math.floor(X / CELL), cy = Math.floor(Y / CELL);
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (const i of map.grid.get(cx + dx + (cy + dy) * 100000) || []) {
        if (map.sel !== null && map.data.points[i].topic !== map.sel) continue;
        const d = (map.px[i] - X) ** 2 + (map.py[i] - Y) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
    }
  }
  return best;
}

function setupCanvas() {
  const cv = $("#map-canvas");
  const tip = $("#map-tip");
  let hover = -1;
  cv.addEventListener("mousemove", (e) => {
    if (!map.grid) return;
    hover = nearest(e.offsetX, e.offsetY);
    if (hover < 0) { tip.hidden = true; cv.style.cursor = "crosshair"; return; }
    const p = map.data.points[hover];
    tip.innerHTML = `<b>${esc(p.title)}</b><br><span class="muted">${esc(p.year)} · ${esc(shortLabel(map.topicById.get(p.topic)))}</span>`;
    tip.hidden = false;
    const left = Math.min(e.offsetX + 14, cv.clientWidth - tip.offsetWidth - 8);
    const top = Math.min(e.offsetY + 14, cv.clientHeight - tip.offsetHeight - 8);
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
    cv.style.cursor = "pointer";
  });
  cv.addEventListener("mouseleave", () => { tip.hidden = true; hover = -1; });
  cv.addEventListener("click", () => {
    if (hover >= 0) window.open(`https://arxiv.org/abs/${map.data.points[hover].id}`, "_blank", "noopener");
  });
  let timer;
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(draw, 150); });
}
