"use strict";
/* label-text front end: vanilla JS on a canvas, no build step, works offline. */

const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("canvas-wrap");
const el = {
  chartId: document.getElementById("chart-id"),
  position: document.getElementById("position"),
  statusLine: document.getElementById("status-line"),
  progress: document.getElementById("progress"),
  median: document.getElementById("median"),
  seconds: document.getElementById("seconds"),
  boxText: document.getElementById("box-text"),
  warnings: document.getElementById("warnings"),
  context: document.getElementById("context"),
  overlay: document.getElementById("overlay"),
  overlayContent: document.getElementById("overlay-content"),
};

const ANGLE_PRESETS = [0, 45, -45, 90, -90]; // keys 1..5
const ORIGIN_COLORS = { ocr: "#ff9800", benetech: "#42a5f5", manual: "#66bb6a" };
const SELECTED_COLOR = "#ffee58";
const IGNORE_COLOR = "#9e9e9e";
const HANDLE_R = 6;

const S = {
  queue: null,
  progress: null,
  resumeIndex: 0,
  guidelineVersion: 1,
  index: 0,
  entry: null,
  img: new Image(),
  imgW: 0,
  imgH: 0,
  boxes: [],
  selected: new Set(),
  primary: null, // last clicked box index
  status: "todo",
  secondsSpent: 0,
  // view transform: screen = image * scale + (tx, ty)
  scale: 1,
  tx: 0,
  ty: 0,
  smooth: false, // pixelated by default
  showBoxes: true,
  showText: true,
  loupe: false,
  anglePreset: 0,
  drawArmed: false,
  drag: null, // {kind: 'draw'|'pan'|'move'|'handle'|'rotate', ...}
  cursor: [0, 0], // image coords of the last mouse position
  mouse: [0, 0], // canvas coords
  undoStack: [],
  redoStack: [],
  saveTimer: null,
  lastAction: Date.now(),
  editingText: false,
};

// ---------------------------------------------------------------- api

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).error || detail; } catch (e) { /* keep */ }
    throw new Error(`${path}: ${detail}`);
  }
  return res.json();
}

async function loadQueue() {
  const data = await api("/api/queue");
  S.queue = data.charts;
  S.progress = data.progress;
  S.resumeIndex = data.resume_index;
  S.guidelineVersion = data.guideline_version;
  S.index = Math.min(S.resumeIndex, Math.max(S.queue.length - 1, 0));
  await loadChart(S.index);
}

async function loadChart(i) {
  if (i < 0 || i >= S.queue.length) return;
  saveNow(); // autosave on every navigation
  S.index = i;
  const data = await api(`/api/chart?index=${i}`);
  S.entry = data.entry;
  S.imgW = data.width;
  S.imgH = data.height;
  S.boxes = data.boxes.map((b) => JSON.parse(JSON.stringify(b)));
  S.status = data.status;
  S.secondsSpent = data.seconds_spent || 0;
  S.selected = new Set();
  S.primary = null;
  S.undoStack = [];
  S.redoStack = [];
  S.drag = null;
  S.drawArmed = false;
  const img = new Image();
  img.src = `/api/image?index=${i}`;
  await img.decode();
  S.img = img;
  fitView();
  prefetch(i + 1);
  updatePanel();
  render();
}

function prefetch(i) {
  if (i < S.queue.length) {
    const pre = new Image();
    pre.src = `/api/image?index=${i}`;
  }
}

function chartPayload(status) {
  return {
    chart_id: S.entry.chart_id,
    image: S.entry.image,
    width: S.imgW,
    height: S.imgH,
    status: status || S.status,
    guideline_version: S.guidelineVersion,
    seconds_spent: Math.round(S.secondsSpent * 10) / 10,
    updated: new Date().toISOString(),
    boxes: S.boxes,
  };
}

function saveNow() {
  if (!S.entry) return;
  if (S.saveTimer) { clearTimeout(S.saveTimer); S.saveTimer = null; }
  api("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(chartPayload()),
  }).catch((err) => console.error(err));
}

function scheduleAutosave() {
  if (S.saveTimer) clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(saveNow, 500); // autosave 500 ms after the last change
}

// ---------------------------------------------------------------- geometry
// A box is {points: [[x,y]x4], text, ignore, origin, edited}; points run clockwise
// from the top-left of the text in reading direction (TL, TR, BR, BL).

function boxAxes(b) {
  const p = b.points;
  const dx = p[1][0] - p[0][0], dy = p[1][1] - p[0][1];
  const w = Math.hypot(dx, dy);
  const ex = p[3][0] - p[0][0], ey = p[3][1] - p[0][1];
  const h = Math.hypot(ex, ey);
  const u = w > 0 ? [dx / w, dy / w] : [1, 0];
  const v = h > 0 ? [ex / h, ey / h] : [-u[1], u[0]];
  const c = [
    (p[0][0] + p[1][0] + p[2][0] + p[3][0]) / 4,
    (p[0][1] + p[1][1] + p[2][1] + p[3][1]) / 4,
  ];
  return { u, v, w, h, c };
}

function pointsFrom(c, u, v, w, h) {
  const hw = w / 2, hh = h / 2;
  return [
    [c[0] - u[0] * hw - v[0] * hh, c[1] - u[1] * hw - v[1] * hh],
    [c[0] + u[0] * hw - v[0] * hh, c[1] + u[1] * hw - v[1] * hh],
    [c[0] + u[0] * hw + v[0] * hh, c[1] + u[1] * hw + v[1] * hh],
    [c[0] - u[0] * hw + v[0] * hh, c[1] - u[1] * hw + v[1] * hh],
  ];
}

function setBoxAngle(b, deg) {
  const { c, w, h } = boxAxes(b);
  const rad = (deg * Math.PI) / 180;
  b.points = pointsFrom(c, [Math.cos(rad), Math.sin(rad)], [-Math.sin(rad), Math.cos(rad)], w, h);
}

function boxAngle(b) {
  const { u } = boxAxes(b);
  return (Math.atan2(u[1], u[0]) * 180) / Math.PI;
}

function localOf(b, p) {
  const { u, v, c } = boxAxes(b);
  const dx = p[0] - c[0], dy = p[1] - c[1];
  return { t: dx * u[0] + dy * u[1], s: dx * v[0] + dy * v[1] };
}

function imageOfLocal(b, t, s) {
  const { u, v, c } = boxAxes(b);
  return [c[0] + t * u[0] + s * v[0], c[1] + t * u[1] + s * v[1]];
}

function boxContains(b, p) {
  const { t, s } = localOf(b, p);
  const { w, h } = boxAxes(b);
  return Math.abs(t) <= w / 2 + 2 / S.scale && Math.abs(s) <= h / 2 + 2 / S.scale;
}

function moveBox(b, dx, dy) {
  b.points = b.points.map((p) => [p[0] + dx, p[1] + dy]);
}

function readingOrder() {
  return S.boxes
    .map((b, i) => ({ i, c: boxAxes(b).c }))
    .sort((a, b) => a.c[1] - b.c[1] || a.c[0] - b.c[0])
    .map((x) => x.i);
}

function quadArea(points) {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const p = points[i], q = points[(i + 1) % 4];
    sum += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(sum) / 2;
}

function clipQuad(subject, clip) {
  // Sutherland-Hodgman; both quads convex, clip oriented like our boxes (shoelace > 0).
  let output = subject;
  for (let i = 0; i < 4; i++) {
    const a = clip[i], b = clip[(i + 1) % 4];
    const input = output;
    output = [];
    for (let j = 0; j < input.length; j++) {
      const p = input[j], q = input[(j + 1) % input.length];
      const side = (p, r) => (b[0] - a[0]) * (r[1] - a[1]) - (b[1] - a[1]) * (r[0] - a[0]);
      const sp = side(a, p), sq = side(a, q);
      if (sp >= 0) output.push(p);
      if ((sp >= 0) !== (sq >= 0)) {
        const t = sp / (sp - sq);
        output.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    }
    if (!output.length) break;
  }
  return output;
}

function quadIntersectionArea(a, b) {
  const clipped = clipQuad(a, b);
  if (clipped.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < clipped.length; i++) {
    const p = clipped[i], q = clipped[(i + 1) % clipped.length];
    sum += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(sum) / 2;
}

// ---------------------------------------------------------------- view

function resizeCanvas() {
  const rect = wrap.getBoundingClientRect();
  canvas.width = Math.max(rect.width, 50);
  canvas.height = Math.max(rect.height, 50);
  render();
}

function fitView() {
  const cw = canvas.width, ch = canvas.height;
  const fit = Math.min(cw / S.imgW, ch / S.imgH);
  // integer scale factor where possible
  S.scale = fit >= 1 ? Math.max(1, Math.floor(fit)) : fit;
  S.tx = (cw - S.imgW * S.scale) / 2;
  S.ty = (ch - S.imgH * S.scale) / 2;
}

function toImage(mx, my) {
  const rect = canvas.getBoundingClientRect();
  const px = mx - rect.left, py = my - rect.top;
  return [(px - S.tx) / S.scale, (py - S.ty) / S.scale];
}

function toScreen(ix, iy) {
  const rect = canvas.getBoundingClientRect();
  return [ix * S.scale + S.tx + rect.left, iy * S.scale + S.ty + rect.top];
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = S.smooth;
  ctx.drawImage(S.img, S.tx, S.ty, S.imgW * S.scale, S.imgH * S.scale);
  if (S.showBoxes) {
    S.boxes.forEach((b, i) => drawBox(b, i));
    if (S.drag && S.drag.kind === "draw" && S.drag.current) drawRubber(S.drag.start, S.drag.current);
  }
  if (S.loupe && S.mouse) drawLoupe();
}

function boxColor(b, i) {
  if (b.ignore) return IGNORE_COLOR;
  if (S.selected.has(i)) return SELECTED_COLOR;
  return ORIGIN_COLORS[b.origin] || "#e8eaed";
}

function drawBox(b, i) {
  const pts = b.points.map((p) => toScreen(p[0], p[1]));
  const selected = S.selected.has(i);
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let k = 1; k < 4; k++) ctx.lineTo(pts[k][0], pts[k][1]);
  ctx.closePath();
  if (b.ignore) {
    ctx.fillStyle = "rgba(158,158,158,0.25)";
    ctx.fill();
  }
  ctx.strokeStyle = boxColor(b, i);
  ctx.lineWidth = selected ? 2.5 : 1.5;
  ctx.setLineDash(b.edited && !selected ? [5, 3] : []);
  ctx.stroke();
  ctx.setLineDash([]);
  if (S.showText && b.text) {
    const top = pts[0];
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillStyle = boxColor(b, i);
    ctx.fillText(b.ignore ? "###" : b.text, top[0], top[1] - 4);
  }
  if (selected) drawHandles(pts);
  ctx.restore();
}

function drawHandles(pts) {
  const mids = [
    [(pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2],
    [(pts[1][0] + pts[2][0]) / 2, (pts[1][1] + pts[2][1]) / 2],
    [(pts[2][0] + pts[3][0]) / 2, (pts[2][1] + pts[3][1]) / 2],
    [(pts[3][0] + pts[0][0]) / 2, (pts[3][1] + pts[0][1]) / 2],
  ];
  const all = [...pts, ...mids];
  ctx.fillStyle = "#fff";
  ctx.strokeStyle = "#000";
  for (const p of all) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], HANDLE_R / 2 + 1.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

function drawRubber(a, b) {
  const u = angleVector(S.anglePreset);
  const v = [-u[1], u[0]];
  const d = [b[0] - a[0], b[1] - a[1]];
  const w = Math.abs(d[0] * u[0] + d[1] * u[1]);
  const h = Math.abs(d[0] * v[0] + d[1] * v[1]);
  // centre of the dragged rectangle
  const cc = [a[0] + d[0] / 2, a[1] + d[1] / 2];
  const pts = pointsFrom(cc, u, v, Math.max(w, 2), Math.max(h, 2)).map((p) => toScreen(p[0], p[1]));
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let k = 1; k < 4; k++) ctx.lineTo(pts[k][0], pts[k][1]);
  ctx.closePath();
  ctx.strokeStyle = ORIGIN_COLORS.manual;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.stroke();
  ctx.restore();
}

function angleVector(deg) {
  const rad = (deg * Math.PI) / 180;
  return [Math.cos(rad), Math.sin(rad)];
}

function drawLoupe() {
  const L = 140;
  const rect = canvas.getBoundingClientRect();
  const mx = S.mouse[0] - rect.left, my = S.mouse[1] - rect.top;
  const [ix, iy] = [(mx - S.tx) / S.scale, (my - S.ty) / S.scale];
  const sw = L / (4 * S.scale), sh = L / (4 * S.scale);
  let dx = mx + 18, dy = my + 18;
  if (dx + L > canvas.width) dx = mx - L - 18;
  if (dy + L > canvas.height) dy = my - L - 18;
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(S.img, ix - sw / 2, iy - sh / 2, sw, sh, dx, dy, L, L);
  ctx.strokeStyle = "#8ab4f8";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(dx, dy, L, L);
  ctx.beginPath();
  ctx.moveTo(mx, my);
  ctx.lineTo(dx + L / 2, dy + L / 2);
  ctx.strokeStyle = "rgba(138,180,248,0.6)";
  ctx.stroke();
  ctx.restore();
}

// ---------------------------------------------------------------- editing

function pushUndo() {
  S.undoStack.push(JSON.stringify({ boxes: S.boxes, status: S.status }));
  S.redoStack = [];
}

function undo() {
  if (!S.undoStack.length) return;
  S.redoStack.push(JSON.stringify({ boxes: S.boxes, status: S.status }));
  const prev = JSON.parse(S.undoStack.pop());
  S.boxes = prev.boxes;
  S.status = prev.status;
  S.selected = new Set();
  S.primary = null;
  changed();
}

function redo() {
  if (!S.redoStack.length) return;
  S.undoStack.push(JSON.stringify({ boxes: S.boxes, status: S.status }));
  const next = JSON.parse(S.redoStack.pop());
  S.boxes = next.boxes;
  S.status = next.status;
  S.selected = new Set();
  S.primary = null;
  changed();
}

function changed() {
  scheduleAutosave();
  updatePanel();
  render();
}

function primarySelected() {
  if (S.primary != null && S.selected.has(S.primary)) return S.primary;
  const list = [...S.selected];
  return list.length ? list[list.length - 1] : null;
}

function selectOnly(i) {
  S.selected = new Set([i]);
  S.primary = i;
  updatePanel();
  render();
}

function selectNext(dir) {
  const order = readingOrder();
  if (!order.length) return;
  const cur = primarySelected();
  let pos = cur == null ? (dir > 0 ? -1 : 0) : order.indexOf(cur);
  pos = (pos + dir + order.length) % order.length;
  selectOnly(order[pos]);
}

function hitBox(p) {
  // topmost (last drawn) first
  for (let i = S.boxes.length - 1; i >= 0; i--) {
    if (boxContains(S.boxes[i], p)) return i;
  }
  return null;
}

function handleAt(p) {
  // returns {box, dt, ds} for the selected box handles, or null
  const i = primarySelected();
  if (i == null) return null;
  const b = S.boxes[i];
  const { c, w, h, u, v } = boxAxes(b);
  const local = localOf(b, p);
  const handles = [];
  for (const dt of [-1, 0, 1]) {
    for (const ds of [-1, 0, 1]) {
      if (dt === 0 && ds === 0) continue;
      handles.push({ dt, ds, pos: [c[0] + (dt * w / 2) * u[0] + (ds * h / 2) * v[0], c[1] + (dt * w / 2) * u[1] + (ds * h / 2) * v[1]] });
    }
  }
  const tol = HANDLE_R / S.scale;
  for (const hd of handles) {
    if (Math.hypot(p[0] - hd.pos[0], p[1] - hd.pos[1]) <= tol) return { box: i, dt: hd.dt, ds: hd.ds };
  }
  return null;
}

function drawNewBox(a, b) {
  const u = angleVector(S.anglePreset);
  const v = [-u[1], u[0]];
  const d = [b[0] - a[0], b[1] - a[1]];
  const t = d[0] * u[0] + d[1] * u[1];
  const s = d[0] * v[0] + d[1] * v[1];
  const w = Math.max(Math.abs(t), 3);
  const h = Math.max(Math.abs(s), 3);
  const c = [a[0] + (t / 2) * u[0] + (s / 2) * v[0], a[1] + (t / 2) * u[1] + (s / 2) * v[1]];
  return {
    points: pointsFrom(c, u, v, w, h),
    text: "",
    ignore: false,
    origin: "manual",
    edited: true,
  };
}

function splitSelected() {
  const i = primarySelected();
  if (i == null) return;
  const b = S.boxes[i];
  const { u, v, w, h, c } = boxAxes(b);
  const { t } = localOf(b, S.cursor);
  const cut = Math.max(-w / 2 + 1, Math.min(w / 2 - 1, t));
  const frac = (cut + w / 2) / w;
  const text = b.text || "";
  let best = -1, bestD = Infinity;
  for (let k = 0; k < text.length; k++) {
    if (text[k] === " ") {
      const d = Math.abs(k / Math.max(text.length, 1) - frac);
      if (d < bestD) { bestD = d; best = k; }
    }
  }
  let t1, t2;
  if (best >= 0) { t1 = text.slice(0, best); t2 = text.slice(best + 1); }
  else {
    const n = Math.max(1, Math.round(frac * text.length));
    t1 = text.slice(0, n);
    t2 = text.slice(n);
  }
  const w1 = cut + w / 2, w2 = w / 2 - cut;
  const c1 = [c[0] + ((cut - w / 2) / 2) * u[0], c[1] + ((cut - w / 2) / 2) * u[1]];
  const c2 = [c[0] + ((w / 2 + cut) / 2) * u[0], c[1] + ((w / 2 + cut) / 2) * u[1]];
  const mk = (cc, ww, txt) => ({
    points: pointsFrom(cc, u, v, ww, h),
    text: txt,
    ignore: b.ignore,
    origin: b.origin,
    edited: true,
  });
  pushUndo();
  S.boxes.splice(i, 1, mk(c1, w1, t1), mk(c2, w2, t2));
  S.selected = new Set([i, i + 1]);
  S.primary = i;
  changed();
}

function mergeSelected() {
  const idxs = readingOrder().filter((i) => S.selected.has(i));
  if (idxs.length < 2) return;
  const first = S.boxes[idxs[0]];
  const { u, v } = boxAxes(first);
  let t0 = Infinity, t1 = -Infinity, s0 = Infinity, s1 = -Infinity;
  for (const i of idxs) {
    for (const p of S.boxes[i].points) {
      const t = p[0] * u[0] + p[1] * u[1];
      const s = p[0] * v[0] + p[1] * v[1];
      t0 = Math.min(t0, t); t1 = Math.max(t1, t);
      s0 = Math.min(s0, s); s1 = Math.max(s1, s);
    }
  }
  const c = [((t0 + t1) / 2) * u[0] + ((s0 + s1) / 2) * v[0], ((t0 + t1) / 2) * u[1] + ((s0 + s1) / 2) * v[1]];
  const merged = {
    points: pointsFrom(c, u, v, t1 - t0, s1 - s0),
    text: idxs.map((i) => S.boxes[i].text).filter((t) => t).join(" "),
    ignore: idxs.every((i) => S.boxes[i].ignore),
    origin: first.origin,
    edited: true,
  };
  pushUndo();
  const keep = idxs.filter((i) => S.selected.has(i));
  S.boxes = S.boxes.filter((_, i) => !S.selected.has(i));
  S.boxes.push(merged);
  S.selected = new Set([S.boxes.length - 1]);
  S.primary = S.boxes.length - 1;
  changed();
}

async function tighten(indices) {
  pushUndo();
  for (const i of indices) {
    try {
      const res = await api("/api/tighten", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index: S.index, points: S.boxes[i].points }),
      });
      S.boxes[i].points = res.points;
      S.boxes[i].edited = true;
    } catch (err) {
      console.error(err);
    }
  }
  changed();
}

// ---------------------------------------------------------------- warnings

function computeWarnings() {
  const out = [];
  S.boxes.forEach((b, i) => {
    const { w, h } = boxAxes(b);
    if (Math.min(w, h) < 4) out.push(`box ${i + 1}: shorter than 4 px`);
    if (!b.ignore && !String(b.text).trim()) out.push(`box ${i + 1}: empty text and not ignored`);
  });
  for (let i = 0; i < S.boxes.length; i++) {
    for (let j = i + 1; j < S.boxes.length; j++) {
      const inter = quadIntersectionArea(S.boxes[i].points, S.boxes[j].points);
      const smaller = Math.min(quadArea(S.boxes[i].points), quadArea(S.boxes[j].points));
      if (smaller > 0 && inter / smaller > 0.3) {
        out.push(`boxes ${i + 1} and ${j + 1}: overlap by more than 30% of the smaller one`);
      }
    }
  }
  if (S.entry && S.entry.source === "benetech") {
    const untouched = S.boxes.filter((b) => b.origin === "ocr" && !b.edited).length;
    if (untouched) out.push(`${untouched} OCR suggestion(s) still untouched`);
  }
  return out;
}

// ---------------------------------------------------------------- panel

function updatePanel() {
  el.chartId.textContent = S.entry ? S.entry.chart_id : "";
  el.position.textContent = `chart ${S.index + 1} / ${S.queue.length}`;
  el.statusLine.textContent = `status: ${S.status}`;
  el.statusLine.className = S.status;
  if (S.progress) {
    const parts = Object.entries(S.progress).map(([src, st]) => {
      const med = st.median_seconds == null ? "–" : `${st.median_seconds.toFixed(0)}s`;
      return `${src}: ${st.done} done · ${st.skipped} skipped · ${st.unsure} unsure · ${st.todo} todo (median ${med})`;
    });
    el.progress.textContent = parts.join("   ");
    const src = S.entry && S.entry.source;
    const med = src && S.progress[src] ? S.progress[src].median_seconds : null;
    el.median.textContent = med == null ? "" : `median seconds per chart (${src}): ${med.toFixed(0)}`;
  }
  el.seconds.textContent = `seconds on this chart: ${Math.floor(S.secondsSpent)}`;
  const i = primarySelected();
  if (!S.editingText) el.boxText.value = i == null ? "" : S.boxes[i].text || "";
  const warns = computeWarnings();
  el.warnings.innerHTML = warns.map((w) => `<div class="warn">${escapeHtml(w)}</div>`).join("");
  renderContext();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderContext() {
  const ctxInfo = (S.entry && S.entry.context) || {};
  let html = "";
  if (ctxInfo.self_check) {
    html += `<div class="ctx-title">funds self-check failed</div><div>${escapeHtml(ctxInfo.self_check)}</div>`;
  }
  if (Array.isArray(ctxInfo.missed_ticks) && ctxInfo.missed_ticks.length) {
    html += `<div class="ctx-title">annotated ticks the baseline missed (click to highlight)</div>`;
    html += ctxInfo.missed_ticks
      .map((t, k) => `<span class="tick-chip" data-tick="${escapeHtml(t)}" data-k="${k}">${escapeHtml(t)}</span>`)
      .join("");
  }
  el.context.innerHTML = html;
  el.context.querySelectorAll(".tick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const tick = chip.getAttribute("data-tick");
      const i = S.boxes.findIndex((b) => b.origin === "benetech" && b.text === tick);
      if (i >= 0) {
        selectOnly(i);
        chip.classList.add("flash");
        setTimeout(() => chip.classList.remove("flash"), 1200);
      }
    });
  });
}

// ---------------------------------------------------------------- overlays

const HELP_HTML = `
<h2>Keyboard map</h2>
<table>
<tr><td class="key">click / Tab / Shift+Tab</td><td>select box / next / previous in reading order</td></tr>
<tr><td class="key">Shift+click</td><td>add to selection</td></tr>
<tr><td class="key">drag on empty area, or D then drag</td><td>draw a new box at the current angle preset</td></tr>
<tr><td class="key">S</td><td>split the selected box at the cursor (text split at the nearest space)</td></tr>
<tr><td class="key">M</td><td>merge selected boxes (first box's angle, texts joined with a space)</td></tr>
<tr><td class="key">Delete / Backspace</td><td>delete selected boxes</td></tr>
<tr><td class="key">F / Shift+F</td><td>tighten the selected box / all boxes to their ink</td></tr>
<tr><td class="key">1 2 3 4 5</td><td>angle preset 0°, +45°, −45°, +90°, −90° for the selection and new boxes</td></tr>
<tr><td class="key">Alt+drag handle</td><td>free rotation</td></tr>
<tr><td class="key">arrows / Shift+arrows</td><td>move the selection 1 px / 5 px (image pixels)</td></tr>
<tr><td class="key">drag edge handles</td><td>resize</td></tr>
<tr><td class="key">Enter</td><td>edit text of the selected box (Enter confirm, Esc cancel)</td></tr>
<tr><td class="key">I</td><td>toggle ignore (illegible/logos export as "###")</td></tr>
<tr><td class="key">Ctrl+Z / Ctrl+Shift+Z</td><td>undo / redo (unlimited within the chart)</td></tr>
<tr><td class="key">Ctrl+Enter</td><td>mark done, save, next</td></tr>
<tr><td class="key">K</td><td>mark skipped, next</td></tr>
<tr><td class="key">U</td><td>mark unsure (saved, flagged), next</td></tr>
<tr><td class="key">N / P</td><td>next / previous without changing status</td></tr>
<tr><td class="key">wheel</td><td>zoom around the cursor</td></tr>
<tr><td class="key">space+drag</td><td>pan</td></tr>
<tr><td class="key">L</td><td>4× loupe following the cursor</td></tr>
<tr><td class="key">H</td><td>hide all boxes</td></tr>
<tr><td class="key">T</td><td>draw the text above each box</td></tr>
<tr><td class="key">X</td><td>toggle smooth (pixelated) rendering</td></tr>
<tr><td class="key">G</td><td>guidelines</td></tr>
<tr><td class="key">?</td><td>this help</td></tr>
</table>`;

async function showGuidelines() {
  const g = await api("/api/guidelines");
  const items = g.text.split(/\n+/).map((line) => `<li>${escapeHtml(line)}</li>`).join("");
  el.overlayContent.innerHTML = `<h2>Labelling guidelines v${g.version}</h2><ol class="guidelines">${items}</ol>`;
  el.overlay.classList.remove("hidden");
}

function showHelp() {
  el.overlayContent.innerHTML = HELP_HTML;
  el.overlay.classList.remove("hidden");
}

function hideOverlay() {
  el.overlay.classList.add("hidden");
}

// ---------------------------------------------------------------- navigation

async function goto(i, status) {
  if (status) {
    pushUndo();
    S.status = status;
  }
  saveNow();
  if (i >= S.queue.length) {
    updatePanel();
    render();
    el.statusLine.textContent = "queue complete — all charts done/skipped/unsure";
    return;
  }
  await loadChart(Math.max(0, i));
}

// ---------------------------------------------------------------- events

function noteActivity() {
  S.lastAction = Date.now();
}

canvas.addEventListener("mousedown", (e) => {
  noteActivity();
  const p = toImage(e.clientX, e.clientY);
  S.cursor = p;
  if (e.button !== 0) return;
  if (e.altKey) {
    const hd = handleAt(p);
    if (hd) {
      S.drag = { kind: "rotate", box: hd.box, handleAngle: Math.atan2(hd.ds, hd.dt) };
      return;
    }
  }
  if (spaceDown) {
    S.drag = { kind: "pan", startX: e.clientX, startY: e.clientY, tx: S.tx, ty: S.ty };
    return;
  }
  const hd = handleAt(p);
  if (hd && !e.shiftKey) {
    S.drag = { kind: "handle", box: hd.box, dt: hd.dt, ds: hd.ds };
    return;
  }
  const hit = hitBox(p);
  if (hit != null && !S.drawArmed) {
    if (e.shiftKey) {
      if (S.selected.has(hit)) { S.selected.delete(hit); if (S.primary === hit) S.primary = null; }
      else { S.selected.add(hit); S.primary = hit; }
      updatePanel(); render();
      return;
    }
    selectOnly(hit);
    S.drag = { kind: "move", box: hit, last: p };
    return;
  }
  // draw a new box (drag on empty area, or D then drag)
  S.drag = { kind: "draw", start: p, current: p };
  S.drawArmed = false;
  render();
});

canvas.addEventListener("mousemove", (e) => {
  noteActivity();
  S.mouse = [e.clientX, e.clientY];
  const p = toImage(e.clientX, e.clientY);
  S.cursor = p;
  if (!S.drag) { if (S.loupe) render(); return; }
  if (S.drag.kind === "pan") {
    S.tx = S.drag.tx + (e.clientX - S.drag.startX);
    S.ty = S.drag.ty + (e.clientY - S.drag.startY);
    render();
    return;
  }
  if (S.drag.kind === "draw") {
    S.drag.current = p;
    render();
    return;
  }
  if (S.drag.kind === "move") {
    const b = S.boxes[S.drag.box];
    if (b) {
      moveBox(b, p[0] - S.drag.last[0], p[1] - S.drag.last[1]);
      S.drag.last = p;
      changed();
    }
    return;
  }
  if (S.drag.kind === "handle") {
    const b = S.boxes[S.drag.box];
    if (!b) return;
    const { c, w, h, u, v } = boxAxes(b);
    const { t, s } = localOf(b, p);
    const dt = S.drag.dt, ds = S.drag.ds;
    const anchorT = -dt * w / 2, anchorS = -ds * h / 2;
    const newW = dt === 0 ? w : Math.max(2, Math.abs(t - anchorT));
    const newH = ds === 0 ? h : Math.max(2, Math.abs(s - anchorS));
    const anchorImg = [c[0] + anchorT * u[0] + anchorS * v[0], c[1] + anchorT * u[1] + anchorS * v[1]];
    const newC = [(anchorImg[0] + p[0]) / 2, (anchorImg[1] + p[1]) / 2];
    b.points = pointsFrom(newC, u, v, newW, newH);
    b.edited = true;
    changed();
    return;
  }
  if (S.drag.kind === "rotate") {
    const b = S.boxes[S.drag.box];
    if (!b) return;
    const { c } = boxAxes(b);
    const ang = Math.atan2(p[1] - c[1], p[0] - c[0]) - S.drag.handleAngle;
    setBoxAngle(b, (ang * 180) / Math.PI);
    b.edited = true;
    changed();
    return;
  }
});

canvas.addEventListener("mouseup", (e) => {
  noteActivity();
  if (S.drag && S.drag.kind === "draw") {
    const b = drawNewBox(S.drag.start, S.drag.current || S.drag.start);
    if (Math.min(boxAxes(b).w, boxAxes(b).h) >= 2) {
      pushUndo();
      S.boxes.push(b);
      selectOnly(S.boxes.length - 1);
      changed();
    }
  } else if (S.drag && (S.drag.kind === "move" || S.drag.kind === "handle" || S.drag.kind === "rotate")) {
    scheduleAutosave();
    updatePanel();
    render();
  }
  S.drag = null;
});

canvas.addEventListener("mouseleave", () => {
  S.mouse = null;
  if (S.loupe) render();
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  noteActivity();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const [ix, iy] = [(mx - S.tx) / S.scale, (my - S.ty) / S.scale];
  const factor = Math.exp(-e.deltaY * 0.0015);
  S.scale = Math.min(40, Math.max(0.05, S.scale * factor));
  S.tx = mx - ix * S.scale;
  S.ty = my - iy * S.scale;
  render();
}, { passive: false });

let spaceDown = false;

window.addEventListener("keydown", (e) => {
  if (e.target === el.boxText) {
    if (e.key === "Enter") { commitText(); e.preventDefault(); }
    else if (e.key === "Escape") { cancelText(); e.preventDefault(); }
    return;
  }
  noteActivity();
  const k = e.key;
  if (k === " ") { spaceDown = true; e.preventDefault(); return; }
  if (k === "Tab") { selectNext(e.shiftKey ? -1 : 1); e.preventDefault(); return; }
  if (k === "Control" || k === "Shift" || k === "Alt" || k === "Meta") return;
  if (e.ctrlKey || e.metaKey) {
    if (k === "Enter") { e.preventDefault(); goto(S.index + 1, "done"); return; }
    if (k === "z" || k === "Z") {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if (k === "y" || k === "Y") { e.preventDefault(); redo(); return; }
    return;
  }
  const sel = [...S.selected];
  switch (k) {
    case "ArrowLeft": moveSelection(e.shiftKey ? -5 : -1, 0); e.preventDefault(); break;
    case "ArrowRight": moveSelection(e.shiftKey ? 5 : 1, 0); e.preventDefault(); break;
    case "ArrowUp": moveSelection(0, e.shiftKey ? -5 : -1); e.preventDefault(); break;
    case "ArrowDown": moveSelection(0, e.shiftKey ? 5 : 1); e.preventDefault(); break;
    case "Delete":
    case "Backspace":
      if (sel.length) { pushUndo(); S.boxes = S.boxes.filter((_, i) => !S.selected.has(i)); S.selected = new Set(); S.primary = null; changed(); }
      e.preventDefault();
      break;
    case "d": case "D": S.drawArmed = true; break;
    case "s": case "S": splitSelected(); break;
    case "m": case "M": mergeSelected(); break;
    case "f": tighten(sel.length ? sel : []); break;
    case "F": tighten(S.boxes.map((_, i) => i)); break;
    case "i": case "I":
      if (sel.length) { pushUndo(); sel.forEach((i) => { S.boxes[i].ignore = !S.boxes[i].ignore; S.boxes[i].edited = true; }); changed(); }
      break;
    case "Enter": startTextEdit(); e.preventDefault(); break;
    case "h": case "H": S.showBoxes = !S.showBoxes; render(); break;
    case "t": case "T": S.showText = !S.showText; render(); break;
    case "l": case "L": S.loupe = !S.loupe; render(); break;
    case "x": case "X": S.smooth = !S.smooth; render(); break;
    case "g": case "G": showGuidelines(); break;
    case "?": showHelp(); break;
    case "k": case "K": goto(S.index + 1, "skipped"); break;
    case "u": case "U": goto(S.index + 1, "unsure"); break;
    case "n": case "N": goto(S.index + 1); break;
    case "p": case "P": goto(S.index - 1); break;
    case "1": case "2": case "3": case "4": case "5": {
      const deg = ANGLE_PRESETS[Number(k) - 1];
      S.anglePreset = deg;
      if (sel.length) { pushUndo(); sel.forEach((i) => { setBoxAngle(S.boxes[i], deg); S.boxes[i].edited = true; }); changed(); }
      break;
    }
    default: break;
  }
});

window.addEventListener("keyup", (e) => {
  if (e.key === " ") spaceDown = false;
});

window.addEventListener("blur", () => { spaceDown = false; });
document.addEventListener("visibilitychange", () => { noteActivity(); });

function moveSelection(dx, dy) {
  const sel = [...S.selected];
  if (!sel.length) return;
  pushUndo();
  sel.forEach((i) => { moveBox(S.boxes[i], dx, dy); S.boxes[i].edited = true; });
  changed();
}

// ---------------------------------------------------------------- text editing

function startTextEdit() {
  const i = primarySelected();
  if (i == null) return;
  S.editingText = true;
  el.boxText.value = S.boxes[i].text || "";
  el.boxText.focus();
  el.boxText.select();
}

function commitText() {
  const i = primarySelected();
  if (i == null) { S.editingText = false; return; }
  pushUndo();
  S.boxes[i].text = el.boxText.value;
  S.boxes[i].edited = true;
  S.editingText = false;
  el.boxText.blur();
  changed();
}

function cancelText() {
  S.editingText = false;
  el.boxText.blur();
  updatePanel();
  render();
}

el.boxText.addEventListener("input", () => {
  // live preview without committing undo history
  const i = primarySelected();
  if (i != null) S.boxes[i].text = el.boxText.value;
  updatePanel();
  render();
});

el.overlay.addEventListener("click", hideOverlay);

// ---------------------------------------------------------------- action buttons

document.getElementById("btn-prev").addEventListener("click", () => { noteActivity(); goto(S.index - 1); });
document.getElementById("btn-next").addEventListener("click", () => { noteActivity(); goto(S.index + 1); });
document.getElementById("btn-done").addEventListener("click", () => { noteActivity(); goto(S.index + 1, "done"); });

// ---------------------------------------------------------------- seconds tracking

// seconds_spent counts only time while the tab is focused and the user acted within
// the last 60 s.
setInterval(() => {
  if (document.hasFocus() && Date.now() - S.lastAction < 60000) {
    S.secondsSpent += 1;
    el.seconds.textContent = `seconds on this chart: ${Math.floor(S.secondsSpent)}`;
  }
}, 1000);

window.addEventListener("resize", resizeCanvas);

// ---------------------------------------------------------------- boot

resizeCanvas();
loadQueue().catch((err) => {
  document.body.innerHTML = `<pre style="color:#f28b82;padding:20px">failed to start: ${escapeHtml(err.message)}</pre>`;
});
