"use strict";

const byId = id => document.getElementById(id);
const state = { catalog: null, data: null, caseId: null, layer: null, token: 0, stream: 0,
  timer: null, rowTicket: 0, caseTicket: 0, operation: null, operationPending: false };
const map = byId("heatmap");
const palette = [[17, 25, 44], [46, 65, 119], [113, 86, 172], [60, 166, 163], [209, 242, 152], [255, 241, 182]];
const inkNegative = [112, 125, 242];
const inkPositive = [238, 149, 88];
const inkNeutral = [20, 28, 46];

function mix(a, b, t) {
  return a.map((n, i) => Math.round(n + (b[i] - n) * t));
}

function gradient(t) {
  const k = Math.max(0, Math.min(.99999, t)) * (palette.length - 1);
  return "rgb(" + mix(palette[Math.floor(k)], palette[Math.floor(k) + 1], k % 1).join(",") + ")";
}

function printToken(text) {
  return text.trim() || text.replaceAll(" ", "␠").replaceAll("\n", "↵").replaceAll("\t", "⇥") || "∅";
}

function problem(message) {
  const box = byId("problem");
  box.hidden = !message;
  box.textContent = message || "";
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The local workbench did not respond.");
  return body;
}

function canvasSurface(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  return { ctx, width, height };
}

function rms(values) {
  return Math.sqrt(values.reduce((sum, x) => sum + x * x, 0) / values.length);
}

function extent(values, quantile) {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * quantile))];
}

function strengthRanges() {
  const values = Object.values(state.data.metrics).map(rows => rows.flat().map(value => Math.log(Math.max(1e-9, value))));
  const limits = values.map(layer => [extent(layer, .04), extent(layer, .985)]);
  return {
    absolute: [Math.min(...limits.map(r => r[0])), Math.max(...limits.map(r => r[1]))],
    relative: Object.fromEntries(Object.keys(state.data.metrics).map((layer, i) => [layer, limits[i]])),
  };
}

function paintMap() {
  if (!state.data) return;
  const surface = canvasSurface(map);
  if (!surface) return;
  const { ctx, width, height } = surface;
  const layers = state.catalog.layers.slice().reverse();
  const count = state.data.tokens.length;
  const col = width / count;
  const band = height / layers.length;
  const streams = state.catalog.streams;
  const stripe = band / streams;
  const relative = byId("metric").value === "relative";
  ctx.fillStyle = "#101626";
  ctx.fillRect(0, 0, width, height);
  layers.forEach((layer, j) => {
    const [min, max] = relative ? state.ranges.relative[layer] : state.ranges.absolute;
    const range = max - min || 1;
    const values = state.data.metrics[layer];
    values.forEach((row, i) => row.forEach((magnitude, s) => {
      const t = (Math.log(Math.max(1e-9, magnitude)) - min) / range;
      ctx.fillStyle = gradient(.11 + .89 * Math.max(0, Math.min(1, t)));
      ctx.fillRect(i * col, j * band + s * stripe, Math.max(col + .34, 1), Math.max(1, stripe - .5));
    }));
    ctx.fillStyle = "#131c34";
    ctx.fillRect(0, (j + 1) * band - 2, width, 2);
  });
  ctx.strokeStyle = "#e1e8ff2b";
  for (let i = 1; i < 5; i++) {
    ctx.beginPath();
    ctx.moveTo(width * i / 5, 0);
    ctx.lineTo(width * i / 5, height);
    ctx.stroke();
  }
  const selectedY = layers.indexOf(state.layer) * band;
  const selectedX = (state.token + .5) * col;
  ctx.strokeStyle = "#effbd8";
  ctx.lineWidth = 1;
  ctx.strokeRect(.5, selectedY + .5, width - 1, Math.max(1, band - 2));
  ctx.fillStyle = "#f4ffdc36";
  ctx.fillRect(selectedX - Math.max(col * .6, 2), 0, Math.max(col * 1.2, 4), height);
  ctx.beginPath();
  ctx.moveTo(selectedX, 0);
  ctx.lineTo(selectedX, height);
  ctx.stroke();
  ctx.fillStyle = "#f4ffdc";
  ctx.fillRect(selectedX - 3, selectedY + band / 2 - 3, 6, 6);
}

function renderProbe(token) {
  const values = state.data.metrics[state.layer][state.token];
  byId("token-text").textContent = "“" + printToken(token.text) + "”";
  byId("token-id").textContent = token.id;
  byId("position").textContent = token.residualPosition;
  byId("strength").textContent = rms(values).toFixed(3);
  byId("layer-chip").textContent = "Layer " + state.layer;
  byId("field-meta").textContent = "Layer " + state.layer + " · token " + (state.token + 1) + " · " + state.catalog.width.toLocaleString() + " coordinates per stream";
  const max = Math.max(...values, 1e-9);
  const meters = values.map((value, i) => {
    const entry = document.createElement("div");
    entry.className = "mini";
    const label = document.createElement("span");
    label.textContent = String(i + 1);
    const meter = document.createElement("meter");
    meter.value = value;
    meter.max = max;
    meter.setAttribute("aria-label", "Stream " + (i + 1));
    const number = document.createElement("span");
    number.textContent = value.toFixed(3);
    entry.append(label, meter, number);
    return entry;
  });
  byId("mini-bars").replaceChildren(...meters);
}

function renderDirection() {
  const d = byId("direction").value;
  byId("direction-note").textContent = d === "sample"
    ? "Layer " + state.layer + " · token " + (state.token + 1) + " · stream " + (state.stream + 1)
    : "Reproducible random direction";
  byId("scale-value").textContent = Number(byId("scale").value).toFixed(2);
  document.querySelectorAll(".stream-tile").forEach((tile, i) => tile.setAttribute("aria-pressed", String(i === state.stream)));
}

function paintCrossSection(values) {
  const bound = Math.max(1e-8, extent(values.flat().map(Math.abs), .97));
  values.forEach((stream, i) => {
    const canvas = document.querySelectorAll(".stream-tile canvas")[i];
    if (!canvas) return;
    const columns = 128;
    const rows = Math.ceil(stream.length / columns);
    canvas.width = columns;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(columns, rows);
    stream.forEach((x, index) => {
      const strength = Math.min(1, Math.sqrt(Math.abs(x) / bound));
      const color = mix(inkNeutral, x < 0 ? inkNegative : inkPositive, strength);
      image.data.set([...color, 255], index * 4);
    });
    ctx.putImageData(image, 0, 0);
  });
}

async function probeRow() {
  const ticket = ++state.rowTicket;
  try {
    const row = await api("/api/row?" + new URLSearchParams({
      case: state.caseId, token: state.token, layer: state.layer,
    }));
    if (state.rowTicket === ticket) paintCrossSection(row.values);
  } catch (error) {
    if (state.rowTicket === ticket) problem(error.message);
  }
}

function placeTokenInView(button) {
  const parent = byId("tokens");
  const viewport = parent.getBoundingClientRect();
  const child = button.getBoundingClientRect();
  if (child.bottom > viewport.bottom || child.top < viewport.top)
    parent.scrollTop += child.top - viewport.top - parent.clientHeight / 2;
}

function select(token, layer = state.layer, followTranscript = true) {
  if (!state.data) return;
  const last = state.data.tokens.length - 1;
  state.token = Math.max(0, Math.min(last, token));
  if (layer !== state.layer) byId("target-layer").value = layer;
  state.layer = layer;
  byId("scrub").value = state.token;
  byId("counter").textContent = (state.token + 1) + " / " + (last + 1);
  const labels = document.querySelectorAll(".layer-labels button");
  labels.forEach(button => button.setAttribute("aria-pressed", String(Number(button.dataset.layer) === layer)));
  const tokens = byId("tokens");
  tokens.querySelector('[aria-current="true"]')?.removeAttribute("aria-current");
  const active = tokens.children[state.token];
  active.setAttribute("aria-current", "true");
  if (followTranscript) placeTokenInView(active);
  renderProbe(state.data.tokens[state.token]);
  renderDirection();
  paintMap();
  probeRow();
  byId("back").disabled = state.token === 0;
  byId("forward").disabled = state.token === last;
}

function setPlaying(enabled) {
  const button = byId("play");
  if (state.timer) window.clearInterval(state.timer);
  state.timer = null;
  if (enabled && state.data) {
    if (state.token + 1 === state.data.tokens.length) select(0);
    state.timer = window.setInterval(() => {
      if (state.token + 1 === state.data.tokens.length) setPlaying(false);
      else select(state.token + 1);
    }, 185);
  }
  button.textContent = state.timer ? "Ⅱ" : "▶";
  button.setAttribute("aria-label", state.timer ? "Pause tokens" : "Play tokens");
}

const caseTitles = [
  [/building a wooden sailboat/i, "Building a sailboat"],
  [/rectangular garden/i, "The garden problem"],
  [/lighthouse had gone quiet/i, "The silent lighthouse"],
];

async function loadCase(item) {
  const ticket = ++state.caseTicket;
  ++state.rowTicket;
  setPlaying(false);
  problem();
  byId("operate").disabled = true;
  try {
    const data = await api("/api/recording?case=" + item.id);
    if (state.caseTicket !== ticket) return;
    state.caseId = item.id;
    state.data = data;
    state.ranges = strengthRanges();
    byId("prompt").textContent = item.prompt || "The prompt was not included in this recording.";
    byId("scrub").max = data.tokens.length - 1;
    byId("mid-axis").textContent = Math.ceil(data.tokens.length / 2);
    byId("signal-sub").textContent = state.catalog.layers.length + " sampled layers · " + data.tokens.length + " output tokens";
    document.querySelectorAll(".case").forEach(button => button.setAttribute("aria-current", String(Number(button.dataset.case) === Number(item.id))));
    byId("tokens").replaceChildren(...data.tokens.map((token, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "token";
      button.textContent = token.text;
      button.setAttribute("aria-label", "Token " + (i + 1) + " " + printToken(token.text));
      button.addEventListener("click", () => { setPlaying(false); select(i); });
      return button;
    }));
    const meaningful = data.tokens.findIndex((token, i) => i >= 25 && /\p{L}{4}/u.test(token.text));
    select(meaningful >= 0 ? meaningful : 0);
    byId("operate").disabled = !state.catalog.experiment || state.operationPending;
  } catch (error) {
    if (state.caseTicket === ticket) problem(error.message);
  }
}

function renderCatalog(catalog) {
  byId("case-count").textContent = catalog.cases.length;
  const target = byId("target-layer");
  for (const layer of catalog.layers) target.add(new Option("Layer " + layer, layer));
  state.layer = catalog.layers.at(-1);
  target.value = state.layer;
  byId("layer-labels").replaceChildren(...catalog.layers.slice().reverse().map(layer => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "L" + String(layer).padStart(2, "0");
    button.title = "Inspect layer " + layer;
    button.dataset.layer = layer;
    button.addEventListener("click", () => select(state.token, layer));
    return button;
  }));
  byId("streams").replaceChildren(...Array.from({ length: catalog.streams }, (_, i) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "stream-tile";
    const title = document.createElement("span");
    title.textContent = "Stream " + (i + 1);
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    tile.append(title, canvas);
    tile.addEventListener("click", () => {
      state.stream = i;
      byId("direction").value = "sample";
      renderDirection();
    });
    return tile;
  }));
  byId("cases").replaceChildren(...catalog.cases.map((item, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "case";
    button.dataset.case = item.id;
    const number = document.createElement("span");
    number.textContent = String(i + 1).padStart(2, "0");
    number.className = "case-number";
    const title = document.createElement("b");
    title.textContent = caseTitles.find(([pattern]) => pattern.test(item.prompt))?.[1] || "Recording " + (i + 1);
    const meta = document.createElement("small");
    meta.textContent = item.size + " output tokens";
    button.append(number, title, meta);
    button.addEventListener("click", () => loadCase(item));
    return button;
  }));
  if (!catalog.experiment) byId("operation-note").textContent = "Start the workbench with a branch engine to run an operation.";
}

function positionAt(event) {
  const rect = map.getBoundingClientRect();
  const layers = state.catalog.layers;
  const token = Math.min(state.data.tokens.length - 1, Math.floor((event.clientX - rect.left) / rect.width * state.data.tokens.length));
  const depth = Math.min(layers.length - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * layers.length)));
  setPlaying(false);
  select(token, layers[layers.length - 1 - depth]);
}

function paintComparison(series) {
  const surface = canvasSurface(byId("comparison-chart"));
  if (!series || !surface) return;
  const { ctx, width, height } = surface;
  const max = Math.max(.001, ...series.flat());
  const theme = getComputedStyle(surface.ctx.canvas);
  const control = theme.getPropertyValue("--green");
  const steered = theme.getPropertyValue("--red");
  ctx.strokeStyle = theme.getPropertyValue("--border");
  for (let i = 0; i <= 3; i++) {
    ctx.beginPath();
    ctx.moveTo(0, 10 + i * (height - 16) / 3);
    ctx.lineTo(width, 10 + i * (height - 16) / 3);
    ctx.stroke();
  }
  series.forEach((values, i) => {
    ctx.strokeStyle = i ? steered : control;
    ctx.lineWidth = 2;
    ctx.beginPath();
    values.forEach((value, k) => {
      const x = 2 + k * (width - 4) / Math.max(1, values.length - 1);
      const y = height - 7 - value / max * (height - 17);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function showOperation(job) {
  state.operation = job;
  byId("results").hidden = false;
  byId("result-parameters").textContent = job.layer == null ? "" : "Layer " + job.layer + " / strength " + job.scale;
  const messages = {loading: "Loading the local model…", control: "Recording the control…", steered: "Applying the intervention…"};
  byId("result-status").textContent = messages[job.phase] || (job.phase === "error"
    ? job.error
    : job.divergence ? "The continuations first differ at token " + job.divergence + "."
      : "The continuations match at every emitted token.");
  for (const arm of ["control", "steered"]) {
    byId(arm + "-count").textContent = (job[arm + "Count"] || 0) + " / " + job.count;
    byId(arm + "-output").textContent = job[arm] || "Waiting for tokens…";
  }
  byId("effect").hidden = !job.series;
  if (job.series) paintComparison(job.series);
}

async function pollOperation() {
  try {
    const job = await api("/api/operation");
    if (job) {
      showOperation(job);
      if (!["done", "error"].includes(job.phase)) {
        window.setTimeout(pollOperation, 300);
        return;
      }
    }
  } catch (error) {
    problem(error.message);
  }
  state.operationPending = false;
  byId("operate").disabled = !state.catalog?.experiment;
}

byId("experiment").addEventListener("submit", async event => {
  event.preventDefault();
  if (state.operationPending || !state.data || !state.catalog.experiment) return;
  state.operationPending = true;
  byId("operate").disabled = true;
  const count = Number(byId("replay-count").value);
  try {
    await api("/api/operation", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
      case: state.caseId, token: state.token, layer: Number(byId("target-layer").value), sourceLayer: state.layer,
      stream: state.stream, direction: byId("direction").value, scale: Number(byId("scale").value),
      count, prompt: byId("prompt-override").value,
    }) });
    showOperation({ phase: "loading", count });
    byId("results").scrollIntoView({ block: "nearest" });
    pollOperation();
  } catch (error) {
    showOperation({ phase: "error", error: error.message, count });
    byId("results").scrollIntoView({ block: "nearest" });
    state.operationPending = false;
    byId("operate").disabled = false;
  }
});

map.addEventListener("click", event => { if (state.data) positionAt(event); });
map.addEventListener("keydown", event => {
  if (!state.data || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
  event.preventDefault();
  const layers = state.catalog.layers;
  const depth = layers.indexOf(state.layer) + (event.key === "ArrowUp" ? 1 : event.key === "ArrowDown" ? -1 : 0);
  const x = state.token + (event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0);
  setPlaying(false);
  select(x, layers[Math.max(0, Math.min(layers.length - 1, depth))]);
});
byId("play").addEventListener("click", () => setPlaying(!state.timer));
byId("back").addEventListener("click", () => { setPlaying(false); select(state.token - 1); });
byId("forward").addEventListener("click", () => { setPlaying(false); select(state.token + 1); });
byId("scrub").addEventListener("input", event => { setPlaying(false); select(Number(event.target.value)); });
byId("metric").addEventListener("change", paintMap);
byId("spike").addEventListener("click", () => {
  if (!state.data) return;
  setPlaying(false);
  const energy = state.data.metrics[state.layer].map(rms);
  const threshold = extent(energy, .92);
  const peaks = energy.map((x, i) => x >= threshold && x >= (energy[i - 1] ?? 0) && x >= (energy[i + 1] ?? 0) ? i : -1)
    .filter(i => i >= 0);
  select(peaks.find(i => i > state.token) ?? peaks[0] ?? state.token);
});
byId("direction").addEventListener("change", renderDirection);
byId("scale").addEventListener("input", renderDirection);
new ResizeObserver(() => { paintMap(); paintComparison(state.operation?.series); }).observe(map);

async function start() {
  byId("operate").disabled = true;
  try {
    state.catalog = await api("/api/catalog");
    renderCatalog(state.catalog);
    await loadCase(state.catalog.cases[0]);
    if (state.catalog.experiment) {
      const job = await api("/api/operation");
      if (job) {
        showOperation(job);
        if (!["done", "error"].includes(job.phase)) {
          state.operationPending = true;
          byId("operate").disabled = true;
          pollOperation();
        }
      }
    }
  } catch (error) {
    problem(error.message);
  }
}
start();
