const $ = (id) => document.getElementById(id);
const form = $("setup");
const compare = $("compare");
const sections = { all: "All lines", kept: "Lines kept by the filter", dropped: "Opposite filter" };
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const number = (value) => value.toLocaleString(undefined, { maximumFractionDigits: 1 });

let previewId = null;
let busy = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function lineCount({ lines, groups }) {
  return `${number(lines)} ${lines === 1 ? "line" : "lines"} from ${number(groups)} ${groups === 1 ? "problem" : "problems"}`;
}

function pileSurface(label, stats) {
  if (stats.questions === null) return `Pile ${label} has no lines to inspect.`;
  return `Pile ${label} has ${percent(stats.questions)} ending in a question mark and a median of ${number(stats.medianWords)} words.`;
}

function surfaceDifference({ a, b }) {
  if (a.questions === null || b.questions === null) return null;
  const aLength = a.medianWords;
  const bLength = b.medianWords;
  const questions = Math.abs(a.questions - b.questions) >= .2;
  const lengths = Math.abs(aLength - bLength) >= Math.max(3, .25 * Math.min(aLength, bLength));
  if (questions && lengths) return "The piles differ in length and in how often they ask questions.";
  if (questions) return "One pile asks questions more often.";
  if (lengths) return "One pile has longer lines.";
  return null;
}

function surfaceLines(parent, stats) {
  parent.append(element("p", pileSurface("A", stats.a), "surface-summary"),
    element("p", pileSurface("B", stats.b), "surface-summary"));
  const note = surfaceDifference(stats);
  if (note) parent.append(element("p", note, "note"));
}

async function api(path, data) {
  const reply = await fetch(path, data === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const body = await reply.json();
  if (!reply.ok) throw new Error(body.error);
  return body;
}

function showError(error) {
  $("problem").textContent = error.message;
  $("problem").hidden = false;
}

function setBusy(value) {
  busy = value;
  $("inspect").disabled = value;
  compare.disabled = value || !previewId;
  for (const input of form.querySelectorAll("input, textarea, select")) {
    input.disabled = value || Boolean(input.closest("[data-moments][hidden], .moment-pattern[hidden]"));
  }
}

function clearResult() {
  $("problem").hidden = true;
  $("results").hidden = true;
  $("moment-replay").hidden = true;
  $("status").textContent = "";
}

function previewBlock(name, value) {
  const block = element("section", undefined, "group");
  block.append(element("h3", sections[name]));
  const columns = element("div", undefined, "columns");
  for (const key of ["a", "b"]) {
    const label = key.toUpperCase();
    const pile = element("div", undefined, `pile ${key}`);
    pile.append(element("strong", `Pile ${label}`),
      element("p", lineCount(value.counts[key]), "counts"),
      element("p", pileSurface(label, value.surface[key])));
    const list = element("ol", undefined, "preview-list");
    value.examples[key].forEach((example) => list.append(element("li", example)));
    if (list.childElementCount) pile.append(list);
    columns.append(pile);
  }
  block.append(columns);
  const note = surfaceDifference(value.surface);
  if (note) block.append(element("p", note, "note"));
  return block;
}

function formatScore(metric) {
  const [low, high] = metric.range.map(percent);
  return `${percent(metric.score)} (95% range ${low}–${high})`;
}

function findingBlock(name, result, job) {
  const block = element("article", undefined, "finding");
  block.append(element("h3", sections[name]));
  surfaceLines(block, result.surface);
  if (result.words) {
    block.append(element("p", `Words alone ${formatScore(result.words)}`));
    if (result.words.pooled) block.append(element("p", `Words alone across all problems ${formatScore(result.words.pooled)}`, "minor"));
    const wordsWork = result.words.score >= .6 && result.words.p <= .05;
    if (wordsWork && result.words.score >= result.model.score - .05) {
      block.append(element("p", "The words alone tell the piles apart about as well as the model’s signal.", "note"));
    } else if (wordsWork) {
      block.append(element("p", "The words alone also tell the piles apart.", "note"));
    }
  }
  const verdict = element("p", undefined, "result-line");
  verdict.append(element("span", result.stamp, result.stamp === "real" ? "stamp real" : "stamp"));
  block.append(verdict);
  const testing = result.model ? "Tested on" : "Set aside for testing";
  block.append(element("p", `${testing} ${lineCount(result.test.a)} in pile A and ${lineCount(result.test.b)} in pile B.`, "counts"));
  if (!result.model) {
    const unit = result.paired ? "shared problems" : "problems in each pile";
    block.append(element("p", `A comparison needs at least 10 ${unit} in both the learning and test sets, with enough examples to shuffle the labels.`));
    return block;
  }
  const headline = result.paired ? "Within the same problem" : (result.recordedLayers ? "Across all test replies" : "Across all test prompts");
  block.append(element("p", `${headline} · ${formatScore(result.model)}`, "metric"));
  if (result.paired) {
    block.append(element("p", `${number(result.pairs)} pairs from ${number(result.pairedGroups)} problems.`, "counts"),
      element("p", `Across all problems ${formatScore(result.model.pooled)}`, "minor"));
  }
  block.append(element("p", `With labels shuffled, the usual score was ${percent(result.model.shuffle)}. A score of ${percent(result.model.shuffle95)} was near the top of those runs.`, "minor"));
  if (result.recordedLayers) {
    block.append(element("p", `Read ${number(result.selectedRows)} moments across ${number(result.counts.lines)} replies at ${result.recordedLayers.length} layers.`, "minor"));
  }
  if (result.stamp === "real" && result.regions?.length) {
    if (result.recordedLayers) {
      const places = result.regions.map((part) => `the ${part} third`).join(" and ");
      block.append(element("p", `Among the layers checked, the clearest differences were in ${places}.`));
    } else if (result.regions.length === 3) {
      block.append(element("p", "The difference was about equally clear in every part of the model."));
    } else {
      const places = result.regions.map((part) => `${part} third`).join(" and the ");
      block.append(element("p", `The difference was clearest in the ${places} of the model.`));
    }
  }
  if (result.canPush) {
    const controls = element("div", undefined, "controls push-actions");
    const scope = element("select");
    scope.append(...[["all-positions", "Prompt and reply"], ["reply-only", "Reply only"]].map(([value, text]) => {
      const option = element("option", text);
      option.value = value;
      return option;
    }));
    const label = element("label", "Where the push acts");
    label.append(scope);
    const button = element("button", `Try a push at layer ${job.pushLayer}`);
    button.type = "button";
    button.className = "moment-push-button";
    button.addEventListener("click", () => tryMomentPush(job.id, name, scope.value));
    controls.append(label, button);
    block.append(controls);
  }
  return block;
}

$("pile-kind").addEventListener("change", () => {
  for (const field of form.querySelectorAll("[data-moments]")) field.hidden = $("pile-kind").value !== "moments";
  setBusy(busy);
});

for (const selector of form.querySelectorAll(".moment-selector")) {
  selector.addEventListener("change", () => {
    const pattern = selector.closest(".moment-settings").querySelector(".moment-pattern");
    pattern.hidden = selector.value !== "token";
    pattern.querySelector("input").required = selector.value === "token";
    setBusy(busy);
  });
}

setBusy(false);

form.addEventListener("input", () => {
  previewId = null;
  compare.disabled = true;
  $("inspection").hidden = true;
  clearResult();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const data = Object.fromEntries(new FormData(form));
  clearResult();
  setBusy(true);
  try {
    const preview = await api("/api/discovery/preview", data);
    previewId = preview.id;
    $("previews").replaceChildren(...Object.entries(preview.sets).map(([name, value]) => previewBlock(name, value)));
    $("inspection").hidden = false;
    $("inspection-title").focus();
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
});

compare.addEventListener("click", async () => {
  if (busy || !previewId) return;
  clearResult();
  setBusy(true);
  $("status").textContent = "Preparing the comparison…";
  try {
    const job = await api("/api/discovery/run", { id: previewId });
    while (true) {
      const update = await api(`/api/discovery/job?id=${encodeURIComponent(job.id)}`);
      if (update.phase === "error") throw new Error(update.error);
      if (update.phase === "done") {
        $("findings").replaceChildren(...Object.entries(update.results).map(([name, result]) => findingBlock(name, result, update)));
        $("results").hidden = false;
        $("status").textContent = "";
        $("result-title").focus();
        break;
      }
      if (update.total) {
        $("status").textContent = update.done === update.total ? "Checking the two piles…" : ($("pile-kind").value === "moments" ? "Reading the model’s replies…" : "Reading the prompts…");
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } catch (error) {
    $("status").textContent = "";
    showError(error);
  } finally {
    setBusy(false);
  }
});

async function showSteeringSmoke() {
  const report = await api("/api/discovery/steering-smoke");
  const mode = $("replay-mode");
  const strength = $("replay-strength");
  const findings = $("replay-replies");
  const baseline = report.runs.find((run) => run.multiple === 0);
  if (!baseline) throw new Error("The saved training smoke has no unpushed replies yet.");
  const availableModes = new Set(baseline.replies.map((reply) => reply.mode));
  mode.replaceChildren(...Array.from(availableModes, (value) => {
    const option = element("option", value === "thinking-on" ? "Thinking on" : "Thinking off");
    option.value = value;
    return option;
  }));

  function replyCard(title, reply, className) {
    const card = element("div", undefined, `pile ${className}`);
    const label = reply.answerCall === "Other language" ? `Other language · ${reply.answerLanguage}` : reply.answerLanguage;
    const mixed = reply.answerMixed?.length ? ` · Mixed with ${reply.answerMixed.join(", ")}` : "";
    const call = reply.broken.length ? `Broken · ${reply.broken.join(", ")}` : label + mixed;
    card.append(element("strong", title),
      element("p", reply.answerStart || "No answer before the reply ended.", "reply-start"),
      element("p", call, reply.broken.length ? "reply-call broken" : "reply-call"));
    if (reply.mentions_language) card.append(element("p", "Mentions a language or system prompt", "reply-call"));
    return card;
  }

  function render() {
    const selected = report.runs[Number(strength.value)];
    if (!selected || !strength.value) {
      $("replay-count").textContent = "No pushed replies are saved for this mode yet.";
      findings.replaceChildren();
      return;
    }
    $("replay-scope").textContent = selected.scope === "reply-only"
      ? "The push starts at the final token of the prompt and continues as the model writes the reply."
      : "The push acts while the model reads your prompt and while it writes the reply.";
    const replies = selected.replies.filter((reply) => reply.mode === mode.value);
    const french = replies.filter((reply) => reply.answerLanguage === "French" && !reply.broken.length).length;
    const problems = new Set(replies.map((reply) => reply.group)).size;
    $("replay-count").textContent = `${number(french)} French answers in ${lineCount({ lines: replies.length, groups: problems })}.`;
    findings.replaceChildren(...replies.map((after) => {
      const before = baseline.replies.find((reply) => reply.mode === after.mode && reply.prompt === after.prompt);
      const pair = element("article", undefined, "finding");
      const columns = element("div", undefined, "columns");
      columns.append(replyCard("Before the push", before, "a"), replyCard("After the push", after, "b"));
      pair.append(element("h3", after.prompt), columns);
      return pair;
    }));
  }

  function updateStrengths() {
    strength.replaceChildren(...report.runs.flatMap((run, index) => {
      if (run.multiple === 0 || !run.replies.some((reply) => reply.mode === mode.value)) return [];
      const layer = run.layer === undefined ? "" : `Layer ${run.layer}, ${run.source} · `;
      const scope = run.scope === "reply-only" ? "Reply only · " : run.scope === "all-positions" ? "Prompt and reply · " : "";
      const option = element("option", `${scope}${layer}${number(run.multiple)}× the gap (${run.layerUnits.toFixed(3)} layer units)`);
      option.value = index;
      return [option];
    }));
    render();
  }

  mode.addEventListener("change", updateStrengths);
  strength.addEventListener("change", render);
  updateStrengths();
  form.hidden = true;
  $("steering-smoke").hidden = false;
}

if (new URLSearchParams(window.location.search).has("steering-smoke")) {
  showSteeringSmoke().catch(showError);
}


function showMomentPush(pairs, heldOut) {
  const picker = $("moment-arm");
  const targetLabel = (reply) => reply.answerCall === "Other language"
    ? `Other language · ${reply.answerLanguage}` : reply.answerCall;
  const scopeLabel = (scope) => scope === "reply-only" ? "Reply only" : "Prompt and reply";
  const scopedFx = (p) => `${scopeLabel(p.scope)} · ${p.multiple}× · ${p.window} tokens`;
  $("moment-evidence").textContent = heldOut
    ? "Replies to prompts set aside for testing."
    : "Replies to prompts used to learn the push.";
  picker.replaceChildren(...pairs.map((pair, index) => {
    const option = element("option", scopedFx(pair));
    option.value = index;
    return option;
  }));
  const preferred = pairs.findIndex((p) => p.multiple === 2 && p.scope === "all-positions" && p.window === 96);
  if (preferred >= 0) picker.value = String(preferred);

  function card(heading, reply, style) {
    const block = element("div", undefined, `pile ${style}`);
    block.append(element("strong", heading));
    if (!reply) {
      block.append(element("p", "No random push at this size was run."));
      return block;
    }
    block.append(element("p", targetLabel(reply), reply.broken.length ? "reply-call broken" : "reply-call"),
      element("p", reply.answerStart || "No answer before the reply ended.", "reply-start"));
    return block;
  }

  function render() {
    const pair = pairs[Number(picker.value)];
    if (!pair) return;
    const count = (replies) => replies.filter((r) => !r.broken.length && r.answerLanguage === pair.target).length;
    const target = pair.target;
    if (target) {
      const control = pair.random.length ? ` A random push of the same size gave ${count(pair.random)} of ${pair.random.length}.` : "";
      $("moment-count").textContent = `Pushed toward the ${target} replies, ${count(pair.pushed)} of ${pair.pushed.length} answers came out in ${target}.${control}`;
    } else {
      $("moment-count").textContent = "";
    }
    $("moment-stamp").replaceChildren(element("span", pair.stamp, pair.stamp === "real" ? "stamp real" : "stamp"));
    $("moment-replies").replaceChildren(...pair.pushed.map((reply, i) => {
      const group = element("article", undefined, "finding");
      const columns = element("div", undefined, "reply-columns");
      columns.append(card("No push", pair.noPush[i], "neutral"), card("Pushed", reply, "a"),
        card("Random push · same size", pair.random[i], "b"));
      group.append(element("h3", reply.prompt), columns);
      return group;
    }));
  }
  picker.onchange = render;
  render();
  $("moment-replay").hidden = false;
  if (!new URLSearchParams(window.location.search).has("moment-proof")) $("moment-replay-title").focus();
}

async function tryMomentPush(id, set, scope) {
  if (busy) return;
  setBusy(true);
  $("problem").hidden = true;
  $("moment-replay").hidden = true;
  for (const btn of document.querySelectorAll(".moment-push-button")) btn.disabled = true;
  $("status").textContent = "Preparing the push…";
  try {
    const job = await api("/api/discovery/push", { id, set, scope });
    while (true) {
      const update = await api(`/api/discovery/job?id=${encodeURIComponent(job.id)}`);
      if (update.phase === "error") throw new Error(update.error);
      if (update.phase === "done") {
        showMomentPush(update.push, true);
        break;
      }
      if (update.total) $("status").textContent = `Reading replies for push trial ${update.done + 1} of ${update.total}…`;
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } catch (error) {
    showError(error);
  } finally {
    $("status").textContent = "";
    for (const btn of document.querySelectorAll(".moment-push-button")) btn.disabled = false;
    setBusy(false);
  }
}

async function showMomentProof() {
  const report = await api("/api/discovery/moment-proof");
  const heldOut = report.heldOut.length > 0;
  const pairs = heldOut ? report.heldOut : report.training;
  if (!pairs.length) throw new Error("There are no pushed replies saved yet.");
  form.hidden = true;
  showMomentPush(pairs, heldOut);
}

if (new URLSearchParams(window.location.search).has("moment-proof")) {
  showMomentProof().catch(showError);
}
