const healthEl = document.getElementById("health");
const form = document.getElementById("order");
const fireBtn = document.getElementById("fire");
const presetName = document.getElementById("preset-name");
const savePreset = document.getElementById("save-preset");
const deletePreset = document.getElementById("delete-preset");
const presetList = document.getElementById("preset-list");
const presetStatus = document.getElementById("preset-status");
const previewTokens = document.getElementById("preview-tokens");
const tokenPreviewStatus = document.getElementById("token-preview-status");
const tokenList = document.getElementById("token-list");
const chambers = document.getElementById("chambers");
const promptEl = document.getElementById("prompt");
const presetsEl = document.getElementById("presets");
const decodeUsed = document.getElementById("decode-used");
const temperature = document.getElementById("temperature");
const maxTokens = document.getElementById("max-tokens");
const topP = document.getElementById("top-p");
const repetitionPenalty = document.getElementById("repetition-penalty");
const minTokens = document.getElementById("min-tokens");
const noRepeatNgram = document.getElementById("no-repeat-ngram");
const seedInput = document.getElementById("seed");
const temperatureOut = document.getElementById("temperature-out");
const maxTokensOut = document.getElementById("max-tokens-out");
const topPOut = document.getElementById("top-p-out");
const repetitionPenaltyOut = document.getElementById("repetition-penalty-out");
const minTokensOut = document.getElementById("min-tokens-out");
const noRepeatNgramOut = document.getElementById("no-repeat-ngram-out");
const stopInstruction = document.getElementById("stop-instruction");
const stopBlank = document.getElementById("stop-blank");
const stopCustom = document.getElementById("stop-custom");
const outBase = document.getElementById("out-base");
const outAdapter = document.getElementById("out-adapter");
const metricsBase = document.getElementById("metrics-base");
const metricsAdapter = document.getElementById("metrics-adapter");
const runSummaryText = document.getElementById("run-summary-text");
const runLogStatus = document.getElementById("run-log-status");
const runLogList = document.getElementById("run-log-list");
const datasetSummary = document.getElementById("dataset-summary");
const datasetSplit = document.getElementById("dataset-split");
const trainPreview = document.getElementById("train-preview");
const evalPreview = document.getElementById("eval-preview");
const evalSummary = document.getElementById("eval-summary");
const evalCaseList = document.getElementById("eval-case-list");
const evalCaseStatus = document.getElementById("eval-case-status");
const evalCaseDetail = document.getElementById("eval-case-detail");
const serveSummary = document.getElementById("serve-summary");
const serveLog = document.getElementById("serve-log");
const historyList = document.getElementById("history-list");
const historyStatus = document.getElementById("history-status");
const compareLeft = document.getElementById("compare-left");
const compareRight = document.getElementById("compare-right");
const runGenerationCompare = document.getElementById("run-generation-compare");
const generationCompareStatus = document.getElementById("generation-compare-status");
const compareLeftPane = document.getElementById("compare-left-pane");
const compareRightPane = document.getElementById("compare-right-pane");
const exportFiring = document.getElementById("export-firing");
const exportGenerationBtn = document.getElementById("export-generation");
const generationExportStatus = document.getElementById("generation-export-status");
const generationExportPreview = document.getElementById("generation-export-preview");
const exportGenerationMd = document.getElementById("export-generation-md");
const exportGenerationJson = document.getElementById("export-generation-json");
const exportGenerationCsv = document.getElementById("export-generation-csv");
let loadedFirings = [];
const templateSelect = document.getElementById("template-id");
const templateFields = document.getElementById("template-fields");
const applyTemplate = document.getElementById("apply-template");
const templateStatus = document.getElementById("template-status");
let loadedTemplates = [];
const promptQuery = document.getElementById("prompt-query");
const runSearch = document.getElementById("run-search");
const searchResults = document.getElementById("search-results");
const searchStatus = document.getElementById("search-status");
const checkpointSelect = document.getElementById("checkpoint-id");
const loadCheckpoint = document.getElementById("load-checkpoint");
const checkpointStatus = document.getElementById("checkpoint-status");
const adapterNote = document.getElementById("adapter-note");
const saveNote = document.getElementById("save-note");
let loadedAdapters = [];
const suiteText = document.getElementById("suite-text");
const saveSuite = document.getElementById("save-suite");
const resetSuite = document.getElementById("reset-suite");
const runEval = document.getElementById("run-eval");
const suiteStatus = document.getElementById("suite-status");
const variableFields = document.getElementById("variable-fields");
const variableStatus = document.getElementById("variable-status");
const fillVariables = document.getElementById("fill-variables");
const saveVariablesBtn = document.getElementById("save-variables");
let savedVariables = {};
const fireBatch = document.getElementById("fire-batch");
const batchStatus = document.getElementById("batch-status");
const batchList = document.getElementById("batch-list");
const compareSuite = document.getElementById("compare-suite");
const compareStatus = document.getElementById("compare-status");
const compareList = document.getElementById("compare-list");

const FALLBACK_PROMPTS = [
  "Explain what a hash map is.",
  "What is the difference between a process and a thread?",
  "What is LoRA?",
  "Why mask instruction tokens during supervised fine-tuning?",
  "Give a short explanation of attention.",
  "What is an HTTP health endpoint for?",
  "Explain temperature in text generation.",
  "Why might tiny-gpt2 repeat tokens?",
];

temperature.addEventListener("input", () => {
  temperatureOut.value = temperature.value;
});
maxTokens.addEventListener("input", () => {
  maxTokensOut.value = maxTokens.value;
});
topP.addEventListener("input", () => {
  topPOut.value = Number(topP.value).toFixed(2);
});
repetitionPenalty.addEventListener("input", () => {
  repetitionPenaltyOut.value = Number(repetitionPenalty.value).toFixed(2);
});
minTokens.addEventListener("input", () => {
  minTokensOut.value = minTokens.value;
});
noRepeatNgram.addEventListener("input", () => {
  noRepeatNgramOut.value = noRepeatNgram.value;
});

function parseCustomStops(raw) {
  if (!raw || !raw.trim()) return [];
  return raw
    .split(",")
    .map((item) => item.replaceAll("\\n", "\n").trim())
    .filter(Boolean);
}

function selectedStops() {
  const stops = [];
  if (stopInstruction.checked) stops.push("### Instruction:");
  if (stopBlank.checked) stops.push("\n\n");
  parseCustomStops(stopCustom.value).forEach((item) => {
    if (!stops.includes(item)) stops.push(item);
  });
  return stops;
}

function currentDecodeSettings() {
  return {
    temperature: Number(temperature.value),
    max_tokens: Number(maxTokens.value),
    top_p: Number(topP.value),
    repetition_penalty: Number(repetitionPenalty.value),
    min_tokens: Number(minTokens.value),
    no_repeat_ngram_size: Number(noRepeatNgram.value),
    seed: seedInput.value === "" ? null : Number(seedInput.value),
    stop: selectedStops(),
  };
}

function formatStops(stops) {
  if (!stops.length) return "none";
  return stops.map((item) => (item === "\n\n" ? "blank line" : item)).join(", ");
}

function showDecodeSettings(settings) {
  decodeUsed.textContent =
    `Used: temperature ${settings.temperature}, max tokens ${settings.max_tokens}, ` +
    `top-p ${settings.top_p.toFixed(2)}, repetition penalty ${settings.repetition_penalty.toFixed(2)}, ` +
    `min tokens ${settings.min_tokens}, no-repeat n-gram ${settings.no_repeat_ngram_size}, ` +
    `seed ${settings.seed === null ? "none" : settings.seed}, ` +
    `stop ${formatStops(settings.stop)}`;
}

function tokenize(text) {
  const cleaned = text.trim();
  return cleaned ? cleaned.split(/\s+/) : [];
}

function distinct1(text) {
  const tokens = tokenize(text);
  if (!tokens.length) return 0;
  return new Set(tokens).size / tokens.length;
}

function repetitionRate(text) {
  const tokens = tokenize(text);
  if (!tokens.length) return 0;
  const seen = new Set();
  let repeats = 0;
  for (const token of tokens) {
    if (seen.has(token)) repeats += 1;
    else seen.add(token);
  }
  return repeats / tokens.length;
}

function renderMetrics(target, text) {
  if (!text.trim() || text === "(empty completion)") {
    target.textContent = "distinct-1 — · repetition —";
    return;
  }
  target.textContent =
    `distinct-1 ${distinct1(text).toFixed(3)} · repetition ${repetitionRate(text).toFixed(3)}`;
}

function chamberOutput(variant) {
  return variant === "base" ? outBase : outAdapter;
}

function chamberMetrics(variant) {
  return variant === "base" ? metricsBase : metricsAdapter;
}

async function refreshHealth() {
  try {
    const response = await fetch("/health");
    const payload = await response.json();
    const adapter = payload.adapter_loaded ? "adapter loaded" : "base only";
    healthEl.textContent = `${payload.status} · ${payload.model_name} · ${payload.device} · ${adapter}`;
  } catch (error) {
    healthEl.textContent = "kiln is cold: health check failed";
  }
}

async function refreshRunLog() {
  try {
    const response = await fetch("/train/log");
    const payload = await response.json();
    runLogList.replaceChildren();
    if (!response.ok) {
      runLogStatus.textContent = payload.detail || "No training log yet. Run train to fill this panel.";
      return;
    }
    const lastTrain = payload.last_train ? `last train loss ${payload.last_train.loss} at step ${payload.last_train.step}` : "no train rows";
    const lastEval = payload.last_eval ? `last eval loss ${payload.last_eval.eval_loss} at step ${payload.last_eval.step}` : "no eval rows";
    runLogStatus.textContent =
      `${payload.adapter_id || payload.adapter_dir} · ${payload.model_name || "model"} · ${lastTrain} · ${lastEval}`;
    (payload.train || []).forEach((row) => {
      const item = document.createElement("li");
      item.textContent = `train · step ${row.step} · loss ${row.loss}`;
      runLogList.appendChild(item);
    });
    (payload.eval || []).forEach((row) => {
      const item = document.createElement("li");
      item.textContent = `eval · step ${row.step} · loss ${row.eval_loss}`;
      runLogList.appendChild(item);
    });
    if (!runLogList.childElementCount) {
      const empty = document.createElement("li");
      empty.textContent = "The latest run has no loss rows.";
      runLogList.appendChild(empty);
    }
  } catch (error) {
    runLogStatus.textContent = "Training log unavailable.";
    runLogList.replaceChildren();
  }
}

async function refreshInspect() {
  try {
    const summary = await (await fetch("/summary")).json();
    const adapter = summary.adapter || {};
    const data = summary.data || {};
    const train = summary.train || {};
    const settings = train.settings || {};
    const evalSnap = summary.eval || {};
    const serve = summary.serve || {};
    const trainBits = train.settings
      ? `rank ${settings.lora_rank} · alpha ${settings.lora_alpha} · lr ${settings.learning_rate} · steps ${settings.max_steps}`
      : "no train summary beside the active adapter";
    const noteBits = adapter.note ? ` · note ${adapter.note}` : "";
    const evalBits = summary.eval
      ? `adapter loss ${evalSnap.adapter_val_loss} · delta ${evalSnap.delta_val_loss}`
      : "no eval snapshot";
    runSummaryText.textContent =
      `${adapter.path || "no adapter"} · ${adapter.loaded ? "loaded" : "not loaded"}${noteBits} · ` +
      `${data.count} examples · ${trainBits} · ${evalBits} · ` +
      `serve ${serve.status || "unknown"} · ${serve.generate_calls ?? 0} generate calls`;
  } catch (error) {
    runSummaryText.textContent = "Run summary unavailable.";
  }
  try {
    const dataset = await (await fetch("/dataset")).json();
    datasetSummary.textContent =
      `${dataset.count} examples · ${dataset.unique_instructions} unique instructions · ` +
      `response median ${dataset.response_words.median} words · ` +
      (dataset.ok ? "quality checks passed" : "quality flags present");
  } catch (error) {
    datasetSummary.textContent = "Dataset inspect failed.";
  }
  try {
    const preview = await (await fetch("/dataset/preview")).json();
    const prepared = preview.prepared
      ? `prepared files ${preview.prepared_train_count}/${preview.prepared_val_count}`
      : "split computed before prepare";
    datasetSplit.textContent =
      `train ${preview.train_count} · eval ${preview.val_count} · seed ${preview.seed} · ` +
      `val ratio ${preview.val_ratio} · ${prepared}`;
    renderDatasetPreview(trainPreview, preview.train_examples || []);
    renderDatasetPreview(evalPreview, preview.val_examples || []);
  } catch (error) {
    datasetSplit.textContent = "Dataset preview failed.";
    trainPreview.replaceChildren();
    evalPreview.replaceChildren();
  }
  await loadEvalCases();
  try {
    const evalResponse = await fetch("/eval");
    if (!evalResponse.ok) {
      evalSummary.textContent = "No local eval metrics yet. Run evaluate to fill this panel.";
    } else {
      const payload = await evalResponse.json();
      const loss = (value) => (value === null || value === undefined ? "n/a" : value);
      evalSummary.textContent =
        `${payload.model_name || "model"} · base loss ${loss(payload.base_val_loss)} · ` +
        `adapter loss ${loss(payload.adapter_val_loss)} · delta ${loss(payload.delta_val_loss)}`;
    }
  } catch (error) {
    evalSummary.textContent = "Eval snapshot unavailable.";
  }
  try {
    const metrics = await (await fetch("/metrics")).json();
    serveSummary.textContent =
      `${metrics.generate_calls} generate calls · last latency ${metrics.last_latency_ms ?? "—"} ms · ` +
      `request ${metrics.last_request_id ?? "—"}`;
  } catch (error) {
    serveSummary.textContent = "Serve metrics unavailable.";
  }
  try {
    const log = await (await fetch("/serve/log")).json();
    serveLog.replaceChildren();
    const rows = log.requests || [];
    if (!rows.length) {
      const empty = document.createElement("li");
      empty.textContent = "No serve requests yet.";
      serveLog.appendChild(empty);
    } else {
      rows.slice(0, 8).forEach((item) => {
        const row = document.createElement("li");
        row.textContent =
          `${item.variant} · ${item.latency_ms} ms · ${item.completion_tokens} tokens · ` +
          `${item.request_id} · ${item.prompt}`;
        serveLog.appendChild(row);
      });
    }
  } catch (error) {
    serveLog.replaceChildren();
    const failed = document.createElement("li");
    failed.textContent = "Serve log unavailable.";
    serveLog.appendChild(failed);
  }
}

function applyDecodeSettings(settings) {
  if (!settings || typeof settings !== "object") return;
  if (settings.temperature !== undefined && settings.temperature !== null) {
    temperature.value = String(settings.temperature);
    temperatureOut.value = temperature.value;
  }
  if (settings.max_tokens !== undefined && settings.max_tokens !== null) {
    maxTokens.value = String(settings.max_tokens);
    maxTokensOut.value = maxTokens.value;
  }
  if (settings.top_p !== undefined && settings.top_p !== null) {
    topP.value = String(settings.top_p);
    topPOut.value = Number(topP.value).toFixed(2);
  }
  if (settings.repetition_penalty !== undefined && settings.repetition_penalty !== null) {
    repetitionPenalty.value = String(settings.repetition_penalty);
    repetitionPenaltyOut.value = Number(repetitionPenalty.value).toFixed(2);
  }
  if (settings.min_tokens !== undefined && settings.min_tokens !== null) {
    minTokens.value = String(settings.min_tokens);
    minTokensOut.value = minTokens.value;
  }
  if (settings.no_repeat_ngram_size !== undefined && settings.no_repeat_ngram_size !== null) {
    noRepeatNgram.value = String(settings.no_repeat_ngram_size);
    noRepeatNgramOut.value = noRepeatNgram.value;
  }
  seedInput.value = settings.seed === null || settings.seed === undefined ? "" : String(settings.seed);
  const stops = Array.isArray(settings.stop) ? settings.stop : [];
  stopInstruction.checked = stops.includes("### Instruction:");
  stopBlank.checked = stops.includes("\n\n");
  const custom = stops.filter((item) => item !== "### Instruction:" && item !== "\n\n");
  stopCustom.value = custom.map((item) => item.replaceAll("\n", "\\n")).join(", ");
}

function formatEvalCase(item) {
  return [
    `id ${item.id}`,
    `source: ${item.source || "eval"}`,
    "",
    "Prompt:",
    item.prompt || "(empty)",
    "",
    "Expected:",
    item.expected || "(no gold answer)",
    "",
    "Base:",
    item.base || "(empty)",
    "",
    "Adapter:",
    item.adapter || "(empty)",
  ].join("\n");
}

async function openEvalCase(caseId) {
  try {
    const response = await fetch(`/eval/cases/${encodeURIComponent(caseId)}`);
    const payload = await response.json();
    if (!response.ok) {
      evalCaseStatus.textContent = payload.detail || "Could not open that eval case.";
      return;
    }
    evalCaseDetail.textContent = formatEvalCase(payload);
    evalCaseStatus.textContent = `Opened eval case ${payload.id}.`;
  } catch (error) {
    evalCaseStatus.textContent = "Could not open that eval case.";
  }
}

async function loadEvalCases() {
  try {
    const response = await fetch("/eval/cases");
    if (!response.ok) {
      evalCaseList.replaceChildren();
      const empty = document.createElement("li");
      empty.textContent = "No eval cases yet. Run eval to fill this list.";
      evalCaseList.appendChild(empty);
      evalCaseDetail.textContent = "Open a case to see the prompt, expected text, and model output.";
      evalCaseStatus.textContent = "Open one eval case to see the prompt, expected text, and model output.";
      return;
    }
    const payload = await response.json();
    const cases = payload.cases || [];
    evalCaseList.replaceChildren();
    if (!cases.length) {
      const empty = document.createElement("li");
      empty.textContent = "No eval cases in the last snapshot.";
      evalCaseList.appendChild(empty);
      return;
    }
    cases.forEach((item) => {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `${item.id} · ${item.prompt}`;
      button.addEventListener("click", () => openEvalCase(item.id));
      row.appendChild(button);
      evalCaseList.appendChild(row);
    });
    evalCaseStatus.textContent = `${cases.length} eval case${cases.length === 1 ? "" : "s"}. Click one to open the prompt, expected text, and model output.`;
  } catch (error) {
    evalCaseStatus.textContent = "Could not load eval cases.";
  }
}

function renderDatasetPreview(target, examples) {
  target.replaceChildren();
  if (!examples.length) {
    const empty = document.createElement("li");
    empty.textContent = "No examples in this split.";
    target.appendChild(empty);
    return;
  }
  examples.forEach((item) => {
    const row = document.createElement("li");
    row.textContent = `${item.id} · ${item.instruction} → ${item.response}`;
    target.appendChild(row);
  });
}

function renderHistory(firings) {
  historyList.replaceChildren();
  if (!firings.length) {
    const empty = document.createElement("li");
    empty.textContent = "No firings yet.";
    historyList.appendChild(empty);
    return;
  }
  firings.forEach((item) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${item.view} · ${item.prompt} · ${item.request_id || item.id}`;
    button.addEventListener("click", () => reopenFiring(item.id));
    row.appendChild(button);
    historyList.appendChild(row);
  });
}

function exportHref(firingId, format) {
  return `/history/${encodeURIComponent(firingId)}/export?format=${encodeURIComponent(format)}`;
}

function fillExportSelect(firings, selectNewest) {
  const previous = exportFiring.value;
  exportFiring.replaceChildren();
  if (!firings.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No firings yet";
    exportFiring.appendChild(option);
    exportGenerationMd.removeAttribute("href");
    exportGenerationJson.removeAttribute("href");
    exportGenerationCsv.removeAttribute("href");
    return;
  }
  firings.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = `${item.view} · ${item.prompt} · ${item.id}`;
    exportFiring.appendChild(option);
  });
  exportFiring.value = !selectNewest && firings.some((item) => item.id === previous) ? previous : firings[0].id;
  syncExportLinks();
}

function syncExportLinks() {
  const firingId = exportFiring.value;
  if (!firingId) {
    exportGenerationMd.removeAttribute("href");
    exportGenerationJson.removeAttribute("href");
    exportGenerationCsv.removeAttribute("href");
    return;
  }
  exportGenerationMd.href = exportHref(firingId, "md");
  exportGenerationJson.href = exportHref(firingId, "json");
  exportGenerationCsv.href = exportHref(firingId, "csv");
}

function fillCompareSelects(firings) {
  const previousLeft = compareLeft.value;
  const previousRight = compareRight.value;
  compareLeft.replaceChildren();
  compareRight.replaceChildren();
  if (!firings.length) {
    [compareLeft, compareRight].forEach((select) => {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No firings yet";
      select.appendChild(option);
    });
    return;
  }
  firings.forEach((item) => {
    [compareLeft, compareRight].forEach((select) => {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = `${item.view} · ${item.prompt} · ${item.id}`;
      select.appendChild(option);
    });
  });
  compareLeft.value = firings.some((item) => item.id === previousLeft) ? previousLeft : firings[0].id;
  compareRight.value = firings.some((item) => item.id === previousRight)
    ? previousRight
    : firings[Math.min(1, firings.length - 1)].id;
}

function formatGenerationPane(item) {
  const settings = item.settings || {};
  const stops = Array.isArray(settings.stop) ? formatStops(settings.stop) : "n/a";
  return [
    `id ${item.id}`,
    `prompt: ${item.prompt}`,
    `view: ${item.view}`,
    `temperature ${settings.temperature ?? "n/a"}, max tokens ${settings.max_tokens ?? "n/a"}`,
    `top-p ${settings.top_p ?? "n/a"}, repetition penalty ${settings.repetition_penalty ?? "n/a"}`,
    `min tokens ${settings.min_tokens ?? "n/a"}, no-repeat n-gram ${settings.no_repeat_ngram_size ?? "n/a"}`,
    `seed ${settings.seed ?? "none"}, stop ${stops}`,
    "",
    "Base:",
    item.base_text || "(empty)",
    "",
    "Adapter:",
    item.adapter_text || "(empty)",
  ].join("\n");
}

async function loadHistory() {
  try {
    const response = await fetch("/history");
    const payload = await response.json();
    loadedFirings = payload.firings || [];
    renderHistory(loadedFirings);
    fillCompareSelects(loadedFirings);
    fillExportSelect(loadedFirings);
  } catch (error) {
    historyStatus.textContent = "Could not load firing history.";
  }
}

exportFiring.addEventListener("change", syncExportLinks);

async function exportGeneration() {
  const firingId = exportFiring.value;
  if (!firingId) {
    generationExportStatus.textContent = "Save a firing before exporting a generation.";
    return;
  }
  exportGenerationBtn.disabled = true;
  try {
    const response = await fetch(exportHref(firingId, "md"));
    const text = await response.text();
    if (!response.ok) {
      generationExportStatus.textContent = "Generation export failed.";
      return;
    }
    generationExportPreview.textContent = text;
    generationExportStatus.textContent = `Exported firing ${firingId}, including prompt, decode settings, and output.`;
  } catch (error) {
    generationExportStatus.textContent = "Generation export failed.";
  } finally {
    exportGenerationBtn.disabled = false;
  }
}

exportGenerationBtn.addEventListener("click", exportGeneration);

runGenerationCompare.addEventListener("click", async () => {
  const left = compareLeft.value;
  const right = compareRight.value;
  if (!left || !right) {
    generationCompareStatus.textContent = "Save two firings before comparing generations.";
    return;
  }
  runGenerationCompare.disabled = true;
  try {
    const response = await fetch(
      `/history/compare?left=${encodeURIComponent(left)}&right=${encodeURIComponent(right)}`,
    );
    const payload = await response.json();
    if (!response.ok) {
      generationCompareStatus.textContent = payload.detail || "Generation compare failed.";
      return;
    }
    compareLeftPane.textContent = formatGenerationPane(payload.left);
    compareRightPane.textContent = formatGenerationPane(payload.right);
    const diffs = (payload.setting_diffs || []).map((item) => item.key);
    generationCompareStatus.textContent =
      `${payload.same_prompt ? "Same prompt" : "Different prompts"} · ` +
      `${payload.same_view ? "same view" : "different views"} · ` +
      `${diffs.length ? `settings differ: ${diffs.join(", ")}` : "same decode settings"} · ` +
      `${payload.same_base_text ? "same base output" : "different base output"} · ` +
      `${payload.same_adapter_text ? "same adapter output" : "different adapter output"}`;
  } catch (error) {
    generationCompareStatus.textContent = "Generation compare failed.";
  } finally {
    runGenerationCompare.disabled = false;
  }
});

function showChamberText(variant, text) {
  const target = chamberOutput(variant);
  const metrics = chamberMetrics(variant);
  const value = (text || "").trim();
  target.textContent = value || "Waiting for a firing.";
  renderMetrics(metrics, value);
}

async function reopenFiring(firingId) {
  try {
    const response = await fetch(`/history/${encodeURIComponent(firingId)}`);
    const payload = await response.json();
    if (!response.ok) {
      historyStatus.textContent = payload.detail || "Could not reopen that firing.";
      return;
    }
    promptEl.value = payload.prompt || "";
    const viewInput = form.querySelector(`input[name='view'][value='${payload.view || "both"}']`);
    if (viewInput) viewInput.checked = true;
    applyView(payload.view || "both");
    applyDecodeSettings(payload.settings || {});
    showChamberText("base", payload.base_text);
    showChamberText("adapter", payload.adapter_text);
    showDecodeSettings(currentDecodeSettings());
    historyStatus.textContent = `Reopened firing ${payload.id}.`;
    chambers.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    historyStatus.textContent = "Could not reopen that firing.";
  }
}

async function rememberFiring(prompt, view, requestId, settings) {
  const body = {
    prompt,
    view,
    base_text: view === "adapter" ? "" : outBase.textContent || "",
    adapter_text: view === "base" ? "" : outAdapter.textContent || "",
    request_id: requestId,
    settings,
  };
  try {
    const response = await fetch("/history", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      historyStatus.textContent = "Firing saved locally only; history write failed.";
      return;
    }
    historyStatus.textContent = "Saved this firing. Click it later to reopen.";
    await loadHistory();
    fillExportSelect(loadedFirings, true);
  } catch (error) {
    historyStatus.textContent = "History write failed.";
  }
}

function fillSuiteEditor(prompts) {
  suiteText.value = prompts.join("\n");
}

function suiteFromEditor() {
  return suiteText.value
    .split("\n")
    .map((item) => item.trim())
    .filter(Boolean);
}

function renderPresets(prompts) {
  presetsEl.replaceChildren();
  fillSuiteEditor(prompts);
  prompts.forEach((prompt) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = prompt;
    chip.addEventListener("click", () => {
      promptEl.value = prompt;
      promptEl.focus();
    });
    presetsEl.appendChild(chip);
  });
}

function detectSlots(prompt) {
  const slots = [];
  const pattern = /\{([a-z][a-z0-9_]*)\}/g;
  let match = pattern.exec(prompt);
  while (match) {
    if (!slots.includes(match[1])) slots.push(match[1]);
    match = pattern.exec(prompt);
  }
  return slots;
}

function currentVariableValues() {
  const values = {};
  variableFields.querySelectorAll("input").forEach((input) => {
    values[input.name] = input.value;
  });
  return values;
}

function renderVariableFields() {
  const slots = detectSlots(promptEl.value);
  const previous = currentVariableValues();
  variableFields.replaceChildren();
  if (!slots.length) {
    variableStatus.textContent = "Use {named} slots in the work order, fill them, and reuse those values.";
    return;
  }
  slots.forEach((slot) => {
    const input = document.createElement("input");
    input.type = "text";
    input.name = slot;
    input.placeholder = slot;
    input.setAttribute("aria-label", slot);
    input.value = previous[slot] || savedVariables[slot] || "";
    variableFields.appendChild(input);
  });
  variableStatus.textContent = `Named slots: ${slots.join(", ")}. Fill them before firing, then reuse the values.`;
}

async function loadVariables() {
  try {
    const response = await fetch("/variables");
    const payload = await response.json();
    savedVariables = payload.values || {};
    renderVariableFields();
  } catch (error) {
    variableStatus.textContent = "Could not load saved prompt variables.";
  }
}

async function fillPromptVariables() {
  const values = currentVariableValues();
  try {
    const response = await fetch("/variables/fill", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: promptEl.value, values }),
    });
    const payload = await response.json();
    if (!response.ok) {
      variableStatus.textContent = payload.detail || "Could not fill the named slots.";
      return false;
    }
    promptEl.value = payload.filled;
    savedVariables = payload.saved || savedVariables;
    renderVariableFields();
    variableStatus.textContent = payload.slots && payload.slots.length
      ? `Filled ${payload.slots.join(", ")}.`
      : "No named slots in this prompt.";
    return true;
  } catch (error) {
    variableStatus.textContent = "Could not fill the named slots.";
    return false;
  }
}

promptEl.addEventListener("input", renderVariableFields);
fillVariables.addEventListener("click", () => {
  fillPromptVariables();
});
saveVariablesBtn.addEventListener("click", async () => {
  const values = { ...savedVariables, ...currentVariableValues() };
  saveVariablesBtn.disabled = true;
  try {
    const response = await fetch("/variables", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    });
    const payload = await response.json();
    if (!response.ok) {
      variableStatus.textContent = payload.detail || "Could not save prompt variables.";
      return;
    }
    savedVariables = payload.values || {};
    variableStatus.textContent = `Saved ${payload.count} prompt variable${payload.count === 1 ? "" : "s"} for reuse.`;
  } catch (error) {
    variableStatus.textContent = "Could not save prompt variables.";
  } finally {
    saveVariablesBtn.disabled = false;
  }
});

function selectedTemplate() {
  return loadedTemplates.find((item) => item.id === templateSelect.value) || null;
}

function renderTemplateFields() {
  const template = selectedTemplate();
  templateFields.replaceChildren();
  if (!template) return;
  template.fields.forEach((field) => {
    const input = document.createElement("input");
    input.type = "text";
    input.name = field;
    input.placeholder = field;
    input.setAttribute("aria-label", field);
    templateFields.appendChild(input);
  });
}

function renderSearchMatches(matches) {
  searchResults.replaceChildren();
  matches.forEach((item) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${item.kind} · ${item.title} · ${item.prompt}`;
    button.addEventListener("click", () => {
      promptEl.value = item.prompt;
      searchStatus.textContent = `Loaded ${item.kind} match.`;
      promptEl.focus();
    });
    row.appendChild(button);
    searchResults.appendChild(row);
  });
}

async function runPromptSearch() {
  const query = promptQuery.value.trim();
  try {
    const response = await fetch(`/search?q=${encodeURIComponent(query)}`);
    const payload = await response.json();
    if (!response.ok) {
      searchStatus.textContent = payload.detail || "Search failed.";
      return;
    }
    renderSearchMatches(payload.matches || []);
    searchStatus.textContent = payload.count
      ? `${payload.count} match${payload.count === 1 ? "" : "es"}. Click one to load it.`
      : "No templates or recent prompts matched.";
  } catch (error) {
    searchStatus.textContent = "Search failed.";
  }
}

runSearch.addEventListener("click", runPromptSearch);
promptQuery.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    runPromptSearch();
  }
});

async function loadCheckpoints() {
  checkpointSelect.replaceChildren();
  try {
    const response = await fetch("/checkpoints");
    const payload = await response.json();
    const adapters = payload.adapters || [];
    loadedAdapters = adapters;
    if (!adapters.length) {
      adapterNote.value = "";
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No saved adapters";
      checkpointSelect.appendChild(option);
      checkpointStatus.textContent = "No saved adapters under checkpoints/. Train one, then reload this page.";
      return;
    }
    adapters.forEach((item) => {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.model_name ? `${item.id} · ${item.model_name}` : item.id;
      checkpointSelect.appendChild(option);
    });
    const activeDir = payload.active && payload.active.adapter_dir ? String(payload.active.adapter_dir) : "";
    const match = adapters.find((item) => activeDir.endsWith(item.id) || activeDir.endsWith(item.path));
    if (match) checkpointSelect.value = match.id;
    showSelectedNote();
    checkpointStatus.textContent = payload.active && payload.active.adapter_loaded
      ? `Loaded ${payload.active.adapter_dir}.`
      : "Pick a saved adapter and load it.";
  } catch (error) {
    checkpointStatus.textContent = "Could not list saved adapters.";
  }
}

function showSelectedNote() {
  const adapter = loadedAdapters.find((item) => item.id === checkpointSelect.value);
  adapterNote.value = adapter && adapter.note ? adapter.note : "";
}

checkpointSelect.addEventListener("change", showSelectedNote);

saveNote.addEventListener("click", async () => {
  const adapterId = checkpointSelect.value;
  if (!adapterId) {
    checkpointStatus.textContent = "No saved adapter is selected.";
    return;
  }
  saveNote.disabled = true;
  try {
    const response = await fetch("/checkpoints/note", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: adapterId, note: adapterNote.value }),
    });
    const payload = await response.json();
    if (!response.ok) {
      checkpointStatus.textContent = payload.detail || "Could not save the adapter note.";
      return;
    }
    const adapter = loadedAdapters.find((item) => item.id === adapterId);
    if (adapter) adapter.note = payload.note || "";
    adapterNote.value = payload.note || "";
    checkpointStatus.textContent = payload.note
      ? `Saved note on ${adapterId}.`
      : `Cleared the note on ${adapterId}.`;
    refreshInspect();
  } catch (error) {
    checkpointStatus.textContent = "Could not save the adapter note.";
  } finally {
    saveNote.disabled = false;
  }
});

loadCheckpoint.addEventListener("click", async () => {
  const adapterId = checkpointSelect.value;
  if (!adapterId) {
    checkpointStatus.textContent = "No saved adapter is selected.";
    return;
  }
  loadCheckpoint.disabled = true;
  try {
    const response = await fetch("/checkpoints/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: adapterId }),
    });
    const payload = await response.json();
    if (!response.ok) {
      checkpointStatus.textContent = payload.detail || "Adapter load failed.";
      return;
    }
    checkpointStatus.textContent = `Loaded ${payload.id} for generate and eval.`;
    if (payload.note !== undefined) adapterNote.value = payload.note || "";
    refreshHealth();
    refreshInspect();
    refreshRunLog();
  } catch (error) {
    checkpointStatus.textContent = "Adapter load failed.";
  } finally {
    loadCheckpoint.disabled = false;
  }
});

async function loadTemplates() {
  try {
    const response = await fetch("/templates");
    const payload = await response.json();
    loadedTemplates = payload.templates || [];
  } catch (error) {
    loadedTemplates = [];
  }
  templateSelect.replaceChildren();
  loadedTemplates.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.title;
    templateSelect.appendChild(option);
  });
  renderTemplateFields();
}

templateSelect.addEventListener("change", renderTemplateFields);
applyTemplate.addEventListener("click", async () => {
  const template = selectedTemplate();
  if (!template) {
    templateStatus.textContent = "No template is loaded.";
    return;
  }
  const fields = {};
  templateFields.querySelectorAll("input").forEach((input) => {
    fields[input.name] = input.value;
  });
  try {
    const response = await fetch("/templates/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: template.id, fields }),
    });
    const payload = await response.json();
    if (!response.ok) {
      templateStatus.textContent = payload.detail || "Template render failed.";
      return;
    }
    promptEl.value = payload.prompt;
    templateStatus.textContent = `Loaded ${template.title}.`;
    promptEl.focus();
  } catch (error) {
    templateStatus.textContent = "Template render failed.";
  }
});

async function loadPresets() {
  try {
    const response = await fetch("/prompts");
    const payload = await response.json();
    renderPresets(payload.prompts && payload.prompts.length ? payload.prompts : FALLBACK_PROMPTS);
    suiteStatus.textContent = `${(payload.prompts || []).length} suite prompts loaded.`;
  } catch (error) {
    renderPresets(FALLBACK_PROMPTS);
    suiteStatus.textContent = "Using the bundled fallback suite.";
  }
}

saveSuite.addEventListener("click", async () => {
  const prompts = suiteFromEditor();
  saveSuite.disabled = true;
  try {
    const response = await fetch("/prompts", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompts }),
    });
    const payload = await response.json();
    if (!response.ok) {
      suiteStatus.textContent = payload.detail || "Could not save the eval suite.";
      return;
    }
    renderPresets(payload.prompts || []);
    suiteStatus.textContent = `Saved ${payload.count} suite prompts.`;
  } catch (error) {
    suiteStatus.textContent = "Could not save the eval suite.";
  } finally {
    saveSuite.disabled = false;
  }
});

resetSuite.addEventListener("click", async () => {
  resetSuite.disabled = true;
  try {
    const response = await fetch("/prompts/reset", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) {
      suiteStatus.textContent = payload.detail || "Could not reset the eval suite.";
      return;
    }
    renderPresets(payload.prompts || []);
    suiteStatus.textContent = "Restored the default eval suite.";
  } catch (error) {
    suiteStatus.textContent = "Could not reset the eval suite.";
  } finally {
    resetSuite.disabled = false;
  }
});

runEval.addEventListener("click", async () => {
  runEval.disabled = true;
  suiteStatus.textContent = "Running eval on the current suite…";
  try {
    const response = await fetch("/eval/run", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) {
      suiteStatus.textContent = payload.detail || "Eval run failed.";
      return;
    }
    suiteStatus.textContent = `Eval finished for ${payload.count} prompts.`;
    refreshInspect();
  } catch (error) {
    suiteStatus.textContent = "Eval run failed.";
  } finally {
    runEval.disabled = false;
  }
});

function selectedView() {
  return form.querySelector("input[name='view']:checked").value;
}

function applyView(view) {
  chambers.classList.remove("solo-base", "solo-adapter");
  if (view === "base") chambers.classList.add("solo-base");
  if (view === "adapter") chambers.classList.add("solo-adapter");
  fireBtn.textContent = view === "both" ? "Fire both chambers" : `Fire ${view} chamber`;
}

form.querySelectorAll("input[name='view']").forEach((input) => {
  input.addEventListener("change", () => applyView(selectedView()));
});

async function generate(variant, prompt, settings) {
  const response = await fetch("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      variant,
      stream: true,
      temperature: settings.temperature,
      max_tokens: settings.max_tokens,
      top_p: settings.top_p,
      repetition_penalty: settings.repetition_penalty,
      min_tokens: settings.min_tokens,
      no_repeat_ngram_size: settings.no_repeat_ngram_size,
      seed: settings.seed,
      stop: settings.stop,
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `generate failed for ${variant}`);
  }
  const requestId = response.headers.get("X-Request-Id");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let text = "";
  const target = chamberOutput(variant);
  const metrics = chamberMetrics(variant);
  target.textContent = "";
  metrics.textContent = "distinct-1 — · repetition —";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    text += decoder.decode(value, { stream: true });
    target.textContent = text || "…";
    renderMetrics(metrics, text);
  }
  if (!text.trim()) {
    target.textContent = "(empty completion)";
  }
  renderMetrics(metrics, text);
  return requestId;
}

compareSuite.addEventListener("click", async () => {
  const settings = currentDecodeSettings();
  const prompts = [...presetsEl.querySelectorAll("button.chip")].map((chip) => chip.textContent).slice(0, 8);
  compareSuite.disabled = true;
  compareStatus.textContent = "Comparing chambers…";
  try {
    const response = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompts,
        variant: "both",
        temperature: settings.temperature,
        max_tokens: settings.max_tokens,
        top_p: settings.top_p,
        repetition_penalty: settings.repetition_penalty,
        min_tokens: settings.min_tokens,
        no_repeat_ngram_size: settings.no_repeat_ngram_size,
        seed: settings.seed,
        stop: settings.stop,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      compareStatus.textContent = payload.detail || "Comparison failed.";
      return;
    }
    compareList.replaceChildren();
    payload.rows.forEach((row) => {
      const item = document.createElement("li");
      item.textContent =
        `${row.prompt} · winner ${row.winner} · ` +
        `base repetition ${row.base_metrics.repetition_rate} · ` +
        `adapter repetition ${row.adapter_metrics.repetition_rate}`;
      compareList.appendChild(item);
    });
    compareStatus.textContent =
      `Adapter ${payload.wins.adapter} · base ${payload.wins.base} · ties ${payload.wins.tie}`;
  } catch (error) {
    compareStatus.textContent = "Comparison failed.";
  } finally {
    compareSuite.disabled = false;
  }
});

fireBatch.addEventListener("click", async () => {
  const settings = currentDecodeSettings();
  const prompts = [...presetsEl.querySelectorAll("button.chip")].map((chip) => chip.textContent).slice(0, 8);
  fireBatch.disabled = true;
  batchStatus.textContent = "Firing the eval suite…";
  try {
    const response = await fetch("/generate/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompts,
        variant: "both",
        temperature: settings.temperature,
        max_tokens: settings.max_tokens,
        top_p: settings.top_p,
        repetition_penalty: settings.repetition_penalty,
        min_tokens: settings.min_tokens,
        no_repeat_ngram_size: settings.no_repeat_ngram_size,
        seed: settings.seed,
        stop: settings.stop,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      batchStatus.textContent = payload.detail || "Batch generate failed.";
      return;
    }
    batchList.replaceChildren();
    payload.rows.forEach((row) => {
      const item = document.createElement("li");
      const baseLen = row.base_metrics ? row.base_metrics.completion_length : "—";
      const adapterLen = row.adapter_metrics ? row.adapter_metrics.completion_length : "—";
      item.textContent = `${row.prompt} · base ${baseLen} tokens · adapter ${adapterLen} tokens`;
      batchList.appendChild(item);
    });
    batchStatus.textContent = `${payload.count} prompts fired on both chambers.`;
  } catch (error) {
    batchStatus.textContent = "Batch generate failed.";
  } finally {
    fireBatch.disabled = false;
  }
});

function renderDecodePresets(rows) {
  presetList.replaceChildren();
  if (!rows.length) {
    const empty = document.createElement("span");
    empty.className = "decode-used";
    empty.textContent = "No decode presets saved yet.";
    presetList.appendChild(empty);
    return;
  }
  rows.forEach((item) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = item.name;
    chip.addEventListener("click", () => {
      applyDecodeSettings(item.settings || {});
      presetName.value = item.name;
      presetStatus.textContent = `Loaded decode preset ${item.name}.`;
    });
    presetList.appendChild(chip);
  });
}

async function loadDecodePresets() {
  try {
    const response = await fetch("/decode/presets");
    const payload = await response.json();
    renderDecodePresets(payload.presets || []);
    presetStatus.textContent = payload.count
      ? `${payload.count} decode preset${payload.count === 1 ? "" : "s"} saved.`
      : "Save the current decode settings under a name, then load them later.";
  } catch (error) {
    presetStatus.textContent = "Could not load decode presets.";
  }
}

savePreset.addEventListener("click", async () => {
  const name = presetName.value.trim();
  if (!name) {
    presetStatus.textContent = "Name the decode preset before saving.";
    return;
  }
  const settings = currentDecodeSettings();
  savePreset.disabled = true;
  try {
    const response = await fetch("/decode/presets", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, ...settings }),
    });
    const payload = await response.json();
    if (!response.ok) {
      presetStatus.textContent = payload.detail || "Could not save the decode preset.";
      return;
    }
    presetStatus.textContent = `Saved decode preset ${payload.name}.`;
    await loadDecodePresets();
  } catch (error) {
    presetStatus.textContent = "Could not save the decode preset.";
  } finally {
    savePreset.disabled = false;
  }
});

deletePreset.addEventListener("click", async () => {
  const name = presetName.value.trim();
  if (!name) {
    presetStatus.textContent = "Name the decode preset before deleting.";
    return;
  }
  deletePreset.disabled = true;
  try {
    const response = await fetch(`/decode/presets?name=${encodeURIComponent(name)}`, { method: "DELETE" });
    const payload = await response.json();
    if (!response.ok) {
      presetStatus.textContent = payload.detail || "Could not delete the decode preset.";
      return;
    }
    presetStatus.textContent = `Deleted decode preset ${payload.name}.`;
    await loadDecodePresets();
  } catch (error) {
    presetStatus.textContent = "Could not delete the decode preset.";
  } finally {
    deletePreset.disabled = false;
  }
});

previewTokens.addEventListener("click", async () => {
  const prompt = promptEl.value.trim();
  if (!prompt) {
    tokenPreviewStatus.textContent = "Enter a prompt before previewing tokens.";
    return;
  }
  previewTokens.disabled = true;
  try {
    const response = await fetch("/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const payload = await response.json();
    if (!response.ok) {
      tokenPreviewStatus.textContent = payload.detail || "Token preview failed.";
      return;
    }
    tokenList.replaceChildren();
    (payload.tokens || []).forEach((token, index) => {
      const item = document.createElement("li");
      const id = Array.isArray(payload.token_ids) ? payload.token_ids[index] : undefined;
      item.textContent = id === undefined ? token : `${token} · ${id}`;
      tokenList.appendChild(item);
    });
    tokenPreviewStatus.textContent =
      `${payload.token_count} tokens · tokenizer ${payload.tokenizer} · formatted prompt ready`;
  } catch (error) {
    tokenPreviewStatus.textContent = "Token preview failed.";
  } finally {
    previewTokens.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (detectSlots(promptEl.value).length) {
    const filled = await fillPromptVariables();
    if (!filled) return;
  }
  const prompt = promptEl.value.trim();
  const view = selectedView();
  const settings = currentDecodeSettings();
  applyView(view);
  fireBtn.disabled = true;
  showDecodeSettings(settings);
  chambers.scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    let requestId = null;
    if (view === "both" || view === "base") {
      outBase.textContent = "Firing…";
      requestId = await generate("base", prompt, settings);
    }
    if (view === "both" || view === "adapter") {
      outAdapter.textContent = "Firing…";
      requestId = await generate("adapter", prompt, settings);
    }
    await rememberFiring(prompt, view, requestId, settings);
    refreshInspect();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (view !== "adapter") outBase.textContent = message;
    if (view !== "base") outAdapter.textContent = message;
  } finally {
    fireBtn.disabled = false;
  }
});

document.querySelectorAll("button.copy").forEach((button) => {
  button.addEventListener("click", async () => {
    const variant = button.getAttribute("data-copy");
    const text = chamberOutput(variant).textContent || "";
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
      setTimeout(() => {
        button.textContent = "Copy";
      }, 1200);
    } catch (error) {
      button.textContent = "Copy failed";
    }
  });
});

applyView("both");
refreshHealth();
refreshInspect();
refreshRunLog();
loadPresets();
loadTemplates();
loadCheckpoints();
runPromptSearch();
loadHistory();
loadDecodePresets();
loadVariables();
