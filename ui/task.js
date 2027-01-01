(() => {
  const el = (id) => document.getElementById(id);
  const pct = (value) => `${(value * 100).toFixed(1)}%`;
  const filter = el("task-filter");
  let results = null;
  let shown = [];
  let index = 0;
  let reference = null;

  function node(tag, text, className) {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    if (className) item.className = className;
    return item;
  }

  async function getJson(path) {
    const response = await fetch(path);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
    return body;
  }

  const label = (name) => (results.systems.find((s) => s.name === name) || { label: name }).label;
  const hit = (item, name) => Boolean(item.outputs[name] && item.outputs[name].exact);

  function renderTable() {
    const rows = results.systems.map((system) => {
      const row = node("tr", undefined, system.name === results.target ? "target" : "");
      const exact = node("td");
      const bar = node("span", undefined, "task-bar");
      const fill = node("span");
      fill.style.width = pct(system.exact_match);
      bar.append(fill);
      exact.append(bar, pct(system.exact_match));
      const [low, high] = system.exact_match_ci95;
      row.append(
        node("td", system.label),
        exact,
        node("td", `${pct(low)}–${pct(high)}`),
        node("td", pct(system.valid_format)),
        node("td", pct(system.field_accuracy)),
      );
      return row;
    });
    el("task-rows").replaceChildren(...rows);
  }

  function renderComparison() {
    const parts = [];
    const pair = (results.comparisons || []).find((c) => c.before === reference);
    if (pair) {
      parts.push(`Against "${label(reference)}": ${pair.wins} wins, ${pair.losses} losses, ${pair.ties} ties.`);
    }
    const seeds = results.seed_runs || [];
    if (seeds.length > 1) {
      const scores = seeds.map((run) => pct(run.exact_match[results.target])).join(", ");
      parts.push(`Improved recipe over ${seeds.length} seeds: ${scores}.`);
    }
    el("task-comparison").textContent = parts.join(" ");
  }

  function renderCase() {
    const box = el("task-case");
    const item = shown[index];
    el("task-position").textContent = item ? `${index + 1} / ${shown.length}` : "0 / 0";
    el("task-prev").disabled = index === 0;
    el("task-next").disabled = index >= shown.length - 1;
    el("task-use").disabled = !item;
    if (!item) {
      box.replaceChildren(node("span", "No commands match this filter."));
      return;
    }
    const list = node("dl");
    list.append(node("dt", "Expected"), node("dd", item.expected));
    results.systems.forEach((system) => {
      const output = item.outputs[system.name];
      if (!output) return;
      const text = `${output.exact ? "✓" : "✗"} ${output.text || "(empty)"}`;
      list.append(node("dt", system.label), node("dd", text, output.exact ? "hit" : "miss"));
    });
    box.replaceChildren(node("p", `${item.id}: ${item.instruction}`, "task-command"), list);
  }

  function applyFilter() {
    const keep = {
      all: () => true,
      wins: (item) => hit(item, results.target) && !hit(item, reference),
      misses: (item) => !hit(item, results.target),
    }[filter.value];
    shown = results.cases.filter(keep);
    index = 0;
    renderCase();
  }

  filter.addEventListener("change", applyFilter);
  el("task-prev").addEventListener("click", () => { index -= 1; renderCase(); });
  el("task-next").addEventListener("click", () => { index += 1; renderCase(); });
  el("task-use").addEventListener("click", () => {
    const prompt = el("prompt");
    // Default sampling and repetition penalty distort structured answers.
    applyDecodeSettings({
      temperature: 0,
      max_tokens: results.decoding.max_new_tokens,
      repetition_penalty: results.decoding.repetition_penalty,
      min_tokens: 0,
      no_repeat_ngram_size: 0,
      stop: ["### Instruction:", "\n\n"],
    });
    prompt.value = shown[index].instruction;
    prompt.dispatchEvent(new Event("input", { bubbles: true }));
    prompt.scrollIntoView({ block: "center" });
    prompt.focus({ preventScroll: true });
  });

  async function loadTask() {
    try {
      const task = await getJson("/task");
      el("task-title").textContent = `Focused task: ${task.name}`;
      el("task-status").textContent = task.description;
      const splits = Object.entries(task.splits)
        .map(([name, s]) => `${name} ${s.examples} commands / ${s.templates} phrasings`)
        .join(" · ");
      const leak = task.leakage.ok ? "no shared phrasings or answers across splits" : "LEAKAGE between splits";
      el("task-splits").textContent = `${splits} · ${leak}`;
    } catch (error) {
      el("task-status").textContent = `Task unavailable: ${error.message}`;
    }
  }

  async function loadResults() {
    try {
      results = await getJson("/task/results");
    } catch (error) {
      el("task-results-status").textContent = `Results unavailable: ${error.message}`;
      return;
    }
    const others = results.systems.filter((s) => s.name !== results.target);
    reference = (others.find((s) => s.name === "few_shot") || others[0] || {}).name;
    filter.querySelector('[value="wins"]').textContent = `Improved recipe right, ${label(reference)} wrong`;
    const source = results.source === "local" ? "Local run" : "Recorded run";
    el("task-results-status").textContent =
      `${source}: ${results.model_name}, ${results.count} ${results.split} commands, ${results.decoding.strategy} decoding.`;
    const phrasings = new Set(results.cases.map((item) => item.template)).size;
    el("task-caveat").textContent =
      `Synthetic, narrow task. These commands use ${phrasings} phrasings, so intervals overstate certainty. ` +
      "Copying a training answer cannot be exactly right because answers never cross splits.";
    renderTable();
    renderComparison();
    applyFilter();
    el("task-results").hidden = false;
  }

  loadTask();
  loadResults();
})();
