const healthEl = document.getElementById("health");
const form = document.getElementById("order");
const fireBtn = document.getElementById("fire");
const chambers = document.getElementById("chambers");
const temperature = document.getElementById("temperature");
const maxTokens = document.getElementById("max-tokens");
const topP = document.getElementById("top-p");
const repetitionPenalty = document.getElementById("repetition-penalty");
const temperatureOut = document.getElementById("temperature-out");
const maxTokensOut = document.getElementById("max-tokens-out");
const topPOut = document.getElementById("top-p-out");
const repetitionPenaltyOut = document.getElementById("repetition-penalty-out");
const stopInstruction = document.getElementById("stop-instruction");
const stopBlank = document.getElementById("stop-blank");
const outBase = document.getElementById("out-base");
const outAdapter = document.getElementById("out-adapter");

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

function selectedStops() {
  const stops = [];
  if (stopInstruction.checked) stops.push("### Instruction:");
  if (stopBlank.checked) stops.push("\n\n");
  return stops;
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

async function generate(variant, prompt) {
  const response = await fetch("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      variant,
      stream: true,
      temperature: Number(temperature.value),
      max_tokens: Number(maxTokens.value),
      top_p: Number(topP.value),
      repetition_penalty: Number(repetitionPenalty.value),
      stop: selectedStops(),
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `generate failed for ${variant}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let text = "";
  const target = variant === "base" ? outBase : outAdapter;
  target.textContent = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    text += decoder.decode(value, { stream: true });
    target.textContent = text || "…";
  }
  if (!text.trim()) {
    target.textContent = "(empty completion)";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = document.getElementById("prompt").value.trim();
  const view = selectedView();
  applyView(view);
  fireBtn.disabled = true;
  try {
    if (view === "both" || view === "base") {
      outBase.textContent = "Firing…";
      await generate("base", prompt);
    }
    if (view === "both" || view === "adapter") {
      outAdapter.textContent = "Firing…";
      await generate("adapter", prompt);
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (view !== "adapter") outBase.textContent = message;
    if (view !== "base") outAdapter.textContent = message;
  } finally {
    fireBtn.disabled = false;
  }
});

applyView("both");
refreshHealth();
