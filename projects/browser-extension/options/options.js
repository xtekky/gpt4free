/**
 * g4f extension — options page logic.
 */

import { MESSAGE_TYPES } from "../lib/constants.js";
import { getSettings, saveSettings, resetSettings } from "../lib/storage.js";
import { toast, escapeHtml } from "../lib/ui.js";

const $ = (sel) => document.querySelector(sel);

let settings = null;

init();

async function init() {
  settings = await getSettings();
  fillForm();
  wireEvents();
  loadModelOptions();
  refreshCdpUI();
  initTracking();
  if (!await engineInstalled()) {
    $("#engine [value=browser]").disabled = settings.engine !== "browser";
    $("#engine-hint").textContent = "To run g4f in this browser, build it first: python etc/web/build.py --extension";
  }
}

/** The engine is not in the repository: etc/web/build.py --extension. */
async function engineInstalled() {
  try {
    return (await fetch(chrome.runtime.getURL("engine/g4f.mjs"))).ok;
  } catch {
    return false;
  }
}

/* ---------------- CDP bridge (browser as provider) ---------------- */

async function refreshCdpUI() {
  const res = await chrome.runtime.sendMessage({ type: "g4f:cdp:status" });
  const state = res?.state || {};
  const btn = $("#cdp-toggle");
  const status = $("#cdp-status");
  btn.textContent = state.running ? "Disable" : "Enable";
  if (state.running) {
    status.textContent = state.connected
      ? "✓ Connected to server"
      : "Connecting…" + (state.error ? ` (${state.error})` : "");
    status.className = "conn-result " + (state.connected ? "ok" : "");
  } else {
    status.textContent = "Off";
    status.className = "conn-result";
  }
}

async function toggleCdp() {
  const running = (await chrome.runtime.sendMessage({ type: "g4f:cdp:status" }))?.state?.running;
  const res = await chrome.runtime.sendMessage({
    type: running ? "g4f:cdp:stop" : "g4f:cdp:start",
  });
  if (!res?.ok) {
    toast($("#toast-root"), res?.error || "CDP toggle failed", "error");
  }
  await refreshCdpUI();
}

/* ---------------- form ---------------- */

function fillForm() {
  $("#engine").value = settings.engine;
  $("#server-url").value = settings.serverUrl;
  $("#api-key").value = settings.apiKey;
  $("#model").value = settings.model;
  $("#provider").value = settings.provider;
  $("#system-prompt").value = settings.systemPrompt;
  $("#temperature").value = settings.temperature ?? "";
  $("#max-tokens").value = settings.maxTokens ?? "";
  $("#stream").checked = !!settings.stream;
  $("#image-model").value = settings.imageModel;
  $("#image-count").value = settings.imageCount;
  $("#page-context-limit").value = settings.pageContextLimit;
  $("#send-on-enter").checked = !!settings.sendOnEnter;
  renderQuickActions();
}

function renderQuickActions() {
  const list = $("#quick-actions-list");
  list.innerHTML = "";
  (settings.quickActions || []).forEach((qa, i) => {
    const row = document.createElement("div");
    row.className = "qa-row";
    row.innerHTML = `
      <input class="qa-label" data-i="${i}" value="${escapeHtml(qa.label)}" placeholder="Label" />
      <textarea class="qa-prompt" data-i="${i}" rows="2" placeholder="Prompt prefix…">${escapeHtml(qa.prompt)}</textarea>
      <button class="btn subtle qa-del" data-i="${i}" title="Remove">✕</button>
    `;
    list.appendChild(row);
  });
  list.querySelectorAll(".qa-del").forEach((btn) =>
    btn.addEventListener("click", (e) => {
      settings.quickActions.splice(Number(e.target.dataset.i), 1);
      renderQuickActions();
    })
  );
}

function collectForm() {
  return {
    engine: $("#engine").value,
    serverUrl: $("#server-url").value.trim(),
    apiKey: $("#api-key").value.trim(),
    model: $("#model").value,
    provider: $("#provider").value,
    systemPrompt: $("#system-prompt").value,
    temperature: $("#temperature").value === "" ? null : Number($("#temperature").value),
    maxTokens: $("#max-tokens").value === "" ? null : Number($("#max-tokens").value),
    stream: $("#stream").checked,
    imageModel: $("#image-model").value,
    imageCount: Math.max(1, Math.min(4, Number($("#image-count").value) || 1)),
    pageContextLimit: Number($("#page-context-limit").value) || 6000,
    sendOnEnter: $("#send-on-enter").checked,
    quickActions: settings.quickActions,
  };
}

function wireEvents() {
  $("#save").addEventListener("click", async () => {
    // Read quick action edits back into settings
    document.querySelectorAll(".qa-label").forEach((el) => {
      settings.quickActions[Number(el.dataset.i)].label = el.value;
    });
    document.querySelectorAll(".qa-prompt").forEach((el) => {
      settings.quickActions[Number(el.dataset.i)].prompt = el.value;
    });
    settings = await saveSettings(collectForm());
    toast($("#toast-root"), "Settings saved", "ok");
    loadModelOptions();
  });

  $("#reset").addEventListener("click", async () => {
    settings = await resetSettings();
    fillForm();
    toast($("#toast-root"), "Reset to defaults");
  });

  $("#add-qa").addEventListener("click", () => {
    settings.quickActions.push({ id: "qa_" + Date.now(), label: "New action", prompt: "" });
    renderQuickActions();
  });

  $("#test-conn").addEventListener("click", async () => {
    const result = $("#conn-result");
    result.textContent = "Testing…";
    result.className = "conn-result";
    // Save URL/key first so the background uses fresh values.
    settings = await saveSettings({
      engine: $("#engine").value,
      serverUrl: $("#server-url").value.trim(),
      apiKey: $("#api-key").value.trim(),
    });
    const res = await chrome.runtime.sendMessage({ type: MESSAGE_TYPES.HEALTH });
    if (res?.ok) {
      result.textContent = "✓ Connected";
      result.classList.add("ok");
      loadModelOptions();
    } else {
      result.textContent = "✗ " + (res?.error || `unreachable (HTTP ${res?.status})`);
      result.classList.add("bad");
    }
  });

  // CDP bridge toggle
  $("#cdp-toggle").addEventListener("click", toggleCdp);
}

/** Replace a select's options, keeping its first one and the choice. */
function fillSelect(select, options) {
  const keep = select.value;
  select.replaceChildren(select.options[0], ...options.map(([value, text]) => new Option(text, value)));
  select.value = keep;
  if (select.selectedIndex < 0) select.value = "";
}

async function loadModelOptions() {
  const status = $("#models-status");
  status.textContent = "Loading models and providers…";
  const request = async (type) => {
    const res = await chrome.runtime.sendMessage({ type });
    if (!res?.ok) throw new Error(res?.error || "no answer");
    return res.data;
  };
  try {
    const providers = await request(MESSAGE_TYPES.PROVIDERS);
    // The engine has fewer providers than a server; an unknown one fails.
    const { provider } = settings;
    if (settings.engine === "browser" && provider && !providers.some((p) => p.id === provider)) {
      settings = await saveSettings({ provider: "", model: "" });
      toast($("#toast-root"), `${provider} is not available in this browser, using Auto`, "warn");
    }
    fillSelect($("#provider"), providers.map((p) => [p.id, p.label]));
    $("#provider").value = settings.provider;

    const models = (await request(MESSAGE_TYPES.MODELS)).filter((m) => !m.provider);
    const option = (m) => [m.id, (m.label || m.id) + (m.tags.includes("image") ? " 🖼" : "") + (m.tags.includes("vision") ? " 👁" : "")];
    fillSelect($("#model"), models.map(option));
    fillSelect($("#image-model"), models.filter((m) => m.tags.includes("image")).map(option));
    $("#model").value = settings.model;
    $("#image-model").value = settings.imageModel;
    for (const id of ["#model", "#image-model"]) if ($(id).selectedIndex < 0) $(id).value = "";
    status.textContent = "";
  } catch (e) {
    status.textContent = `Could not load the lists: ${e?.message || e}`;
  }
}


/* ---------------- Account tracking (opt-in) ---------------- */

const TRACK_PERMISSIONS = {
  chatgpt: ["https://chatgpt.com/*", "https://chat.openai.com/*"],
  gemini: ["https://gemini.google.com/*"],
  google_ai: ["https://www.google.com/*"],
  google_search: ["https://www.google.com/*"],
};

async function initTracking() {
  const { trackSources = {}, chatgptImportStatus = "" } = await chrome.storage.local.get(["trackSources", "chatgptImportStatus"]);
  $("#chatgpt-import-status").textContent = chatgptImportStatus;
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.chatgptImportStatus) {
      $("#chatgpt-import-status").textContent = changes.chatgptImportStatus.newValue || "";
    }
  });
  document.querySelectorAll("input[data-track]").forEach((box) => {
    const key = box.dataset.track;
    box.checked = !!trackSources[key];
    box.addEventListener("change", async () => {
      if (box.checked) {
        const granted = await chrome.permissions.request({ origins: TRACK_PERMISSIONS[key] });
        if (!granted) {
          box.checked = false;
          return;
        }
      }
      const current = (await chrome.storage.local.get("trackSources")).trackSources || {};
      current[key] = box.checked;
      await chrome.storage.local.set({ trackSources: current });
      await chrome.runtime.sendMessage({ type: "g4f:tracker:sync" });
    });
  });
}
