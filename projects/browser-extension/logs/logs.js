/**
 * g4f extension — terminal with the logs of g4f in this browser (engine/).
 */
import { MESSAGE_TYPES } from "../lib/constants.js";
import { getSettings } from "../lib/storage.js";
import { colorize, severity, stripAnsi } from "./ansi.js";

const MAX_LINES = 5000;
const $ = (sel) => document.querySelector(sel);
const terminal = $("#terminal");
let port = null;
let following = true;

const clock = (time) => new Date(time).toLocaleTimeString([], { hour12: false });

function render(line) {
  const text = stripAnsi(line.text);
  const row = document.createElement("div");
  const level = severity({ ...line, text });
  row.className = `line ${level}`;
  row.dataset.level = level;
  row.dataset.text = `${clock(line.time)} ${text}`;
  const add = (content, className) => {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = content; // never HTML: providers write here too
    row.append(span);
  };
  add(`${clock(line.time)}  `, "time");
  if (line.kind === "request") add("→ ", "c-blue bold");
  if (line.kind === "engine") add("● ", "c-magenta bold");
  for (const { text: part, className } of colorize(line.text)) add(part, className);
  row.hidden = !matches(row);
  return row;
}

function matches({ dataset }) {
  return (!$("#errors").checked || dataset.level !== "")
    && dataset.text.toLowerCase().includes($("#filter").value.trim().toLowerCase());
}

function refilter() {
  for (const row of terminal.children) row.hidden = !matches(row);
  if (following) toEnd();
}

function toEnd() { terminal.scrollTop = terminal.scrollHeight; }

function show({ lines, all }) {
  if (all) terminal.replaceChildren();
  terminal.append(...lines.map(render));
  while (terminal.children.length > MAX_LINES) terminal.firstChild.remove();
  if (following) toEnd();
  else $("#follow").hidden = false;
}

function connect() {
  port?.disconnect();
  const current = chrome.runtime.connect({ name: "g4f-logs" });
  port = current;
  port.onMessage.addListener((msg) => {
    if (msg.type !== "lines") return;
    $("#status").textContent = "Live";
    show(msg);
  });
  port.onDisconnect.addListener(() => {
    if (port !== current) return;
    port = null;
    $("#status").textContent = "g4f is not running";
  });
}

async function start() {
  const { engine } = await getSettings();
  if (engine !== "browser") {
    $("#status").textContent = "g4f runs on a server: its logs are there. Choose “In this browser” in the settings to see them here.";
    return;
  }
  $("#status").textContent = "Starting g4f…";
  connect();
  const res = await chrome.runtime.sendMessage({ type: MESSAGE_TYPES.HEALTH });
  if (!res?.ok) $("#status").textContent = `g4f does not answer: ${res?.error || `HTTP ${res?.status}`}`;
}

// The engine announces itself whenever its document is created.
chrome.runtime.onMessage.addListener((msg) => { if (msg?.type === "g4f:engine:ready") connect(); });
terminal.addEventListener("scroll", () => {
  following = terminal.scrollHeight - terminal.scrollTop - terminal.clientHeight < 30;
  if (following) $("#follow").hidden = true;
});
$("#follow").addEventListener("click", toEnd);
$("#filter").addEventListener("input", refilter);
$("#errors").addEventListener("change", refilter);
$("#clear").addEventListener("click", () => {
  port?.postMessage({ type: "clear" });
  terminal.replaceChildren();
});
$("#copy").addEventListener("click", async () => {
  const rows = [...terminal.children].filter((row) => !row.hidden);
  await navigator.clipboard.writeText(rows.map((row) => row.dataset.text).join("\n"));
  $("#copy").textContent = "Copied";
  setTimeout(() => { $("#copy").textContent = "Copy"; }, 1500);
});
start();
