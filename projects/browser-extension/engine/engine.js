/**
 * g4f extension — the g4f API server inside the browser (offscreen document).
 *
 * g4f.wasm is the Python server compiled by etc/web/build.py. The service
 * worker connects over one port and both sides use it: it sends API requests
 * here, and the server's own requests go back to be made in a tab
 * (lib/page-fetch.js).
 */
import { portFetch, serveFetch } from "../lib/port-fetch.js";

let connection = null; // the service worker's current port, as a fetch()
let server = null;

/* The last lines for logs/logs.html: {time, kind, text}. */
const MAX_LINES = 2000;
const lines = [];
const viewers = new Set();

function log(kind, text) {
  for (const part of String(text).replace(/\n$/, "").split("\n")) {
    const line = { time: Date.now(), kind, text: part };
    lines.push(line);
    if (lines.length > MAX_LINES) lines.shift();
    for (const port of viewers) port.postMessage({ type: "lines", lines: [line] });
  }
}

const outgoing = async (url, init) => {
  const { origin, pathname } = new URL(url); // the query may hold an API key
  const start = performance.now();
  const entry = (result) => `${init?.method || "GET"} ${origin}${pathname} ${result} (${Math.round(performance.now() - start)} ms)`;
  try {
    if (!connection) throw new Error("the extension's service worker is gone");
    const response = await connection(url, init);
    log("request", entry(response.status));
    return response;
  } catch (error) {
    log(init?.signal?.aborted ? "request" : "error", entry(init?.signal?.aborted ? "aborted" : `failed: ${error?.message || error}`));
    throw error;
  }
};

function startServer() {
  log("engine", "Starting g4f in this browser…");
  const starting = (async () => {
    const [{ default: createProgram }, { start }] = await Promise.all([
      import("./g4f.mjs"), import("./python.mjs"),
    ]);
    const program = await start(createProgram, {
      fetch: outgoing,
      // A thread ends before its starter goes on: no agent may stay behind,
      // and no timer may wait to close a browser (there is none).
      env: { G4F_AGENT_BACKGROUND: "0", G4F_BROWSER_IDLE_TIMEOUT: "0" },
      print: (text) => { console.log(text); log("out", text); },
      printErr: (text) => { console.warn(text); log("out", text); },
    });
    program.exited.then((code) => log("error", `g4f ended (${code})`), (error) => {
      console.error("g4f server stopped:", error);
      log("error", `g4f stopped: ${error?.message || error}. The next request starts it again.`);
    })
      .finally(() => { if (server === starting) server = null; });
    return program;
  })();
  starting.catch((error) => {
    log("error", `g4f did not start: ${error?.message || error}`);
    if (server === starting) server = null;
  });
  return starting;
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name === "g4f-logs") {
    port.postMessage({ type: "lines", lines, all: true });
    viewers.add(port);
    port.onMessage.addListener((msg) => { if (msg.type === "clear") lines.length = 0; });
    port.onDisconnect.addListener(() => viewers.delete(port));
    return;
  }
  if (port.name !== "g4f-engine") return;
  const fetchTab = portFetch(port);
  connection = fetchTab;
  let active = 0;
  serveFetch(port, async (url, init) => {
    server ??= startServer();
    return (await server).serve(new Request(url, init));
  }, (change) => { active += change; });
  // Messages keep the service worker alive while a model is thinking.
  const ping = setInterval(() => { if (active) port.postMessage({ type: "ping" }); }, 20000);
  port.onDisconnect.addListener(() => {
    clearInterval(ping);
    if (connection === fetchTab) connection = null;
  });
});
chrome.runtime.sendMessage({ type: "g4f:engine:ready" }).catch(() => {});
