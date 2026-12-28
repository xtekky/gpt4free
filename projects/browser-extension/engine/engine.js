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

const outgoing = (url, init) => {
  if (!connection) throw new Error("the extension's service worker is gone");
  return connection(url, init);
};

function startServer() {
  const starting = (async () => {
    const [{ default: createProgram }, { start }] = await Promise.all([
      import("./g4f.mjs"), import("./python.mjs"),
    ]);
    const program = await start(createProgram, { fetch: outgoing });
    program.exited.catch((error) => console.error("g4f server stopped:", error))
      .finally(() => { if (server === starting) server = null; });
    return program;
  })();
  starting.catch(() => { if (server === starting) server = null; });
  return starting;
}

chrome.runtime.onConnect.addListener((port) => {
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
