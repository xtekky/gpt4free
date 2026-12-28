/**
 * g4f extension — service worker side of the in-browser g4f server.
 */
import { portFetch, serveFetch } from "./port-fetch.js";
import { pageFetch } from "./page-fetch.js";

const PAGE = "engine/engine.html";
let connecting = null;

async function connect() {
  if (!await chrome.offscreen.hasDocument()) {
    const ready = new Promise((resolve) => {
      const listener = (msg) => {
        if (msg?.type !== "g4f:engine:ready") return;
        chrome.runtime.onMessage.removeListener(listener);
        resolve();
      };
      chrome.runtime.onMessage.addListener(listener);
    });
    await chrome.offscreen.createDocument({
      url: PAGE, reasons: ["WORKERS"],
      justification: "Runs the g4f server (WebAssembly) while the side panel is closed.",
    });
    await ready;
  }
  const port = chrome.runtime.connect({ name: "g4f-engine" });
  port.onDisconnect.addListener(() => { connecting = null; });
  serveFetch(port, pageFetch);
  return portFetch(port);
}

/** Like fetch(), answered by the g4f server in this browser. */
export async function engineFetch(url, init) {
  connecting ??= connect().catch((error) => { connecting = null; throw error; });
  return (await connecting)(url, init);
}
