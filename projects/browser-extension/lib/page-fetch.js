/**
 * g4f extension — fetch() any site without CORS, over chrome.debugger (CDP).
 *
 * The request is made from inside a background tab of the same origin, so to
 * the site it is one of its own: no CORS, the browser's TLS fingerprint and
 * the cookies the user has there. The tab shows an empty page which is
 * answered here instead of by the site, so none of the site's code runs in it.
 * When the site asks for a browser check (Cloudflare), the real one is opened
 * in another tab, without a debugger, and the request repeated afterwards.
 */
import { fromBase64, makeResponse, toBase64 } from "./port-fetch.js";

const IDLE_MS = 60000;
const CHECK_MS = 45000;
const WORLD = "g4f";
const REPLY = "g4fReply";
const MARK = "x-g4f-request";
const TABS_KEY = "g4fFetchTabs"; // chrome.storage.session
const BLANK = toBase64(new TextEncoder().encode("<!DOCTYPE html><title>g4f</title><p>g4f makes requests to this site from here."));

/** Belongs to the connection or to the browser and cannot be chosen. */
const SKIP = /^(host|connection|content-length|transfer-encoding|accept-encoding|expect|te|priority|user-agent|sec-.*)$/i;
/** Refused by fetch(): added after the page has sent the request. */
const LATE = /^(origin|referer|cookie|date|dnt|via|proxy-.*|access-control-.*)$/i;

const pages = new Map(); // origin -> Promise<Page>
const byTab = new Map(); // tabId -> Page
const checks = new Set(); // tabs that show a browser check

class Page {
  constructor(origin, tabId) {
    this.origin = origin;
    this.tabId = tabId;
    this.requests = new Map();
    this.sent = new Map(); // CDP's networkId -> id in requests
    this.cookies = new Map(); // id -> Set-Cookie values
    this.context = null;
    this.next = 0;
  }

  send(method, params = {}) {
    return chrome.debugger.sendCommand({ tabId: this.tabId }, method, params);
  }

  async open() {
    await chrome.debugger.attach({ tabId: this.tabId }, "1.3");
    await this.send("Page.enable");
    await this.send("Page.setBypassCSP", { enabled: true });
    await this.send("Network.enable");
    await this.send("Network.setBypassServiceWorker", { bypass: true });
    await this.send("Runtime.enable");
    await this.send("Runtime.addBinding", { name: REPLY, executionContextName: WORLD });
    await this.send("Fetch.enable", { patterns: [
      { urlPattern: `${this.origin}/*`, requestStage: "Request" },
      { urlPattern: `${this.origin}/*`, requestStage: "Response" },
    ] });
    await this.load();
  }

  async load() {
    this.context = null;
    const { errorText } = await this.send("Page.navigate", { url: `${this.origin}/` });
    if (errorText) throw new TypeError(`${this.origin}: ${errorText}`);
  }

  /** The isolated world, in a document that still has the right origin. */
  async world() {
    let { frameTree: { frame } } = await this.send("Page.getFrameTree");
    if (new URL(frame.url).origin !== this.origin) {
      await this.load();
      ({ frameTree: { frame } } = await this.send("Page.getFrameTree"));
    }
    if (this.context?.loader !== frame.loaderId) {
      const { executionContextId } = await this.send("Page.createIsolatedWorld",
        { frameId: frame.id, worldName: WORLD });
      this.context = { id: executionContextId, loader: frame.loaderId };
    }
    return this.context.id;
  }

  async fetch(url, { method = "GET", headers = [], body, signal } = {}) {
    const id = `${++this.next}`;
    const all = [...(Array.isArray(headers) ? headers : new Headers(headers))].filter(([name]) => !SKIP.test(name));
    const executionContextId = await this.world();
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
      this.requests.set(id, { late: all.filter(([name]) => LATE.test(name)), resolve, reject });
      signal?.addEventListener("abort", () => {
        this.fail(id, signal.reason);
        this.send("Runtime.evaluate", { contextId: executionContextId,
          expression: `globalThis.g4fAborts?.get("${id}")?.abort()` }).catch(() => {});
      });
      this.send("Runtime.callFunctionOn", {
        executionContextId,
        functionDeclaration: String(inPage),
        arguments: [id, url, method, [...all.filter(([name]) => !LATE.test(name)), [MARK, id]],
          body == null ? null : toBase64(body), REPLY].map((value) => ({ value })),
      }).catch((error) => this.fail(id, error));
    });
  }

  fail(id, error) {
    const request = this.requests.get(id);
    this.requests.delete(id);
    request?.reject(error);
    request?.controller?.error(error);
  }

  close(error) {
    for (const id of [...this.requests.keys()]) this.fail(id, error);
  }

  /** Set-Cookie is only told here, before Fetch.requestPaused. */
  onExtraInfo({ requestId, headers }) {
    const id = this.sent.get(requestId);
    const name = Object.keys(headers).find((key) => key.toLowerCase() === "set-cookie");
    if (id && name) this.cookies.set(id, headers[name].split("\n"));
  }

  /** The head comes from CDP, which also sees redirects. */
  head(id, { responseStatusCode: status, responseStatusText: statusText, responseHeaders = [] }) {
    const request = this.requests.get(id);
    const cookies = this.cookies.get(id) || [];
    this.cookies.delete(id);
    if (!request) return;
    request.resolve(makeResponse(
      { status, statusText, headers: [
        ...responseHeaders.filter(({ name }) => !/^set-cookie$/i.test(name)).map(({ name, value }) => [name, value]),
        ...cookies.map((value) => ["set-cookie", value]),
      ] },
      new ReadableStream({
        start: (controller) => { request.controller = controller; },
        cancel: () => {
          this.requests.delete(id);
          this.send("Runtime.evaluate", { contextId: this.context?.id,
            expression: `globalThis.g4fAborts?.get("${id}")?.abort()` }).catch(() => {});
        },
      })));
  }

  async onPaused(event) {
    const { requestId, request, resourceType } = event;
    const answered = event.responseStatusCode !== undefined || event.responseErrorReason;
    const mark = Object.entries(request.headers).find(([name]) => name.toLowerCase() === MARK)?.[1];
    if (mark && !answered) {
      const late = this.requests.get(mark)?.late || [];
      const names = new Set(late.map(([name]) => name.toLowerCase()));
      this.sent.set(event.networkId, mark);
      return this.send("Fetch.continueRequest", { requestId, headers: [
        ...Object.entries(request.headers).filter(([name]) => name.toLowerCase() !== MARK && !names.has(name.toLowerCase())),
        ...late,
      ].map(([name, value]) => ({ name, value })) });
    }
    const id = this.sent.get(event.networkId);
    if (id && answered) {
      this.sent.delete(event.networkId);
      if (event.responseStatusCode) {
        this.head(id, event);
        if (event.responseStatusCode >= 300 && event.responseStatusCode < 400) {
          this.requests.get(id)?.controller?.close(); // the server follows it
          this.requests.delete(id);
          return this.send("Fetch.failRequest", { requestId, errorReason: "Aborted" });
        }
      }
    } else if (!answered && resourceType === "Document") {
      return this.send("Fetch.fulfillRequest", { requestId, responseCode: 200, body: BLANK,
        responseHeaders: [{ name: "content-type", value: "text/html; charset=utf-8" }] });
    } else if (!answered) { // the tab's own, e.g. its icon
      return this.send("Fetch.failRequest", { requestId, errorReason: "BlockedByClient" });
    }
    return this.send("Fetch.continueRequest", { requestId });
  }

  onReply(payload) {
    const { id, type, data, message } = JSON.parse(payload);
    const request = this.requests.get(id);
    if (!request) return;
    if (type === "data") request.controller?.enqueue(fromBase64(data));
    else if (type === "end") { this.requests.delete(id); request.controller?.close(); }
    else this.fail(id, new TypeError(`${this.origin}: ${message}`));
  }
}

/** Runs in the tab: self-contained, `reply` names the binding. */
async function inPage(id, url, method, headers, body, reply) {
  const send = (message) => globalThis[reply](JSON.stringify({ id, ...message }));
  const aborts = globalThis.g4fAborts ??= new Map();
  const abort = new AbortController();
  aborts.set(id, abort);
  try {
    const response = await fetch(url, {
      method, headers, credentials: "include", cache: "no-store", signal: abort.signal,
      ...(body != null && { body: Uint8Array.from(atob(body), (c) => c.charCodeAt(0)) }),
    });
    const reader = response.body?.getReader();
    while (reader) {
      const { done, value } = await reader.read();
      if (done) break;
      for (let start = 0; start < value.length; start += 0x8000) {
        send({ type: "data", data: btoa(String.fromCharCode(...value.subarray(start, start + 0x8000))) });
      }
    }
    send({ type: "end" });
  } catch (error) {
    send({ type: "error", message: String(error?.message || error) });
  } finally {
    aborts.delete(id);
  }
}

chrome.debugger.onEvent.addListener(({ tabId }, method, params) => {
  const page = byTab.get(tabId);
  if (!page) return;
  if (method === "Fetch.requestPaused") {
    page.onPaused(params).catch((error) => console.debug("[g4f-fetch]", error));
  } else if (method === "Network.responseReceivedExtraInfo") {
    page.onExtraInfo(params);
  } else if (method === "Runtime.bindingCalled" && params.name === REPLY) {
    page.onReply(params.payload);
  }
});

chrome.debugger.onDetach.addListener(({ tabId }, reason) => {
  const page = byTab.get(tabId);
  if (page) drop(page, new TypeError(`${page.origin}: the tab was closed (${reason})`));
});

function drop(page, error) {
  clearTimeout(page.timer);
  byTab.delete(page.tabId);
  pages.delete(page.origin);
  page.close(error);
  chrome.tabs.remove(page.tabId).catch(() => {});
  rememberTabs();
}

/** Tabs outlive the service worker; the next one closes what is left. */
function rememberTabs() {
  return chrome.storage.session.set({ [TABS_KEY]: [...byTab.keys(), ...checks] });
}
const cleaned = chrome.storage.session.get(TABS_KEY).then(({ [TABS_KEY]: tabs = [] }) =>
  Promise.all(tabs.map((tabId) => chrome.tabs.remove(tabId).catch(() => {}))));

async function openPage(origin) {
  await cleaned;
  const tab = await chrome.tabs.create({ url: "about:blank", active: false });
  const page = new Page(origin, tab.id);
  byTab.set(tab.id, page);
  await rememberTabs();
  try {
    await page.open();
  } catch (error) {
    drop(page, error);
    throw error;
  }
  return page;
}

function getPage(origin) {
  if (!pages.has(origin)) {
    const opening = openPage(origin);
    pages.set(origin, opening);
    opening.catch(() => { if (pages.get(origin) === opening) pages.delete(origin); });
  }
  return pages.get(origin);
}

/** Show the real site until its check has let the browser in. */
function passCheck(page) {
  page.checking ??= (async () => {
    const clearance = async () => (await page.send("Network.getCookies", { urls: [`${page.origin}/`] }))
      .cookies.find(({ name }) => name === "cf_clearance")?.value;
    const before = await clearance();
    const tab = await chrome.tabs.create({ url: `${page.origin}/`, active: true });
    checks.add(tab.id);
    await rememberTabs();
    try {
      for (const end = Date.now() + CHECK_MS; Date.now() < end;) {
        await new Promise((resolve) => setTimeout(resolve, 500));
        const now = await clearance();
        if (now && now !== before) return;
        if (!await chrome.tabs.get(tab.id).catch(() => null)) return; // closed by the user
      }
    } finally {
      checks.delete(tab.id);
      chrome.tabs.remove(tab.id).catch(() => {});
      rememberTabs();
    }
  })().finally(() => { page.checking = null; });
  return page.checking;
}

/** fetch() for the g4f server: Response-like, redirects are not followed. */
export async function pageFetch(url, init = {}) {
  const { origin, protocol } = new URL(url);
  if (!/^https?:$/.test(protocol)) throw new TypeError(`cannot fetch ${protocol}`);
  const page = await getPage(origin);
  clearTimeout(page.timer);
  page.active = (page.active || 0) + 1;
  const done = () => {
    if (--page.active) return;
    page.timer = setTimeout(() => drop(page, new TypeError("idle")), IDLE_MS);
  };
  try {
    let response = await page.fetch(url, init);
    if (response.headers.get("cf-mitigated") === "challenge") {
      await response.body?.cancel();
      await passCheck(page);
      response = await page.fetch(url, init);
    }
    if (!response.body) { done(); return response; }
    // Count the request until its body has been read.
    const reader = response.body.getReader();
    let open = true;
    const finish = () => { if (open) { open = false; done(); } };
    response.body = new ReadableStream({
      async pull(controller) {
        try {
          const { done: end, value } = await reader.read();
          if (end) { finish(); controller.close(); } else controller.enqueue(value);
        } catch (error) { finish(); controller.error(error); }
      },
      cancel(reason) { finish(); return reader.cancel(reason); },
    });
    return response;
  } catch (error) {
    done();
    throw error;
  }
}
