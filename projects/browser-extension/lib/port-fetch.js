/**
 * g4f extension — fetch() over a chrome.runtime port.
 *
 * Port messages are JSON, so bodies travel as base64:
 *   client -> {type:"request", id, url, method, headers, body?} / {type:"abort", id}
 *   server -> {type:"head", id, status, statusText, headers} / {type:"data", id, data}
 *             {type:"end", id} / {type:"error", id, message}
 * Both ends of one port can be client and server at the same time.
 */

export function toBase64(bytes) {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(text);
}

export function fromBase64(text) {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
}

const EMPTY = [101, 204, 205, 304];

/**
 * Response with every status and header a server can send: the real class
 * refuses redirects from fetch() and hides Set-Cookie.
 */
export function makeResponse({ status, statusText = "", headers }, body) {
  const list = new Headers(headers);
  return {
    status, statusText, headers: list, ok: status >= 200 && status < 300, type: "default",
    body: EMPTY.includes(status) ? null : body,
    async text() { return this.body ? new Response(this.body).text() : ""; },
    async json() { return JSON.parse(await this.text()); },
  };
}

/** Client end: returns a fetch(url, init). */
export function portFetch(port) {
  const requests = new Map();
  let next = 0;
  let closed = false;

  port.onMessage.addListener((msg) => {
    const request = requests.get(msg.id);
    if (!request) return;
    if (msg.type === "head") {
      request.resolve(makeResponse(msg, new ReadableStream({
        start: (controller) => { request.controller = controller; },
        cancel: () => { requests.delete(msg.id); send({ type: "abort", id: msg.id }); },
      })));
    } else if (msg.type === "data") {
      request.controller?.enqueue(fromBase64(msg.data));
    } else if (msg.type === "end") {
      requests.delete(msg.id);
      request.controller?.close();
    } else if (msg.type === "error") {
      fail(msg.id, new TypeError(msg.message));
    }
  });
  port.onDisconnect.addListener(() => {
    closed = true;
    for (const id of [...requests.keys()]) fail(id, new TypeError("connection to the extension lost"));
  });

  function send(msg) { if (!closed) port.postMessage(msg); }
  function fail(id, error) {
    const request = requests.get(id);
    requests.delete(id);
    request?.reject(error); // no effect once the head has arrived
    request?.controller?.error(error);
  }

  return async (url, { method = "GET", headers = [], body, signal } = {}) => {
    signal?.throwIfAborted();
    if (closed) throw new TypeError("connection to the extension lost");
    const id = ++next;
    const bytes = body == null ? null : new Uint8Array(await new Response(body).arrayBuffer());
    return new Promise((resolve, reject) => {
      requests.set(id, { resolve, reject, controller: null });
      signal?.addEventListener("abort", () => {
        if (!requests.has(id)) return;
        send({ type: "abort", id });
        fail(id, signal.reason);
      });
      send({
        type: "request", id, url: String(url), method,
        headers: [...(Array.isArray(headers) ? headers : new Headers(headers))],
        ...(bytes && { body: toBase64(bytes) }),
      });
    });
  };
}

/** Server end: answers requests with handler(url, init) -> Response. */
export function serveFetch(port, handler, onActive = () => {}) {
  const aborts = new Map();
  port.onDisconnect.addListener(() => { for (const abort of aborts.values()) abort.abort(); });
  port.onMessage.addListener(async (msg) => {
    if (msg.type === "abort") aborts.get(msg.id)?.abort();
    if (msg.type !== "request") return;
    const { id } = msg;
    const abort = new AbortController();
    aborts.set(id, abort);
    onActive(1);
    const send = (reply) => { if (!abort.signal.aborted) port.postMessage({ id, ...reply }); };
    try {
      const response = await handler(msg.url, {
        method: msg.method, headers: msg.headers, signal: abort.signal,
        ...(msg.body !== undefined && { body: fromBase64(msg.body) }),
      });
      const headers = [...response.headers];
      send({ type: "head", status: response.status, statusText: response.statusText, headers });
      const reader = response.body?.getReader();
      if (reader) abort.signal.addEventListener("abort", () => reader.cancel().catch(() => {}));
      while (reader) {
        const { done, value } = await reader.read();
        if (done) break;
        send({ type: "data", data: toBase64(value) });
      }
      send({ type: "end" });
    } catch (error) {
      send({ type: "error", message: String(error?.message || error) });
    } finally {
      aborts.delete(id);
      onActive(-1);
    }
  });
}
