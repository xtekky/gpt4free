/**
 * g4f extension — runs in the g4f.dev chat page itself while g4f is set to
 * "in this browser": the page's requests to its backend for providers, models
 * and answers go to the extension. Everything else is untouched.
 */
{
  const pageFetch = window.fetch;
  const requests = new Map();
  let next = 0;

  window.addEventListener("message", (event) => {
    if (event.source !== window || event.data?.type !== "g4f-engine:from") return;
    const msg = event.data.message;
    if (msg.type === "closed") {
      for (const request of requests.values()) request.fail(new TypeError("The g4f extension was restarted, try again"));
      return;
    }
    requests.get(msg.id)?.[msg.type]?.(msg);
  });
  const send = (message) => window.postMessage({ type: "g4f-engine:to", message }, location.origin);

  async function engineFetch(request) {
    const { signal } = request;
    signal.throwIfAborted();
    const headers = new Headers(request.headers);
    const session = localStorage.getItem("g4f_session");
    if (session) headers.set("x-g4f-session", session); // for the extension to leave out
    const bytes = new Uint8Array(await request.arrayBuffer());
    let body;
    if (bytes.length) {
      let text = "";
      for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      body = btoa(text);
    }
    const id = ++next;
    return new Promise((resolve, reject) => {
      let controller;
      const stream = new ReadableStream({
        start: (value) => { controller = value; },
        cancel: () => { requests.delete(id); send({ type: "abort", id }); },
      });
      const fail = (error) => { requests.delete(id); reject(error); controller.error(error); };
      requests.set(id, {
        fail,
        head: ({ status, statusText, headers }) => resolve(new Response([204, 205, 304].includes(status) ? null : stream, { status, statusText, headers })),
        data: ({ data }) => controller.enqueue(Uint8Array.from(atob(data), (c) => c.charCodeAt(0))),
        end: () => { requests.delete(id); controller.close(); },
        error: ({ message }) => fail(new TypeError(message)),
      });
      signal.addEventListener("abort", () => {
        if (!requests.has(id)) return;
        send({ type: "abort", id });
        fail(signal.reason);
      });
      send({ type: "request", id, url: request.url, method: request.method, headers: [...headers], ...(body && { body }) });
    });
  }

  let names = null; // the providers this g4f has
  const engineProviders = () => names ??= engineFetch(new Request("/backend-api/v2/providers"))
    .then((response) => response.json())
    .then((list) => new Set(list.map(({ name }) => name)))
    .catch(() => { names = null; return new Set(); });

  async function forEngine(url) {
    const backend = new URL(window.framework?.backendUrl || "/", location.href).origin;
    if (url.origin !== backend && url.origin !== location.origin) return false;
    if (/^\/backend-api\/v2\/(providers|models(\/[^/]+)?|conversation)$/.test(url.pathname)) return true;
    const [, provider] = url.pathname.match(/^\/api\/([^/]+)\/(models|(.+\/)?chat\/completions|images\/generations)$/) || [];
    return !!provider && (await engineProviders()).has(decodeURIComponent(provider));
  }

  window.fetch = async function fetch(input, init) {
    const url = new URL(input instanceof Request ? input.url : input, document.baseURI);
    return await forEngine(url) ? engineFetch(new Request(input, init)) : pageFetch.call(window, input, init);
  };

  // The page prefers a WebSocket and a Worker for its backend, and uses
  // fetch() when it cannot have them.
  const refuse = (Class, path) => new Proxy(Class, {
    construct(target, args, newTarget) {
      if (new URL(args[0], document.baseURI).pathname === path) throw new Error("g4f runs in this browser");
      return Reflect.construct(target, args, newTarget);
    },
  });
  window.WebSocket = refuse(WebSocket, "/backend-api/v2/ws");
  window.Worker = refuse(Worker, "/dist/js/api-worker.js");
}
