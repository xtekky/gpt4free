// Sockets for the compiled server. It listens on one of them, where every
// Worker request arrives as HTTP/1.1; what it connects to is parsed the same
// way and sent with fetch(), which also does TLS.
const FIRST = 1000;
const EAGAIN = 6, EBADF = 8, ECONNREFUSED = 14, ECONNRESET = 15; // Emscripten's
const POLLIN = 1, POLLOUT = 4, POLLHUP = 16, POLLNVAL = 32;
const HIGH_WATER = 1 << 20;
const IDLE_MS = 30000;

const encoder = new TextEncoder();
const latin1 = new TextDecoder("latin1");

function concat(a, b) {
  const out = new Uint8Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

/** HTTP/1.1 message -> onHead(first line, headers), onBody(bytes), onEnd(). */
class Parser {
  constructor(handlers, bodyless = () => false) {
    Object.assign(this, handlers);
    this.bodyless = bodyless;
    this.buffer = new Uint8Array();
    this.state = "head";
  }

  line() {
    const end = this.buffer.indexOf(10);
    if (end < 0) return null;
    const text = latin1.decode(this.buffer.subarray(0, end)).replace(/\r$/, "");
    this.buffer = this.buffer.subarray(end + 1);
    return text;
  }

  push(bytes) {
    if (this.state === "end") return;
    this.buffer = this.buffer.length ? concat(this.buffer, bytes) : bytes;
    for (;;) {
      if (this.state === "head") {
        if (this.lines === undefined) this.lines = [];
        const line = this.line();
        if (line === null) return;
        if (line !== "") { this.lines.push(line); continue; }
        if (!this.lines.length) continue;
        this.head();
        if (this.state === "end") return;
      } else if (this.state === "size") {
        const line = this.line();
        if (line === null) return;
        this.left = parseInt(line, 16);
        if (Number.isNaN(this.left)) throw new Error("invalid chunk size");
        this.state = this.left ? "chunk" : "trailer";
      } else if (this.state === "trailer") {
        const line = this.line();
        if (line === null) return;
        if (line === "") return this.finish();
      } else if (this.state === "gap") {
        if (this.line() === null) return;
        this.state = "size";
      } else {
        if (!this.buffer.length) return;
        const part = this.buffer.subarray(0, this.left);
        this.buffer = this.buffer.subarray(part.length);
        this.left -= part.length;
        this.onBody(part);
        if (!this.left) {
          if (this.state === "body") return this.finish();
          this.state = "gap";
        }
      }
    }
  }

  head() {
    const first = this.lines[0];
    const headers = this.lines.slice(1).map(line => {
      const colon = line.indexOf(":");
      return [line.slice(0, colon).trim(), line.slice(colon + 1).trim()];
    });
    const value = name => headers.find(([key]) => key.toLowerCase() === name)?.[1];
    this.onHead(first, headers);
    const length = value("content-length");
    if (this.bodyless(first)) return this.finish();
    if (/chunked/i.test(value("transfer-encoding") || "")) this.state = "size";
    else if (length !== undefined || !first.startsWith("HTTP/")) {
      this.left = Number(length || 0);
      if (!this.left) return this.finish();
      this.state = "body";
    } else {
      this.left = Infinity; // up to the end of the connection
      this.state = "body";
    }
  }

  finish() {
    if (this.state === "end") return;
    this.state = "end";
    this.onEnd();
  }
}

export class Sockets {
  constructor({ fetch: send = (...args) => fetch(...args) } = {}) {
    this.fetch = send;
    this.open = new Map();
    this.free = [];
    this.next = FIRST;
    this.names = [];
    this.waiting = new Set();
    this.active = 0; // requests being served
    this.listening = new Promise(resolve => { this.onListen = resolve; });
    this.failures = new Set();
    this.aborted = new Promise((_, reject) => { this.failures.add(reject); });
    this.aborted.catch(() => {});
  }

  /** The program has ended: fail everything that waits for it. */
  abort(error) {
    for (const fail of this.failures) fail(error);
    this.failures.clear();
  }

  /** Leave the program suspended for good, with nothing referring to it: it
   *  has no end of its own, and its memory is only freed as garbage. */
  stop() {
    this.stopped = true;
    for (const check of this.waiting) clearTimeout(check.timer);
    this.waiting.clear();
    this.failures.clear();
    this.open.clear();
    this.listener = null;
  }

  // ---- called from wasm; negative results are errno values ----
  add(entry) {
    const fd = this.free.pop() ?? this.next++;
    this.open.set(fd, { chunks: [], ended: false, ...entry });
    return fd;
  }

  socket() { return this.add({}); }

  listen(fd) {
    this.listener = this.open.get(fd);
    this.listener.pending = [];
    this.onListen();
    return 0;
  }

  resolve(name) { // 10.x.x.x stands for the name until connect()
    let index = this.names.indexOf(name);
    if (index < 0) index = this.names.push(name) - 1;
    return 0x0a000001 + index;
  }

  events(fd, wanted) {
    const entry = this.open.get(fd);
    if (!entry) return POLLNVAL;
    if (entry.pending) return entry.pending.length ? wanted & POLLIN : 0;
    let found = 0;
    if (entry.chunks.length || entry.ended) found |= wanted & POLLIN;
    if (!entry.full?.() || entry.ended) found |= wanted & POLLOUT;
    if (entry.gone) found |= POLLHUP;
    return found;
  }

  wake() {
    for (const check of [...this.waiting]) check();
  }

  /** Waits until ready() is truthy or the timeout is over. With no request
   *  to serve only a new one counts, so that an idle server costs nothing. */
  until(ready, timeout) {
    if (this.stopped) return new Promise(() => {});
    const value = ready();
    if (value || timeout === 0) return value;
    return new Promise(resolve => {
      let expired = false;
      const done = result => {
        clearTimeout(check.timer);
        this.waiting.delete(check);
        resolve(result);
      };
      const check = () => {
        const result = ready();
        if (result || (expired && this.active)) done(result);
      };
      this.waiting.add(check);
      if (timeout > 0) check.timer = setTimeout(() => { expired = true; check(); }, timeout);
    });
  }

  async poll(fds, timeout) {
    const now = () => fds.map(([fd, wanted]) => this.events(fd, wanted));
    await this.until(() => now().some(Boolean), timeout);
    return now();
  }

  async accept(fd, nonblocking, timeout) {
    const { pending } = this.open.get(fd) ?? {};
    if (!pending) return -EBADF;
    await this.until(() => pending.length, nonblocking ? 0 : timeout || -1);
    return pending.shift() ?? -EAGAIN;
  }

  async recv(fd, length, nonblocking, timeout) {
    const entry = this.open.get(fd);
    if (!entry) return -EBADF;
    await this.until(() => entry.chunks.length || entry.ended, nonblocking ? 0 : timeout || -1);
    if (!entry.chunks.length) {
      if (entry.error) return -ECONNRESET;
      return entry.ended ? new Uint8Array() : -EAGAIN;
    }
    const [first] = entry.chunks;
    const part = first.subarray(0, length);
    if (part.length < first.length) entry.chunks[0] = first.subarray(part.length);
    else entry.chunks.shift();
    entry.onRead?.();
    return part;
  }

  send(fd, bytes) {
    const entry = this.open.get(fd);
    if (!entry?.onSend) return -EBADF;
    if (entry.gone) return -ECONNRESET;
    entry.onSend(bytes);
    return bytes.length;
  }

  shutdown(fd) { this.open.get(fd)?.onClose?.(); }

  close(fd) {
    const entry = this.open.get(fd);
    if (!entry) return;
    this.open.delete(fd);
    this.free.push(fd);
    entry.onClose?.();
    entry.onDiscard?.();
  }

  // ---- incoming: a Worker Request becomes a connection ----
  // onDone is called when the answer is complete, or given up; onIdle when
  // the client has taken nothing for IDLE_MS. It may be gone: the runtime does
  // not always tell.
  async serve(request, onDone, onIdle) {
    await this.listening;
    const url = new URL(request.url);
    const body = request.body ? new Uint8Array(await request.arrayBuffer()) : new Uint8Array();
    const skip = new Set(["connection", "content-length", "transfer-encoding", "host", "expect"]);
    const head = [`${request.method} ${url.pathname}${url.search} HTTP/1.1`, `host: ${url.host}`,
      ...[...request.headers].filter(([name]) => !skip.has(name)).map(([k, v]) => `${k}: ${v}`),
      `content-length: ${body.length}`, "connection: close", "", ""].join("\r\n");
    this.active++;
    return new Promise((resolve, reject) => {
      const fail = error => {
        reject(error);
        controller?.error(error);
        controller = null;
        finish();
      };
      this.failures.add(fail);
      let controller;
      let queued = 0;
      let answered = false;
      let finished = false;
      let idle;
      const busy = () => {
        clearTimeout(idle);
        if (!finished && onIdle) idle = setTimeout(onIdle, IDLE_MS);
      };
      const entry = { chunks: [encoder.encode(head)], ended: false };
      if (body.length) entry.chunks.push(body);
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(idle);
        this.failures.delete(fail);
        this.active--;
        this.wake();
        onDone?.();
      };
      const parser = new Parser({
        onHead: (line, headers) => {
          const status = Number(line.split(" ")[1]);
          const out = new Headers();
          for (const [name, value] of headers) {
            if (!/^(connection|transfer-encoding|keep-alive)$/i.test(name)) out.append(name, value);
          }
          answered = true;
          const empty = request.method === "HEAD" || [101, 204, 205, 304].includes(status);
          const stream = empty ? null : new ReadableStream({
            start: c => { controller = c; },
            pull: () => { queued = 0; busy(); this.wake(); },
            cancel: () => { controller = null; entry.gone = entry.ended = true; finish(); }
          });
          resolve(new Response(stream, { status, headers: out }));
        },
        onBody: bytes => {
          queued += bytes.length;
          controller?.enqueue(bytes.slice());
        },
        onEnd: () => { controller?.close(); controller = null; }
      }, line => request.method === "HEAD" || [101, 204, 304].includes(Number(line.split(" ")[1])));
      entry.full = () => queued > HIGH_WATER;
      entry.onSend = bytes => parser.push(bytes);
      entry.onClose = () => {
        if (!answered) resolve(new Response("The server closed the connection", { status: 502 }));
        else if (parser.left === Infinity) parser.finish();
        else if (parser.state !== "end") controller?.error(new Error("connection closed early"));
        controller = null;
        finish();
      };
      request.signal?.addEventListener("abort", () => {
        entry.gone = entry.ended = true;
        this.wake();
        finish(); // nobody waits for the answer any more
      });
      const fd = this.add({});
      this.open.set(fd, entry);
      this.listener.pending.push(fd);
      busy();
      this.wake();
    });
  }

  // ---- outgoing: a connection becomes fetch() ----
  connect(fd, address, port) {
    const entry = this.open.get(fd);
    if (!entry) return -EBADF;
    const name = address >>> 24 === 10 ? this.names[address - 0x0a000001]
      : [24, 16, 8, 0].map(shift => (address >>> shift) & 255).join(".");
    if (!name) return -ECONNREFUSED;
    const abort = new AbortController();
    const body = [];
    let first, headers;
    const parser = new Parser({
      onHead: (line, list) => { first = line; headers = list; },
      onBody: bytes => body.push(bytes.slice()),
      onEnd: () => {
        const [method, target] = first.split(" ");
        const host = headers.find(([key]) => key.toLowerCase() === "host")?.[1] || `${name}:${port}`;
        const url = target.includes("://") ? target
          : `${entry.secure ? "https" : "http"}://${host}${target}`;
        this.exchange(entry, method, url, headers, body, abort.signal);
      }
    });
    entry.onSend = bytes => parser.push(bytes);
    entry.onDiscard = () => { entry.discarded = true; abort.abort(); entry.onRead?.(); };
    return 0;
  }

  tls(fd) { this.open.get(fd).secure = true; return 0; }

  async exchange(entry, method, url, headers, body, signal) {
    const push = bytes => { entry.chunks.push(bytes); this.wake(); };
    try {
      const skip = /^(host|connection|content-length|transfer-encoding|accept-encoding|expect)$/i;
      const response = await this.fetch(url, {
        method,
        headers: headers.filter(([name]) => !skip.test(name)),
        body: ["GET", "HEAD"].includes(method) ? undefined : new Blob(body),
        redirect: "manual",
        signal
      });
      // fetch() has decompressed and de-chunked it: ends with the connection.
      const drop = /^(content-encoding|content-length|transfer-encoding|connection|set-cookie)$/i;
      push(encoder.encode([`HTTP/1.1 ${response.status} ${response.statusText || "OK"}`,
        ...[...response.headers].filter(([name]) => !drop.test(name)).map(([k, v]) => `${k}: ${v}`),
        ...response.headers.getSetCookie().map(value => `set-cookie: ${value}`),
        "connection: close", "", ""].join("\r\n")));
      if (response.body) {
        const reader = response.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done || entry.discarded) break;
          if (value.length) push(value);
          while (entry.chunks.length > 64 && !entry.discarded) {
            await new Promise(resolve => { entry.onRead = resolve; });
          }
        }
      }
    } catch (error) {
      if (!entry.discarded) {
        console.warn("fetch", new URL(url).host, String(error));
        entry.error = error;
      }
    }
    entry.ended = true;
    this.wake();
  }
}
