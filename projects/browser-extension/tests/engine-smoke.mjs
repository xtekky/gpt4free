// Runs the extension in Chrome against fake sites which allow no CORS.
//   PUPPETEER=<folder with puppeteer installed> node tests/engine-smoke.mjs
// With a built engine/ it also chats through g4f itself.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { gzipSync } from "node:zlib";

const extension = resolve(import.meta.dirname, "..");
const puppeteer = createRequire(resolve(process.env.PUPPETEER || ".", "package.json"))("puppeteer");
const pause = (ms) => new Promise((done) => setTimeout(done, ms));
const seen = [];

const site = http.createServer(async (req, res) => {
  let body = "";
  for await (const chunk of req) body += chunk;
  seen.push({ url: req.url, method: req.method, headers: req.headers, body, at: Date.now() });
  const json = (data, status = 200, headers = {}) => {
    res.writeHead(status, { "content-type": "application/json", ...headers });
    res.end(JSON.stringify(data));
  };
  const path = req.url.split("?")[0];
  if (path === "/") { // the real page: passes the "browser check"
    res.writeHead(200, { "content-type": "text/html" });
    return res.end("<script>document.cookie='cf_clearance=yes; path=/'</script>");
  }
  if (path === "/echo") return json({ body, headers: req.headers }, 200, { "set-cookie": ["sid=abc; HttpOnly; Path=/", "b=2; Path=/"] });
  if (path === "/redirect") { res.writeHead(302, { location: "http://127.0.0.1:1/elsewhere" }); return res.end(); }
  if (path === "/empty") { res.writeHead(204); return res.end(); }
  if (path === "/gzip") { res.writeHead(200, { "content-encoding": "gzip" }); return res.end(gzipSync("ü".repeat(200000))); }
  if (path === "/checked") {
    if (!/cf_clearance=yes/.test(req.headers.cookie || "")) return json({}, 403, { "cf-mitigated": "challenge" });
    return json({ passed: true });
  }
  if (path === "/stream") {
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.on("close", () => seen.push({ closed: path, early: !res.writableEnded }));
    for (let i = 0; i < (req.url.includes("long") ? 100 : 4); i++) { res.write(`data: ${i}\n\n`); await pause(200); }
    return res.end();
  }
  if (path === "/v1/models") return json({ object: "list", data: [{ id: "m" }] });
  if (path === "/v1/chat/completions") {
    const words = `echo ${JSON.parse(body).messages.at(-1).content}`.split(" ");
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const word of words) {
      res.write(`data: ${JSON.stringify({ id: "1", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, delta: { content: `${word} ` }, finish_reason: null }] })}\n\n`);
      await pause(100);
    }
    return res.end(`data: ${JSON.stringify({ id: "1", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`);
  }
  json({ error: "not found" }, 404);
});
await new Promise((done) => site.listen(Number(process.env.PORT || 8080), "127.0.0.1", done)); // 8080: the Custom provider's default
const origin = `http://localhost:${site.address().port}`;

const browser = await puppeteer.launch({
  headless: !process.env.HEADFUL, pipe: true, protocolTimeout: 90000, enableExtensions: [extension],
  args: ["--no-sandbox", ...(process.env.CHROME_ARGS || "").split(" ").filter(Boolean)],
});
let failures = 0;
async function check(name, run) {
  const start = Date.now();
  try {
    await run();
    console.log(`PASS: ${name} (${Date.now() - start} ms)`);
  } catch (error) {
    failures++;
    console.log(`FAIL: ${name}: ${error.stack || error}`);
  }
}

try {
  const target = await browser.waitForTarget((t) => t.type() === "service_worker" && t.url().endsWith("background/service-worker.js"));
  const id = new URL(target.url()).host;
  const page = await browser.newPage();
  // The same module as in the service worker, in a page where it can be called.
  await page.goto(`chrome-extension://${id}/engine/engine.html`);
  if (process.env.VERBOSE) {
    page.on("console", (msg) => console.log("  page:", msg.text()));
    await page.evaluate(() => {
      const send = chrome.debugger.sendCommand.bind(chrome.debugger);
      chrome.debugger.sendCommand = async (target, method, params) => {
        console.log(">", method, JSON.stringify(params).slice(0, 300));
        try {
          const result = await send(target, method, params);
          console.log("<", method, JSON.stringify(result).slice(0, 200));
          return result;
        } catch (error) { console.log("!", method, error.message); throw error; }
      };
      chrome.debugger.onEvent.addListener((_, method, params) => {
        if (/^Fetch|bindingCalled|ExtraInfo/.test(method)) console.log("*", method, params.networkId || params.requestId, params.responseStatusCode, JSON.stringify(params.responseHeaders || params.headers || "").slice(0, 400));
      });
    });
  }
  await page.evaluate(async () => { window.lib = await import("/lib/page-fetch.js"); });
  const call = (url, init) => page.evaluate(async (url, init) => {
    const response = await window.lib.pageFetch(url, { ...init, body: init?.body && new TextEncoder().encode(init.body) });
    return { status: response.status, headers: [...response.headers], cookies: response.headers.getSetCookie(), text: await response.text() };
  }, origin + url, init);

  await check("POST with the provider's own Origin, Referer and Cookie", async () => {
    const answer = await call("/echo", { method: "POST", body: "hällo", headers: [["Origin", "https://chat.example"],
      ["Referer", "https://chat.example/a"], ["Cookie", "own=1"], ["Authorization", "Bearer k"], ["User-Agent", "python"]] });
    const { body, headers } = JSON.parse(answer.text);
    assert.equal(answer.status, 200);
    assert.equal(body, "hällo");
    assert.equal(headers.origin, "https://chat.example");
    assert.equal(headers.referer, "https://chat.example/a");
    assert.equal(headers.authorization, "Bearer k");
    assert.match(headers.cookie, /own=1/);
    assert.match(headers["user-agent"], /Mozilla/);
    assert.equal(headers["x-g4f-request"], undefined);
    assert.deepEqual(answer.cookies, ["sid=abc; HttpOnly; Path=/", "b=2; Path=/"]);
  });
  await check("the site is not loaded, its cookies are sent", async () => {
    const { headers } = JSON.parse((await call("/echo")).text);
    assert.match(headers.cookie, /sid=abc/);
    assert.equal(seen.some(({ url }) => url === "/"), false);
  });
  await check("redirects are returned", async () => {
    const answer = await call("/redirect");
    assert.equal(answer.status, 302);
    assert.equal(new Map(answer.headers).get("location"), "http://127.0.0.1:1/elsewhere");
  });
  await check("204, 404 and a large compressed body", async () => {
    assert.equal((await call("/empty")).status, 204);
    assert.equal((await call("/nothing")).status, 404);
    assert.equal((await call("/gzip")).text, "ü".repeat(200000));
  });
  await check("streams arrive piece by piece", async () => {
    const times = await page.evaluate(async (url) => {
      const reader = (await window.lib.pageFetch(url)).body.getReader();
      const times = [];
      while (!(await reader.read()).done) times.push(performance.now());
      return times;
    }, `${origin}/stream`);
    assert.ok(times.length >= 4 && times.at(-1) - times[0] > 400, String(times));
  });
  await check("abort ends the request at the site", async () => {
    await page.evaluate(async (url) => {
      const abort = new AbortController();
      const response = await window.lib.pageFetch(url, { signal: abort.signal });
      const reader = response.body.getReader();
      await reader.read();
      abort.abort();
      await reader.read().then(() => { throw new Error("not aborted"); }, () => {});
    }, `${origin}/stream?long`);
    await pause(500);
    assert.ok(seen.some(({ closed, early }) => closed && early));
  });
  await check("parallel requests share one tab", async () => {
    const answers = await Promise.all(Array.from({ length: 20 }, (_, i) => call(`/echo?${i}`, { method: "POST", body: `n${i}` })));
    answers.forEach((answer, i) => assert.equal(JSON.parse(answer.text).body, `n${i}`));
    assert.equal(await page.evaluate(async () => (await chrome.tabs.query({ url: "http://localhost/*" })).length), 1);
  });
  await check("a browser check is passed in a tab of its own, streams go on", async () => {
    const stream = call("/stream");
    assert.deepEqual(JSON.parse((await call("/checked")).text), { passed: true });
    assert.match((await stream).text, /data: 3/);
    assert.equal(await page.evaluate(async () => (await chrome.tabs.query({ url: "http://localhost/*" })).length), 1);
  });
  await check("a server that is down is an error", async () => {
    await assert.rejects(page.evaluate(() => window.lib.pageFetch("http://localhost:9/x").then((r) => r.text())), /localhost:9/);
  });
  await page.close();

  if (existsSync(join(extension, "engine", "g4f.wasm"))) {
    const options = await browser.newPage();
    options.on("console", (msg) => process.env.VERBOSE && console.log("  options:", msg.text()));
    await options.goto(`chrome-extension://${id}/options/options.html`);
    const send = (message) => options.evaluate((message) => chrome.runtime.sendMessage(message), message);
    await options.evaluate(async () => {
      const { saveSettings } = await import("/lib/storage.js");
      await saveSettings({ engine: "browser", provider: "Custom", model: "m", apiKey: "k" });
    });
    await check("g4f starts in the browser", async () => {
      assert.deepEqual(await send({ type: "g4f:health" }), { ok: true, status: 200 });
    });
    await check("providers", async () => {
      const answer = await send({ type: "g4f:providers" });
      assert.ok(answer.ok && answer.data.length > 5, JSON.stringify(answer).slice(0, 300));
    });
    if (process.env.VERBOSE) {
      const engine = await browser.waitForTarget((t) => t.url().endsWith("engine/engine.html"));
      (await engine.asPage()).on("console", (msg) => console.log("  g4f:", msg.text()));
    }
    const chat = (content, overrides = {}) => options.evaluate((content, overrides) => new Promise((resolve) => {
      const streamId = String(Math.random());
      const port = chrome.runtime.connect({ name: `g4f:${streamId}` });
      let pieces = 0, text = "", first = 0;
      port.onMessage.addListener((msg) => {
        if (msg.type === "g4f:stream:chunk") { pieces++; text = msg.full; first ||= Date.now(); } else resolve({ pieces, text, error: msg.error, streamed: Date.now() - first });
      });
      chrome.runtime.sendMessage({ type: "g4f:chat", streamId, messages: [{ role: "user", content }], overrides });
    }), content, overrides);
    await check("streamed chat through g4f", async () => {
      const answer = await chat("one two wörld");
      assert.equal(answer.error, undefined);
      assert.equal(answer.text.trim(), "echo one two wörld");
      assert.ok(answer.pieces >= 3);
      assert.ok(answer.streamed >= 200, `all pieces came within ${answer.streamed} ms`); // sent over 400 ms
    });
    await check("the log terminal shows server and requests in color", async () => {
      const logs = await browser.newPage();
      await logs.goto(`chrome-extension://${id}/logs/logs.html`);
      const row = (text) => logs.waitForFunction((text) => [...document.querySelectorAll(".line")]
        .find((line) => line.textContent.includes(text))?.innerHTML, { timeout: 10000 }, text).then((handle) => handle.jsonValue());
      assert.match(await row(`POST ${origin}/v1/chat/completions 200`), /c-magenta">POST.*c-cyan">http.*c-green">200/);
      await row("Starting g4f");
      await chat("live line");
      assert.match(await row("/chat/completions"), /c-/);
      if (process.env.SCREENSHOT) await logs.screenshot({ path: process.env.SCREENSHOT });
      await logs.close();
    });
    await check("a stopped service worker comes back", async () => {
      const tabs = () => options.evaluate(async () => (await chrome.tabs.query({ url: "http://localhost/*" })).length);
      const before = await tabs();
      const worker = await browser.waitForTarget((t) => t.type() === "service_worker" && t.url().includes(id));
      await (await worker.worker()).close();
      await pause(500);
      const answer = await chat("again");
      assert.equal(answer.text.trim(), "echo again", JSON.stringify(answer));
      assert.equal(await tabs(), before); // the old worker's tab was closed
    });
    for (const spec of (process.env.LIVE || "").split(",").filter(Boolean)) { // Provider:model
      const [provider, ...model] = spec.split(":");
      await check(`live ${spec}`, async () => {
        await options.evaluate(async (provider, model) => {
          const { saveSettings } = await import("/lib/storage.js");
          await saveSettings({ provider, model, apiKey: "" });
        }, provider, model.join(":"));
        const answer = await chat("Reply with exactly: pong");
        console.log("  ", JSON.stringify(answer).slice(0, 300));
        assert.ok(answer.text);
      });
    }
  } else {
    console.log("SKIP: g4f itself (engine/ is not built)");
  }
} finally {
  await browser.close();
  site.close();
  site.closeAllConnections();
}
process.exit(failures ? 1 : 0);
