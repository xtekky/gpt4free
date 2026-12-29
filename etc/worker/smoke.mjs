// Runs the built Worker in workerd against a fake OpenAI-compatible upstream.
// MF_ROOT: folder with miniflare installed; BUILD: folder with g4f.mjs/.wasm (default: dist).
import { createRequire } from "node:module";
import { cpSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const { Miniflare, convertV4MiniflareOptions, Response } =
  createRequire(resolve(process.env.MF_ROOT || ".", "package.json"))("miniflare");
const here = import.meta.dirname;
const build = resolve(process.env.BUILD || join(here, "dist"));
const root = mkdtempSync(join(tmpdir(), "g4f-worker-"));
for (const name of ["entry.mjs", "sockets.mjs"]) cpSync(join(here, name), join(root, name));
for (const name of ["g4f.mjs", "g4f.wasm"]) cpSync(join(build, name), join(root, name));

// g4f reads its list of remote providers from g4f.dev.
const list = readFileSync(resolve(process.env.PROVIDERS || join(here, "../../g4f.dev/dist/js/providers.json")));

const seen = [], asked = [];
const pause = ms => new Promise(done => setTimeout(done, ms));
async function upstream(request) {
  const text = await request.text();
  seen.push(`${request.method} ${request.url}`);
  await pause(50);
  if (request.url === "https://g4f.dev/dist/js/providers.json") {
    return new Response(list, { headers: { "content-type": "application/json" } });
  }
  // The Custom provider's own address; g4f ignores base_url in a request.
  if (!request.url.startsWith("http://localhost:8080/v1")) return new Response("{}", { status: 404 });
  if (request.method === "GET") return Response.json({ object: "list", data: [{ id: "m" }] });
  const body = JSON.parse(text);
  asked.push(body.model);
  if (body.model === "slow") return new Response(new ReadableStream({ async start(c) {
    for (let i = 0; i < 5; i++) {
      c.enqueue(new TextEncoder().encode(`data: {"id":"1","choices":[{"index":0,"delta":{"content":"${i} "}}]}\n\n`));
      await pause(400);
    }
    c.close();
  } }), { headers: { "content-type": "text/event-stream" } });
  if (body.model === "hang") {
    if (!body.stream) return new Promise(() => {});
    return new Response(new ReadableStream({ start(c) {
      c.enqueue(new TextEncoder().encode('data: {"id":"1","choices":[{"index":0,"delta":{"content":"first"}}]}\n\n'));
    } }), { headers: { "content-type": "text/event-stream" } });
  }
  if (body.model === "bad") return Response.json({ error: { message: "slow down" } }, { status: 429 });
  const answer = `echo ${body.messages.at(-1).content}`;
  if (!body.stream) return Response.json({
    id: "1", object: "chat.completion", model: "m",
    choices: [{ index: 0, message: { role: "assistant", content: answer }, finish_reason: "stop" }],
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 }
  });
  const events = answer.split(" ").map(word => ({ id: "1", object: "chat.completion.chunk", model: "m",
    choices: [{ index: 0, delta: { content: `${word} ` }, finish_reason: null }] }));
  events.push({ id: "1", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
  return new Response(events.map(e => `data: ${JSON.stringify(e)}\n\n`).join("") + "data: [DONE]\n\n",
    { headers: { "content-type": "text/event-stream" } });
}

const start = bindings => new Miniflare(convertV4MiniflareOptions({
  host: "127.0.0.1", compatibilityDate: "2026-12-01", cf: {}, modulesRoot: root,
  modules: ["entry.mjs", "g4f.mjs", "sockets.mjs", "g4f.wasm"].map(name => ({
    type: name.endsWith(".wasm") ? "CompiledWasm" : "ESModule", path: join(root, name) })),
  bindings,
  durableObjects: { SERVER: { className: "Server", useSQLite: true } },
  outboundService: upstream
}));
// The first provider of the route answers 429, so the second one is used.
const config = `models:
  - name: "my-route"   # as in docs/config-yaml-routing.md
    providers:
      - {provider: Nowhere, model: m}
      - provider: Custom
        model: bad
        condition: "error_count < 3"
      - provider: "Custom"
        model: m
`;
let worker = start({ G4F_API_KEY: "k", G4F_CONFIG_YAML: config });
const key = { authorization: "Bearer k" };

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"}: ${name}${detail ? ` (${detail})` : ""}`);
}
async function get(path, init = { headers: key }) {
  const started = performance.now();
  try {
    const response = await Promise.race([worker.dispatchFetch(`http://x${path}`, init),
      pause(60000).then(() => { throw new Error("no answer in 60 s"); })]);
    return { status: response.status, text: await response.text(), ms: Math.round(performance.now() - started) };
  } catch (error) {
    return { status: 0, text: String(error), ms: Math.round(performance.now() - started) };
  }
}
const chat = (content, { stream = false, model = "m", provider = "Custom" } = {}) => get("/v1/chat/completions", {
  method: "POST", headers: { "content-type": "application/json", authorization: "Bearer k" },
  body: JSON.stringify({ model, provider, api_key: "k", stream,
    messages: [{ role: "user", content }] })
});
// When the words of a slow provider arrive, in ms.
async function live() {
  const response = await fetch(new URL("/v1/chat/completions", await worker.ready), { method: "POST",
    headers: { ...key, "content-type": "application/json" },
    body: JSON.stringify({ model: "slow", provider: "Custom", api_key: "k", stream: true,
      messages: [{ role: "user", content: "x" }] }) });
  const started = performance.now(), times = [];
  for await (const chunk of response.body) {
    if (new TextDecoder().decode(chunk).includes('"content":"')) times.push(Math.round(performance.now() - started));
  }
  return times;
}
// A client that hangs up: over a real connection, so that workerd notices it.
async function leave(stream) {
  const client = new AbortController();
  const url = new URL("/v1/chat/completions", await worker.ready);
  const timer = setTimeout(() => client.abort(), 4000);
  try {
    const response = await fetch(url, { method: "POST", signal: client.signal,
      headers: { ...key, "content-type": "application/json" },
      body: JSON.stringify({ model: "hang", provider: "Custom", api_key: "k", stream,
        messages: [{ role: "user", content: "x" }] }) });
    if (!stream) return false;
    const { value } = await response.body.getReader().read();
    return value?.length > 0;
  } catch { return !stream; } finally { clearTimeout(timer); client.abort(); }
}
function words(text) {
  return text.split("\n").filter(line => line.startsWith("data: {")).map(line => JSON.parse(line.slice(6)))
    .map(event => event.choices?.[0]?.delta?.content || "").join("").trim();
}
const brief = r => `${r.status}, ${r.ms} ms${process.env.VERBOSE ? `: ${r.text.slice(0, 300)}` : ""}`;

try {
  const first = await get("/v1/models");
  check("server starts and lists models", first.status === 200 && JSON.parse(first.text).data.length > 5, brief(first));
  const providers = await get("/v1/providers");
  check("providers", providers.status === 200, brief(providers));
  const missing = await get("/v1/nothing-here");
  check("unknown path is a 404", missing.status === 404, brief(missing));
  const invalid = await get("/v1/chat/completions", { method: "POST",
    headers: { ...key, "content-type": "application/json" }, body: "{}" });
  check("invalid request is a 422", invalid.status === 422, brief(invalid));
  for (const [name, headers] of Object.entries({ "no key": {}, "a wrong key": { authorization: "Bearer x" },
    "a forged marker": { "x-g4f-authenticated": "true" } })) {
    const refused = await Promise.all(["/v1/models", "/logs", "/api/logs"].map(path => get(path, { headers })));
    check(`${name} is refused`, refused.every(r => r.status === 401), refused.map(r => r.status).join(" "));
  }
  const plain = await chat("hello wörld");
  check("chat", plain.status === 200 && JSON.parse(plain.text).choices[0].message.content === "echo hello wörld", brief(plain));
  const stream = await chat("one two three", { stream: true });
  check("streamed chat", stream.status === 200 && words(stream.text) === "echo one two three", brief(stream));
  const limited = await chat("x", { model: "bad" });
  check("upstream 429 is passed on", limited.status === 429, brief(limited));
  asked.length = 0;
  const routed = await chat("by route", { model: "my-route", provider: null });
  check("config.yaml: falls back to the next provider", routed.status === 200
    && JSON.parse(routed.text).choices[0].message.content === "echo by route"
    && asked.join() === "bad,m", `${brief(routed)}, asked for ${asked}`);
  const slow = await live();
  check("chunks are passed on as they arrive", slow.length >= 4 && slow.at(-1) - slow[0] > 1000, slow.join(" "));
  // More than run at the same time: clients that leave must free their places.
  const left = await Promise.all(Array.from({ length: 12 }, (_, i) => leave(i % 2 === 0)));
  const next = await chat("still there");
  check("clients that leave do not block others", left.filter(Boolean).length >= 8 && next.status === 200,
    `${left.filter(Boolean).length} left, ${brief(next)}`);
  const count = Number(process.env.COUNT || 100);
  let wrong = 0, slowest = 0;
  for (let start = 0; start < count; start += 10) {
    const batch = await Promise.all(Array.from({ length: 10 }, (_, i) => {
      const text = `n${start + i} ok`;
      return chat(text, { stream: i % 2 === 0 }).then(r => {
        slowest = Math.max(slowest, r.ms);
        const got = i % 2 === 0 ? words(r.text) : (r.status === 200 && JSON.parse(r.text).choices[0].message.content);
        if (r.status !== 200 || got !== `echo ${text}`) wrong++;
      }).catch(() => { wrong++; });
    }));
  }
  check(`${count} chats, 10 at a time`, wrong === 0, `${wrong} wrong, slowest ${slowest} ms`);
  // Every server start reads the provider list once.
  const starts = seen.filter(line => line.endsWith("/providers.json")).length;
  console.log(`server starts: ${starts}`);
  if (process.env.VERBOSE) console.log([...new Set(seen)].join("\n"));

  await worker.dispose();
  worker = start({});
  const closed = await get("/v1/models", {});
  check("without a key configured nothing is served", closed.status === 503, brief(closed));
  await worker.dispose();
  worker = start({ G4F_PUBLIC: "true" });
  const open = await get("/v1/models", {}), logs = await get("/logs", {});
  check("public: models yes, logs no", open.status === 200 && logs.status === 403, `${open.status} ${logs.status}`);
} finally {
  await worker.dispose();
  rmSync(root, { recursive: true, force: true });
}
process.exit(failures ? 1 : 0);
