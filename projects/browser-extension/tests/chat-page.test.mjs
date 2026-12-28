import assert from "node:assert/strict";
import test from "node:test";
import { chatPageFetch, isChatPage } from "../lib/chat-page.js";

const page = "https://g4f.dev/backend-api/v2";
const reply = (data, type = "application/json") => new Response(typeof data === "string" ? data : JSON.stringify(data), { headers: { "content-type": type } });

/** Calls the page's side with an engine that records what it is sent. */
async function call(url, init, answer) {
  const sent = [];
  const response = await chatPageFetch(async (url, init) => {
    sent.push({ url, ...init, body: init.body && JSON.parse(new TextDecoder().decode(init.body)) });
    return answer;
  })(url, init);
  return { response, sent };
}
const converse = (request, answer = reply("", "text/event-stream"), headers = []) => call(`${page}/conversation`, {
  method: "POST", headers: [["content-type", "application/json"], ...headers],
  body: new TextEncoder().encode(JSON.stringify(request)),
}, answer);

test("providers and models in the GUI's format", async () => {
  const { response } = await call(`${page}/providers`, {}, reply([{ id: "KiloCode", label: null }]));
  const list = await response.json();
  assert.deepEqual(list.map(({ name, label }) => [name, label]), [["AnyProvider", "Auto"], ["KiloCode", "KiloCode"]]);
  const models = await call(`${page}/models/KiloCode`, {}, reply({ data: [{ id: "a" }, { id: "b", tags: ["vision"] }] }));
  assert.equal(models.sent[0].url, "http://g4f.localhost/api/KiloCode/models");
  assert.deepEqual(await models.response.json(), [{ label: "a", default: true, tags: [], id: "a" }, { label: "b", default: false, tags: ["vision"], id: "b" }]);
  assert.equal((await call(`${page}/models/AnyProvider`, {}, reply({ data: [] }))).sent[0].url, "http://g4f.localhost/v1/models");
});

test("an answer becomes the GUI's events, also when split anywhere", async () => {
  const chunk = (delta, more = {}) => `data: ${JSON.stringify({ model: "m", provider: "P", choices: [{ delta, finish_reason: null }], ...more })}\n\n`;
  const bytes = new TextEncoder().encode(chunk({ reasoning: "hm" }) + chunk({ content: "wörld" })
    + chunk({}, { conversation: { id: 1 }, usage: { total_tokens: 3 }, choices: [{ delta: {}, finish_reason: "stop" }] }) + "data: [DONE]\n\n");
  const body = new ReadableStream({ start(c) { for (const byte of bytes) c.enqueue(Uint8Array.of(byte)); c.close(); } });
  const { response } = await converse({ provider: "P", messages: [] }, new Response(body));
  const events = (await response.text()).split("\n\n").filter(Boolean).map((line) => JSON.parse(line.slice(6)));
  assert.deepEqual(events, [
    { type: "provider", provider: { name: "P", label: "P", model: "m" } },
    { type: "reasoning", token: "hm" }, { type: "content", content: "wörld" },
    { type: "conversation", conversation: { P: { id: 1 } } },
    { type: "usage", usage: { total_tokens: 3 } }, { type: "finish", finish: { reason: "stop" } },
  ]);
});

test("errors reach the page", async () => {
  const { response } = await converse({ messages: [] }, reply('data: {"error":{"message":"no"}}\n\n'));
  assert.match(await response.text(), /"type":"error".*"message":"no"/);
  const failed = await converse({ messages: [] }, new Response('{"error":{"message":"bad"}}', { status: 500 }));
  assert.equal(failed.response.status, 500);
});

test("GUI fields and the g4f.dev login stay here, provider keys do not", async () => {
  const login = [["authorization", "Bearer session.jwt"], ["x-g4f-session", "session.jwt"]];
  const { sent } = await converse({ provider: "Groq", model: "m", id: "1", prompt: null, action: "next", ignored: [],
    messages: [{ role: "user", content: "x" }], api_key: "session.jwt" }, undefined, login);
  assert.equal(sent[0].url, "http://g4f.localhost/api/Groq/chat/completions");
  assert.deepEqual(sent[0].headers, [["content-type", "application/json"]]);
  assert.deepEqual(sent[0].body, { model: "m", messages: [{ role: "user", content: "x" }], stream: true });
  const own = await converse({ messages: [], api_key: { Groq: "gsk_1", Nvidia: "session.jwt", Puter: null, Ollama: "g4f_x" } }, undefined, login);
  assert.equal(own.sent[0].url, "http://g4f.localhost/v1/chat/completions");
  assert.deepEqual(own.sent[0].body.api_key, { Groq: "gsk_1" });
  const direct = await call("https://g4f.dev/api/Groq/chat/completions", { method: "POST", headers: login, body: new TextEncoder().encode("{}") }, reply({}));
  assert.deepEqual(direct.sent[0].headers, [["content-type", "application/json"]]);
});

test("attached images go to the model, other files are refused", async () => {
  const form = (type, name) => {
    const data = new FormData();
    data.append("files", new File(["abc"], name, { type }));
    data.append("json", JSON.stringify({ messages: [{ role: "user", content: "what?" }] }));
    return new Request("http://x", { method: "POST", body: data });
  };
  const upload = async (request) => call(`${page}/conversation`, {
    method: "POST", headers: [...request.headers], body: new Uint8Array(await request.arrayBuffer()),
  }, reply(""));
  const { sent } = await upload(form("image/png", "a.png"));
  assert.deepEqual(sent[0].body.messages[0].content, [{ type: "text", text: "what?" }, { type: "image_url", image_url: { url: "data:image/png;base64,YWJj" } }]);
  await assert.rejects(upload(form("application/pdf", "a.pdf")), /only images/);
});

test("nothing else of the engine is reachable, and only from the chat page", async () => {
  for (const path of ["/v1/upload_cookies", "/browser", "/logs", "/backend-api/v2/files/1", "/api/logs/1/request-body", "/mcp"]) {
    const { response, sent } = await call(`https://g4f.dev${path}`, { method: "GET" }, reply({}));
    assert.equal(response.status, 404, path);
    assert.equal(sent.length, 0);
  }
  assert.ok(isChatPage({ url: "https://g4f.dev/chat/" }) && isChatPage({ url: "https://g4f.dev/de/chat/index.html" }));
  for (const url of ["https://g4f.dev/", "https://evil.example/chat/", "https://g4f.dev.evil.example/chat/", undefined]) assert.ok(!isChatPage({ url }));
});
