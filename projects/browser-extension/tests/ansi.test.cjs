const assert = require("node:assert/strict");
const test = require("node:test");

const load = () => import("../logs/ansi.js");
const find = (parts, text) => parts.find((part) => part.text === text)?.className;

test("ANSI colors become classes and disappear from the text", async () => {
  const { colorize, stripAnsi } = await load();
  const line = "\x1b[32mINFO\x1b[0m:  \x1b[1;31mbad\x1b[0m \x1b[38;5;200mpink\x1b[0m\x1b[2K";
  const parts = colorize(line);
  assert.equal(parts.map((part) => part.text).join(""), "INFO:  bad pink");
  assert.equal(stripAnsi(line), "INFO:  bad pink");
  assert.equal(find(parts, "INFO"), "c-green");
  assert.equal(find(parts, "bad"), "c-red bold");
});

test("plain lines are colored by content, without losing text", async () => {
  const { colorize } = await load();
  const line = "POST https://api.example/v1/chat 429 (812 ms)";
  const parts = colorize(line);
  assert.equal(parts.map((part) => part.text).join(""), line);
  assert.equal(find(parts, "POST"), "c-magenta");
  assert.equal(find(parts, "https://api.example/v1/chat"), "c-cyan");
  assert.equal(find(parts, "429"), "c-yellow");
  assert.equal(find(colorize("ERROR:g4f.api:x"), "ERROR"), "c-red bold");
});

test("severity", async () => {
  const { severity } = await load();
  assert.equal(severity({ kind: "out", text: "RuntimeError: no" }), "error");
  assert.equal(severity({ kind: "request", text: "GET https://a/ 500 (3 ms)" }), "warning");
  assert.equal(severity({ kind: "out", text: "INFO:     POST /v1/chat" }), "");
});
