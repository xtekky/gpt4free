'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { runG4f } = require('../src/engines/g4f');

function makeConfig(baseUrl, overrides = {}) {
  return {
    g4f: {
      baseUrl,
      apiKey: '',
      headers: {},
      model: 'primary',
      fallbackModels: [],
      retries: 2,
      retryDelayMs: 1,
      systemPrompt: '',
      history: 0,
      timeoutMs: 5000,
      maxTokens: 0,
      temperature: undefined,
      stream: true,
      ...overrides,
    },
  };
}

function makeJob(prompt) {
  const controller = new AbortController();
  const appended = [];
  return {
    id: 'test',
    chatId: 'chat',
    prompt,
    options: {},
    signal: controller.signal,
    meta: {},
    appended,
    append(text) {
      appended.push(text);
    },
    notice() {},
    setMeta(patch) {
      Object.assign(this.meta, patch);
    },
  };
}

function makeState() {
  const chat = { history: [], sessions: {} };
  return { getChat: () => chat, scheduleSave: () => {} };
}

function sseBody(text) {
  return `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\ndata: [DONE]\n\n`;
}

async function withServer(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  try {
    return await fn(`http://127.0.0.1:${port}/v1`);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

test('retries a 429 response and then streams the answer', async () => {
  let requests = 0;
  await withServer(
    (req, res) => {
      requests += 1;
      if (requests === 1) {
        res.writeHead(429, { 'Content-Type': 'application/json', 'Retry-After': '0' });
        res.end(JSON.stringify({ error: { message: 'slow down' } }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.end(sseBody('recovered'));
    },
    async (baseUrl) => {
      const job = makeJob('hi');
      await runG4f(job, { config: makeConfig(baseUrl), state: makeState(), logger: { debug() {}, warn() {} } });
      assert.equal(requests, 2);
      assert.equal(job.appended.join(''), 'recovered');
      assert.equal(job.meta.model, 'primary');
    },
  );
});

test('falls back to the next model on a paid-model response', async () => {
  const models = [];
  await withServer(
    (req, res) => {
      let body = '';
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        const parsed = JSON.parse(body);
        models.push(parsed.model);
        if (parsed.model === 'primary') {
          res.writeHead(402, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'paid model required' } }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.end(sseBody('fallback'));
      });
    },
    async (baseUrl) => {
      const job = makeJob('hi');
      const config = makeConfig(baseUrl, { fallbackModels: ['secondary'] });
      await runG4f(job, { config, state: makeState(), logger: { debug() {}, warn() {} } });
      assert.deepEqual(models, ['primary', 'secondary']);
      assert.equal(job.appended.join(''), 'fallback');
      assert.equal(job.meta.model, 'secondary');
    },
  );
});

test('does not retry authentication failures', async () => {
  let requests = 0;
  await withServer(
    (req, res) => {
      requests += 1;
      res.writeHead(401, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'bad key' } }));
    },
    async (baseUrl) => {
      const job = makeJob('hi');
      await assert.rejects(
        runG4f(job, { config: makeConfig(baseUrl), state: makeState(), logger: { debug() {}, warn() {} } }),
        /HTTP 401/,
      );
      assert.equal(requests, 1);
    },
  );
});
