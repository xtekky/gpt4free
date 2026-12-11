'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { ENGINES } = require('../src/engines');
const { JobManager } = require('../src/jobs');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(predicate, timeoutMs = 1000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await sleep(5);
  }
  throw new Error('timed out waiting for condition');
}

function harness(overrides = {}) {
  const messages = [];
  const typing = [];
  const chat = { history: [], sessions: {}, model: null, cwd: null, updatedAt: 0 };
  const sender = {
    async send(chatId, text) {
      messages.push({ chatId, text });
    },
    async setTyping(chatId, on) {
      typing.push({ chatId, on });
    },
  };
  const state = {
    getChat: () => chat,
    scheduleSave: () => {},
  };
  const config = {
    maxJobs: 1,
    maxJobsPerChat: 1,
    maxOutputChars: 10_000,
    streamMode: 'append',
    streamFlushMs: 5,
    streamChunkChars: 50,
    startNotices: false,
    killGraceMs: 10,
    ...overrides,
  };
  const logger = {
    info: () => {},
    warn: () => {},
    error: () => {},
    debug: () => {},
    trace: () => {},
  };
  const manager = new JobManager({ config, logger, state, sender });
  return { manager, messages, typing, chat };
}

test('a job streams output and completes', async () => {
  const original = ENGINES.g4f;
  ENGINES.g4f = async (job) => {
    job.append('hello ');
    await sleep(20);
    job.append('world');
  };
  try {
    const { manager, messages } = harness();
    const job = manager.submit({ engine: 'g4f', prompt: 'hi', chatId: 'c1' });
    await waitFor(() => job.finished);
    await waitFor(() => messages.length >= 2);
    assert.equal(job.status, 'done');
    assert.match(messages.map((entry) => entry.text).join('\n'), /hello/);
    assert.match(messages.map((entry) => entry.text).join('\n'), /world/);
    assert.equal(messages[0].chatId, 'c1');
  } finally {
    ENGINES.g4f = original;
  }
});

test('maxJobs queues and stop wildcards cancels queued and running jobs', async () => {
  const original = ENGINES.g4f;
  ENGINES.g4f = async (job) => {
    job.append('partial');
    await new Promise((resolve) => {
      if (job.signal.aborted) return resolve();
      job.signal.addEventListener('abort', resolve, { once: true });
    });
    throw new Error('aborted');
  };
  try {
    const { manager, messages } = harness();
    const first = manager.submit({ engine: 'g4f', prompt: 'first', chatId: 'c1' });
    await waitFor(() => first.status === 'running');
    const second = manager.submit({ engine: 'g4f', prompt: 'second', chatId: 'c1' });
    assert.equal(second.status, 'queued');

    const result = manager.stop('g4f/*', 'c1');
    assert.deepEqual(result.stopped.sort(), ['g4f-1', 'g4f-2']);
    await waitFor(() => first.finished && second.finished);
    await waitFor(() => messages.some((entry) => /stopped/.test(entry.text)));
    assert.equal(first.status, 'cancelled');
    assert.equal(second.status, 'cancelled');
    assert.match(messages.map((entry) => entry.text).join('\n'), /stopped/);
  } finally {
    ENGINES.g4f = original;
  }
});

test('streamMode final holds text until the job ends', async () => {
  const original = ENGINES.g4f;
  let release;
  ENGINES.g4f = async (job) => {
    job.append('final only');
    await new Promise((resolve) => { release = resolve; });
  };
  try {
    const { manager, messages } = harness({ streamMode: 'final' });
    const job = manager.submit({ engine: 'g4f', prompt: 'hi', chatId: 'c1' });
    await waitFor(() => typeof release === 'function');
    await sleep(25);
    assert.equal(messages.length, 0);
    release();
    await waitFor(() => job.finished);
    await waitFor(() => messages.length === 1);
    assert.match(messages[0].text, /final only/);
  } finally {
    ENGINES.g4f = original;
  }
});
