'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { runShell } = require('../src/engines/shell');

const posixOnly = { skip: process.platform === 'win32' };

function makeJob(prompt) {
  const job = {
    id: 'shell-test',
    chatId: 'chat',
    prompt,
    signal: new AbortController().signal,
    meta: {},
    output: '',
    cancelRequested: false,
    child: null,
    append(text) {
      this.output += text;
    },
    notice() {},
    setMeta(patch) {
      Object.assign(this.meta, patch);
    },
    attachChild(child) {
      this.child = child;
    },
    detachChild(child) {
      if (this.child === child) this.child = null;
    },
  };
  return job;
}

function makeContext(root, overrides = {}) {
  const config = {
    cwdDefault: root,
    allowedCwds: [root],
    killGraceMs: 1000,
    shell: { enabled: true, bin: '/bin/sh', timeoutMs: 5000, ...overrides },
  };
  const state = {
    getChat: () => ({ cwd: root, sessions: {}, history: [] }),
  };
  const logger = { debug() {}, info() {}, warn() {}, error() {} };
  return { config, state, logger };
}

test('shell engine runs a command in the chat cwd', posixOnly, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-shell-'));
  try {
    const job = makeJob("printf 'hello\\n'");
    await runShell(job, makeContext(root));
    assert.equal(job.output, 'hello\n');
    assert.equal(job.meta.exitCode, 0);
    assert.equal(job.meta.cwd, fs.realpathSync(root));
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('shell engine surfaces stderr and fails on non-zero exit', posixOnly, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-shell-'));
  try {
    const job = makeJob("printf 'oops\\n' >&2; exit 3");
    await assert.rejects(runShell(job, makeContext(root)), /exited with code 3/);
    assert.match(job.output, /oops/);
    assert.equal(job.meta.exitCode, 3);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('shell engine can be disabled', posixOnly, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-shell-'));
  try {
    const job = makeJob('echo hi');
    await assert.rejects(runShell(job, makeContext(root, { enabled: false })), /disabled/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('shell engine rejects an empty command', posixOnly, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-shell-'));
  try {
    const job = makeJob('   ');
    await assert.rejects(runShell(job, makeContext(root)), /usage:/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
