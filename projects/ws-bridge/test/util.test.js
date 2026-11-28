'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { isSelfNote, jidUser, resolveWorkingDir, sameUser } = require('../src/util');

test('resolveWorkingDir accepts an allowed directory and canonicalizes it', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-cwd-'));
  const sub = path.join(root, 'project');
  fs.mkdirSync(sub);
  try {
    const config = { cwdDefault: root, allowedCwds: [root] };
    assert.equal(resolveWorkingDir(config, 'project'), fs.realpathSync(sub));
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('resolveWorkingDir rejects directories outside the allowed roots', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-cwd-'));
  try {
    const config = { cwdDefault: root, allowedCwds: [path.join(root, 'only')] };
    fs.mkdirSync(path.join(root, 'only'));
    assert.throws(() => resolveWorkingDir(config, '..'), /outside WS_BRIDGE_ALLOWED_CWDS/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('resolveWorkingDir resolves symlinks before checking the boundary', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-cwd-'));
  const link = path.join(root, 'escape');
  try {
    try {
      fs.symlinkSync('/etc', link, 'dir');
    } catch {
      return; // symlinks may be unavailable (e.g. Windows without privileges)
    }
    const config = { cwdDefault: root, allowedCwds: [root] };
    assert.throws(() => resolveWorkingDir(config, 'escape'), /outside WS_BRIDGE_ALLOWED_CWDS/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('jidUser and sameUser bridge @c.us, @lid and device suffixes', () => {
  assert.equal(jidUser('491701234567:12@c.us'), '491701234567');
  assert.equal(jidUser('491701234567@lid'), '491701234567');
  assert.equal(sameUser('491701234567@c.us', '491701234567@lid'), true);
  assert.equal(sameUser('491701234567@c.us', '491709999999@c.us'), false);
});

test('isSelfNote detects messages from this account to itself', () => {
  assert.equal(isSelfNote({ fromMe: true, from: '123@c.us', to: '123@lid' }), true);
  assert.equal(isSelfNote({ fromMe: false, from: '123@c.us', to: '123@c.us' }), false);
  assert.equal(isSelfNote({ fromMe: true, from: '123@c.us', to: '456@c.us' }), false);
});
