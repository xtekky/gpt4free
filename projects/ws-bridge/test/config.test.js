'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const os = require('node:os');
const { loadConfig, normalizeJid, parseEnvFile } = require('../src/config');

test('parseEnvFile handles comments, quotes and export', () => {
  const parsed = parseEnvFile(
    [
      '# comment',
      'A=1',
      'export B="two\\nlines"',
      "C='literal # hash'",
      'D=value # trailing',
    ].join('\n'),
  );
  assert.deepEqual(parsed, { A: '1', B: 'two\nlines', C: 'literal # hash', D: 'value' });
});

test('normalizeJid accepts numbers, jids and self', () => {
  assert.equal(normalizeJid('self'), 'self');
  assert.equal(normalizeJid('+49 170 1234567'), '491701234567@c.us');
  assert.equal(normalizeJid('491701234567@c.us'), '491701234567@c.us');
  assert.equal(normalizeJid('123@newsletter'), '123@newsletter');
});

test('loadConfig applies defaults and normalizes lists', () => {
  const cwd = path.join(os.tmpdir(), 'ws-bridge-config-test');
  const config = loadConfig({
    cwd,
    env: {
      WS_BRIDGE_DEBOUNCE_MS: '2500',
      WS_BRIDGE_CONTROL_CHATS: 'self, 491701234567',
      WS_BRIDGE_ALLOWED_USERS: '+49 170 7654321',
      WS_BRIDGE_STREAM_MODE: 'nonsense',
      WS_BRIDGE_G4F_MODEL: 'test-model',
      WS_BRIDGE_DATA_DIR: path.join(cwd, 'data'),
    },
  });
  assert.equal(config.debounceMs, 2500);
  assert.deepEqual(config.controlChats, ['self', '491701234567@c.us']);
  assert.deepEqual(config.allowedUsers, ['491707654321@c.us']);
  assert.equal(config.streamMode, 'append');
  assert.equal(config.g4f.model, 'test-model');
  assert.equal(config.whatsapp.browser, 'chrome');
  assert.equal(config.batchMaxMs >= config.debounceMs, true);
  assert.equal(config.stt.language, 'de');
  assert.equal(config.stt.outgoing, true);
});

test('loadConfig lets speech-to-text language and outgoing mode be overridden', () => {
  const config = loadConfig({
    cwd: os.tmpdir(),
    env: {
      WS_BRIDGE_STT_LANGUAGE: 'en',
      WS_BRIDGE_STT_OUTGOING: 'false',
    },
  });
  assert.equal(config.stt.language, 'en');
  assert.equal(config.stt.outgoing, false);
});

test('loadConfig prefers real environment over .env', () => {
  const cwd = path.join(os.tmpdir(), 'ws-bridge-config-test-2');
  const config = loadConfig({
    cwd,
    env: {
      WS_BRIDGE_DATA_DIR: path.join(cwd, 'data'),
      WS_BRIDGE_MAX_CHARS: '1234',
    },
  });
  assert.equal(config.maxChars, 1234);
});

test('loadConfig configures optional Lightpanda CDP endpoint', () => {
  const config = loadConfig({
    cwd: os.tmpdir(),
    env: {
      WS_BRIDGE_BROWSER: 'lightpanda',
      WS_BRIDGE_BROWSER_URL: 'http://127.0.0.1:9333',
    },
  });
  assert.equal(config.whatsapp.browser, 'lightpanda');
  assert.equal(config.whatsapp.browserURL, 'http://127.0.0.1:9333');
});
