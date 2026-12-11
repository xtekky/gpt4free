'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { acceptsSelfMessage, isAudioEvent } = require('../src/index');
const { WhatsAppBridge } = require('../src/whatsapp');

function harness(overrides = {}) {
  const sent = [];
  const transcribed = [];
  const logger = {
    info: () => {},
    warn: () => {},
    error: () => {},
    debug: () => {},
  };
  const config = {
    traceMessages: false,
    markdown: false,
    maxChars: 4096,
    sendTimeoutMs: 1000,
    sendDelayMs: 0,
    stt: {
      enabled: true,
      outgoing: true,
      language: 'de',
      maxFileMb: 30,
      ...overrides,
    },
  };
  const outbox = {
    expect: () => {},
    record: () => {},
    cancel: () => {},
  };
  const bridge = new WhatsAppBridge({
    config,
    logger,
    outbox,
    transcribe: async (buffer, mimetype, cfg) => {
      transcribed.push({ bytes: buffer.length, mimetype, language: cfg.stt.language });
      return 'Hallo Welt';
    },
  });
  bridge.client = {
    async sendMessage(chatId, content, options) {
      sent.push({ chatId, content, options });
      return { id: { _serialized: `msg-${sent.length}` } };
    },
  };
  return { bridge, sent, transcribed };
}

function withAudioFile(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-stt-test-'));
  const file = path.join(dir, 'note.mp3');
  fs.writeFileSync(file, Buffer.from('fake audio bytes'));
  return Promise.resolve(fn(file)).finally(() => fs.rmSync(dir, { recursive: true, force: true }));
}

test('outgoing audio is delivered as transcript text only', async () => {
  await withAudioFile(async (file) => {
    const { bridge, sent, transcribed } = harness();
    const ids = await bridge.sendMedia('chat@c.us', file, { mimetype: 'audio/mpeg', caption: 'title' });
    assert.equal(sent.length, 1);
    assert.equal(sent[0].content, 'Hallo Welt');
    assert.equal(sent[0].options.caption, undefined);
    assert.equal(sent[0].content.constructor, String);
    assert.deepEqual(ids, ['msg-1']);
    assert.equal(transcribed.length, 1);
    assert.equal(transcribed[0].mimetype, 'audio/mpeg');
    assert.equal(transcribed[0].language, 'de');
  });
});

test('outgoing video stays media and is not transcribed', async () => {
  await withAudioFile(async (file) => {
    const { bridge, sent, transcribed } = harness();
    await bridge.sendMedia('chat@c.us', file, { mimetype: 'video/mp4' });
    assert.equal(sent.length, 1);
    assert.equal(sent[0].content.mimetype, 'video/mp4');
    assert.equal(transcribed.length, 0);
  });
});

test('outgoing audio is sent unchanged when STT outgoing is disabled', async () => {
  await withAudioFile(async (file) => {
    const { bridge, sent, transcribed } = harness({ outgoing: false });
    await bridge.sendMedia('chat@c.us', file, { mimetype: 'audio/mpeg' });
    assert.equal(sent.length, 1);
    assert.equal(sent[0].content.mimetype, 'audio/mpeg');
    assert.equal(transcribed.length, 0);
  });
});

test('isAudioEvent recognizes voice notes and audio files', () => {
  assert.equal(isAudioEvent({ hasMedia: true, type: 'ptt' }), true);
  assert.equal(isAudioEvent({ hasMedia: true, type: 'chat', mimetype: 'audio/ogg; codecs=opus' }), true);
  assert.equal(isAudioEvent({ hasMedia: true, type: 'chat', mimetype: 'video/mp4' }), false);
  assert.equal(isAudioEvent({ hasMedia: false, type: 'ptt', mimetype: 'audio/ogg' }), false);
});

test('phone-sent audio is accepted outside control chats, but text is not', () => {
  const controlChats = new Set(['control@c.us']);
  const outgoing = { fromMe: true, chatId: 'friend@c.us', hasMedia: true, type: 'ptt' };
  assert.equal(acceptsSelfMessage(outgoing, controlChats, false), true);
  assert.equal(acceptsSelfMessage({ ...outgoing, type: 'audio' }, controlChats, false), true);
  assert.equal(acceptsSelfMessage({ ...outgoing, type: 'chat', mimetype: 'audio/ogg' }, controlChats, false), true);
  assert.equal(acceptsSelfMessage({ ...outgoing, hasMedia: false, type: 'chat' }, controlChats, false), false);
  assert.equal(acceptsSelfMessage({ ...outgoing, hasMedia: false, type: 'chat' }, controlChats, true), true);
  assert.equal(acceptsSelfMessage({ ...outgoing, hasMedia: false, type: 'chat', chatId: 'control@c.us' }, controlChats, false), true);
});
