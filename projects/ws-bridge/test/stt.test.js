'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { audioExtension, normalizeSpeechText } = require('../src/stt');

test('audioExtension maps WhatsApp audio mime types', () => {
  assert.equal(audioExtension('audio/ogg; codecs=opus'), '.ogg');
  assert.equal(audioExtension('audio/mpeg'), '.mp3');
  assert.equal(audioExtension('audio/mp4'), '.m4a');
  assert.equal(audioExtension('application/octet-stream'), '.ogg');
});

test('normalizeSpeechText trims and understands spoken slash', () => {
  assert.equal(normalizeSpeechText('  slash status '), '/status');
  assert.equal(normalizeSpeechText('forward slash gen a cat'), '/gen a cat');
  assert.equal(normalizeSpeechText('hello   world\n'), 'hello world');
  assert.equal(normalizeSpeechText(null), '');
});
