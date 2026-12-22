'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { audioExtension, isAudioFile, isAudioMimetype, normalizeSpeechText } = require('../src/stt');

test('audioExtension maps WhatsApp audio mime types', () => {
  assert.equal(audioExtension('audio/ogg; codecs=opus'), '.ogg');
  assert.equal(audioExtension('audio/mpeg'), '.mp3');
  assert.equal(audioExtension('audio/mp4'), '.m4a');
  assert.equal(audioExtension('application/octet-stream'), '.ogg');
});

test('isAudioMimetype and isAudioFile separate audio from video', () => {
  assert.equal(isAudioMimetype('audio/ogg; codecs=opus'), true);
  assert.equal(isAudioMimetype('video/mp4'), false);
  assert.equal(isAudioMimetype(''), false);
  assert.equal(isAudioFile('/tmp/note.mp3', ''), true);
  assert.equal(isAudioFile('/tmp/note.mp3', 'application/octet-stream'), false);
  assert.equal(isAudioFile('/tmp/clip.mp4', 'video/mp4'), false);
  assert.equal(isAudioFile('/tmp/note.ogg', 'audio/ogg'), true);
});

test('normalizeSpeechText trims and understands spoken slash', () => {
  assert.equal(normalizeSpeechText('  slash status '), '/status');
  assert.equal(normalizeSpeechText('forward slash gen a cat'), '/gen a cat');
  assert.equal(normalizeSpeechText('hello   world\n'), 'hello world');
  assert.equal(normalizeSpeechText(null), '');
});
