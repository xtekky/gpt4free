'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { extractImage, extensionFor } = require('../src/engines/image');
const { mediaOptions, resolveLocalFile } = require('../src/engines/play');
const { assetForPlatform } = require('../src/tools/ytdlp');
const { isYoutubeUrl, sanitizeFilename } = require('../src/youtube');

test('extractImage understands urls, base64 and data URIs', () => {
  assert.deepEqual(extractImage({ data: [{ url: 'https://x/y.jpg' }] }), { url: 'https://x/y.jpg', revisedPrompt: undefined });
  assert.equal(extractImage({ data: [{ b64_json: 'abc' }] }).base64, 'abc');
  assert.equal(extractImage({ data: ['https://x/y.png'] }).url, 'https://x/y.png');
  assert.equal(extractImage({ data: [] }), null);
});

test('extensionFor uses content type and URL fallbacks', () => {
  assert.equal(extensionFor('image/png', ''), '.png');
  assert.equal(extensionFor('', 'https://x/a.webp'), '.webp');
  assert.equal(extensionFor('', 'https://x/a.jpeg'), '.jpg');
  assert.equal(extensionFor('', ''), '.jpg');
});

test('mediaOptions classifies audio, video and documents', () => {
  assert.deepEqual(mediaOptions('.mp4'), { mimetype: 'video/mp4', asDocument: false });
  assert.deepEqual(mediaOptions('.mp3'), { mimetype: 'audio/mpeg', asDocument: false });
  assert.deepEqual(mediaOptions('.zip'), { mimetype: 'application/octet-stream', asDocument: true });
  assert.deepEqual(mediaOptions('.jpg', { asDocument: true }), { mimetype: 'image/jpeg', asDocument: true });
});

test('resolveLocalFile stays inside the allowed roots', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-play-'));
  try {
    const file = path.join(root, 'clip.mp4');
    fs.writeFileSync(file, 'not really a video');
    const config = { allowedCwds: [root] };
    const resolved = resolveLocalFile(config, 'clip.mp4', root);
    assert.equal(resolved.file, fs.realpathSync(file));
    assert.equal(resolved.ext, '.mp4');
    assert.throws(() => resolveLocalFile(config, '../escape.mp4', path.join(root, 'sub')), /ENOENT|outside/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('YouTube helpers', () => {
  assert.equal(isYoutubeUrl('https://youtu.be/abc'), true);
  assert.equal(isYoutubeUrl('https://www.youtube.com/watch?v=abc'), true);
  assert.equal(isYoutubeUrl('https://example.com/video'), false);
  assert.equal(sanitizeFilename('Hello: world / test?'), 'Hello-world-test');
  assert.equal(assetForPlatform().length > 0 || process.platform !== 'linux', true);
});
