'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { openUrl, resolveOpener, validateHttpUrl } = require('../src/openurl');

test('validateHttpUrl accepts http(s), bare domains and rejects others', () => {
  assert.equal(validateHttpUrl('https://g4f.dev'), 'https://g4f.dev/');
  assert.equal(validateHttpUrl('example.com'), 'https://example.com/');
  assert.throws(() => validateHttpUrl('ftp://example.com'), /only http/);
  assert.throws(() => validateHttpUrl('file:///etc/passwd'), /only http/);
  assert.throws(() => validateHttpUrl('javascript:alert(1)'), /not a valid URL|only http/);
  assert.throws(() => validateHttpUrl(''), /usage:/);
});

test('resolveOpener uses a configured binary', async () => {
  const opener = await resolveOpener({ open: { bin: '/bin/true' } }, 'linux');
  assert.equal(opener.command, '/bin/true');
  assert.deepEqual(opener.args('https://example.com'), ['https://example.com']);
});

test('openUrl spawns the configured opener and validates the URL', async () => {
  if (process.platform === 'win32') return;
  const config = { open: { enabled: true, bin: '/bin/true' } };
  const result = await openUrl(config, 'example.com');
  assert.equal(result.url, 'https://example.com/');
  assert.equal(result.command, '/bin/true');
});

test('openUrl respects the disabled setting', async () => {
  await assert.rejects(
    openUrl({ open: { enabled: false, bin: '/bin/true' } }, 'https://example.com'),
    /disabled/,
  );
});
