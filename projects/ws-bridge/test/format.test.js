'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { chunkText, formatDuration, stripAnsi, tailLines, toWhatsAppMarkdown } = require('../src/format');

test('chunkText respects the limit and prefers line boundaries', () => {
  const text = `${'a'.repeat(50)}\n${'b'.repeat(50)}\n${'c'.repeat(50)}`;
  const chunks = chunkText(text, 60);
  assert.ok(chunks.length >= 2);
  for (const chunk of chunks) assert.ok(chunk.length <= 60, chunk.length);
  assert.equal(chunks.join('\n').replace(/\n+/g, ''), text.replace(/\n+/g, ''));
});

test('chunkText does not split a surrogate pair', () => {
  const text = `${'a'.repeat(9)}😀${'b'.repeat(20)}`;
  const chunks = chunkText(text, 10);
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i += 1) {
      const code = chunk.charCodeAt(i);
      if (code >= 0xd800 && code <= 0xdbff) {
        assert.ok(i + 1 < chunk.length, 'high surrogate at end of chunk');
      }
    }
  }
  assert.equal(chunks.join(''), text);
});

test('toWhatsAppMarkdown converts common Markdown and leaves code alone', () => {
  const input = [
    '# Heading',
    '',
    '**bold** and [link](https://example.com)',
    '',
    '- one',
    '- two',
    '',
    '```js',
    'const x = "**not bold**";',
    '```',
  ].join('\n');
  const output = toWhatsAppMarkdown(input);
  assert.match(output, /^\*Heading\*$/m);
  assert.match(output, /^\*bold\* and link \(https:\/\/example\.com\)$/m);
  assert.match(output, /^• one$/m);
  assert.match(output, /const x = "\*\*not bold\*\*";/);
});

test('stripAnsi and tailLines', () => {
  assert.equal(stripAnsi('\u001b[31mred\u001b[0m'), 'red');
  assert.equal(tailLines('a\nb\nc\nd', 2), 'c\nd');
});

test('formatDuration', () => {
  assert.equal(formatDuration(1500), '1.5s');
  assert.equal(formatDuration(65_000), '1m 5s');
  assert.equal(formatDuration(3_600_000), '1h 0m');
});
