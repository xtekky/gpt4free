'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { createSseParser, extractContent } = require('../src/engines/g4f');

test('extractContent handles string, array and message payloads', () => {
  assert.deepEqual(extractContent({ choices: [{ delta: { content: 'hi' } }] }).text, 'hi');
  assert.deepEqual(
    extractContent({ choices: [{ delta: { content: [{ type: 'text', text: 'a' }, { text: 'b' }] } }] }).text,
    'ab',
  );
  assert.deepEqual(extractContent({ choices: [{ message: { content: 'final' } }] }).text, 'final');
  assert.deepEqual(extractContent({ text: 'plain' }).text, 'plain');
});

test('SSE parser accepts arbitrary chunk boundaries', () => {
  const events = [];
  let done = false;
  const parser = createSseParser({ onData: (payload) => events.push(payload), onDone: () => { done = true; } });
  const wire =
    'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n' +
    'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n' +
    'data: [DONE]\n\n';
  for (let i = 0; i < wire.length; i += 7) parser.push(wire.slice(i, i + 7));
  parser.end();
  assert.equal(events.map((event) => event.choices[0].delta.content).join(''), 'Hello');
  assert.equal(done, true);
});

test('SSE parser handles CRLF and multi-line data fields', () => {
  const events = [];
  const parser = createSseParser({ onData: (payload) => events.push(payload) });
  parser.push('data: {"a":\r\ndata: 1}\r\n\r\n');
  parser.end();
  assert.deepEqual(events, [{ a: 1 }]);
});

test('SSE parser ignores comments and keep-alives', () => {
  const events = [];
  const parser = createSseParser({ onData: (payload) => events.push(payload) });
  parser.push(': ping\n\n');
  parser.push('data: not-json\n\n');
  parser.end();
  assert.deepEqual(events, []);
});
