'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { PiParser, newPiSessionId } = require('../src/engines/pi');

function collect() {
  const out = { text: '', notices: [], sessions: [], usage: [], errors: [] };
  const parser = new PiParser({
    onText: (text) => { out.text += text; },
    onNotice: (text) => out.notices.push(text),
    onSession: (id) => out.sessions.push(id),
    onUsage: (usage) => out.usage.push(usage),
    onError: (message) => out.errors.push(message),
  });
  return { out, parser };
}

test('pi JSON stream is folded into deltas and authoritative suffix', () => {
  const { out, parser } = collect();
  parser.push('{"type":"session","id":"sess-1"}');
  parser.push('{"type":"message_start","message":{"role":"assistant","content":[]}}');
  parser.push('{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hello"}}');
  parser.push('{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":" world"}}');
  parser.push(
    '{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"Hello world!"}],"stopReason":"stop"}}',
  );
  assert.equal(out.text, 'Hello world!');
  assert.deepEqual(out.sessions, ['sess-1']);
  assert.equal(parser.fatalError, null);
});

test('pi emits a whole message when no deltas arrive', () => {
  const { out, parser } = collect();
  parser.push(
    '{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"complete"}],"stopReason":"stop"}}',
  );
  assert.equal(out.text, 'complete');
});

test('pi tool execution and errors become notices', () => {
  const { out, parser } = collect();
  parser.push('{"type":"tool_execution_start","toolName":"bash","args":{"command":"npm test"}}');
  parser.push('{"type":"tool_execution_end","toolName":"bash","isError":true}');
  parser.push('{"type":"error","error":{"message":"boom"}}');
  assert.match(out.notices[0], /bash/);
  assert.match(out.notices[0], /npm test/);
  assert.match(out.notices[1], /failed/);
  assert.equal(parser.fatalError, 'boom');
});

test('pi session ids are stable-shaped and valid', () => {
  const id = newPiSessionId('chat@c.us');
  assert.match(id, /^[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]$/);
  assert.notEqual(id, newPiSessionId('chat@c.us'));
});
