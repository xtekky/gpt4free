'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { OpencodeParser } = require('../src/engines/opencode');

function collect() {
  const out = { text: '', notices: [], sessions: [], usage: [], errors: [] };
  const parser = new OpencodeParser({
    onText: (text) => { out.text += text; },
    onNotice: (text) => out.notices.push(text),
    onSession: (id) => out.sessions.push(id),
    onUsage: (usage) => out.usage.push(usage),
    onError: (message) => out.errors.push(message),
  });
  return { out, parser };
}

test('opencode JSON stream is folded into text, tools, session and usage', () => {
  const { out, parser } = collect();
  parser.push('{"type":"step_start","sessionID":"ses_1","part":{"type":"step-start"}}');
  parser.push('{"type":"tool_use","sessionID":"ses_1","part":{"tool":"bash","state":{"status":"completed","title":"Run tests","input":{"command":"npm test"}}}}');
  parser.push('{"type":"text","sessionID":"ses_1","part":{"id":"part-1","text":"All tests pass."}}');
  parser.push('{"type":"step_finish","sessionID":"ses_1","part":{"reason":"stop","cost":0.0012,"tokens":{"input":10,"output":4,"reasoning":2,"cache":{"read":5,"write":1}}}}');

  assert.equal(out.text, 'All tests pass.');
  assert.deepEqual(out.sessions, ['ses_1']);
  assert.match(out.notices[0], /bash/);
  assert.match(out.notices[0], /Run tests/);
  assert.equal(out.usage[0].cost, 0.0012);
  assert.equal(out.usage[0].tokens.input, 10);
  assert.equal(out.usage[0].tokens.cacheRead, 5);
});

test('duplicate text parts are not emitted twice', () => {
  const { out, parser } = collect();
  const event = '{"type":"text","part":{"id":"p1","text":"once"}}';
  parser.push(event);
  parser.push(event);
  assert.equal(out.text, 'once');
});

test('error events are captured', () => {
  const { out, parser } = collect();
  parser.push('{"type":"error","sessionID":"ses_2","error":{"name":"APIError","data":{"message":"rate limited"}}}');
  assert.equal(parser.fatalError, 'rate limited');
  assert.deepEqual(out.errors, ['rate limited']);
});

test('plain lines fall through as text', () => {
  const { out, parser } = collect();
  parser.push('legacy output');
  assert.equal(out.text, 'legacy output\n');
});
