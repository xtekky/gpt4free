'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { Outbox } = require('../src/outbox');

test('matches the id returned by sendMessage', () => {
  let now = 1000;
  const outbox = new Outbox({ now: () => now, ttlMs: 5000 });
  outbox.expect('chat@c.us', 'hello');
  outbox.record('chat@c.us', 'hello', 'msg-1');
  assert.equal(outbox.hasId('msg-1'), true);
  assert.equal(outbox.match('chat@c.us', 'hello', 'msg-1'), true);
  assert.equal(outbox.hasId('msg-1'), false);
});

test('falls back to exact text while the id is not known yet', () => {
  const outbox = new Outbox();
  outbox.expect('chat@c.us', 'reply');
  assert.equal(outbox.match('chat@c.us', 'reply'), true);
  assert.equal(outbox.match('chat@c.us', 'reply'), false);
});

test('does not suppress a different user message', () => {
  const outbox = new Outbox();
  outbox.expect('chat@c.us', 'bridge reply');
  assert.equal(outbox.match('chat@c.us', 'user text'), false);
});

test('cancel restores the pending text match', () => {
  const outbox = new Outbox();
  outbox.expect('chat@c.us', 'oops');
  outbox.cancel('chat@c.us', 'oops');
  assert.equal(outbox.match('chat@c.us', 'oops'), false);
});

test('entries expire', () => {
  let now = 0;
  const outbox = new Outbox({ now: () => now, ttlMs: 100 });
  outbox.expect('chat@c.us', 'x');
  now = 101;
  assert.equal(outbox.match('chat@c.us', 'x'), false);
  assert.equal(outbox.size(), 0);
});
