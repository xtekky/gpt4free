'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { ChatBatcher } = require('../src/debounce');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function makeBatcher(overrides = {}) {
  const flushes = [];
  const batcher = new ChatBatcher({
    quietMs: 20,
    maxWaitMs: 200,
    maxItems: 10,
    onFlush: (chatId, items) => {
      flushes.push({ chatId, items: items.map((item) => item.text) });
    },
    ...overrides,
  });
  return { batcher, flushes };
}

test('folds a burst into one batch after the quiet period', async () => {
  const { batcher, flushes } = makeBatcher({ quietMs: 100, maxWaitMs: 1000 });
  batcher.push('a@c.us', { id: '1', text: 'first' });
  await sleep(10);
  batcher.push('a@c.us', { id: '2', text: 'second' });
  await sleep(20);
  assert.equal(flushes.length, 0);
  await sleep(150);
  assert.deepEqual(flushes, [{ chatId: 'a@c.us', items: ['first', 'second'] }]);
  batcher.stop();
});

test('keeps chats independent', async () => {
  const { batcher, flushes } = makeBatcher();
  batcher.push('a@c.us', { id: '1', text: 'a' });
  batcher.push('b@c.us', { id: '2', text: 'b' });
  await sleep(50);
  assert.equal(flushes.length, 2);
  assert.deepEqual(
    flushes.map((entry) => entry.chatId).sort(),
    ['a@c.us', 'b@c.us'],
  );
  batcher.stop();
});

test('flushes immediately at maxItems', () => {
  const { batcher, flushes } = makeBatcher({ maxItems: 2, quietMs: 1000 });
  batcher.push('a@c.us', { id: '1', text: 'one' });
  batcher.push('a@c.us', { id: '2', text: 'two' });
  assert.deepEqual(flushes, [{ chatId: 'a@c.us', items: ['one', 'two'] }]);
  batcher.stop();
});

test('discard drops pending messages', async () => {
  const { batcher, flushes } = makeBatcher();
  batcher.push('a@c.us', { id: '1', text: 'never mind' });
  assert.equal(batcher.pending('a@c.us'), 1);
  assert.equal(batcher.discard('a@c.us'), 1);
  await sleep(40);
  assert.equal(flushes.length, 0);
  batcher.stop();
});
