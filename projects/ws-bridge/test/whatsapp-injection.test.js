'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { WhatsAppBridge } = require('../src/whatsapp');

function bridgeWith(pageOverrides = {}, clientOverrides = {}) {
  const bridge = Object.create(WhatsAppBridge.prototype);
  bridge.logger = { debug() {}, info() {}, warn() {}, error() {} };
  bridge.shuttingDown = false;
  bridge._injectionPromise = null;
  bridge.client = {
    pupPage: {
      evaluate: async () => false,
      waitForFunction: async () => {},
      ...pageOverrides,
    },
    inject: async () => {
      throw new Error('unexpected inject');
    },
    ...clientOverrides,
  };
  return bridge;
}

test('does nothing when window.WWebJS is already present', async () => {
  const bridge = bridgeWith({ evaluate: async () => true });
  await bridge._ensureWWebJS('123@lid');
});

test('waits for whatsapp-web.js to restore its own injection', async () => {
  let waits = 0;
  const bridge = bridgeWith({
    waitForFunction: async () => {
      waits += 1;
    },
  });
  await bridge._ensureWWebJS('123@lid');
  assert.equal(waits, 1);
});

test('re-injects when the library does not restore window.WWebJS', async () => {
  let injects = 0;
  const bridge = bridgeWith(
    {
      waitForFunction: async (_fn, options) => {
        if (options.timeout === 15_000) throw new Error('timeout');
      },
    },
    {
      inject: async () => {
        injects += 1;
      },
    },
  );
  await bridge._ensureWWebJS('123@lid');
  assert.equal(injects, 1);
});

test('reports an actionable error when re-injection fails', async () => {
  const bridge = bridgeWith(
    { waitForFunction: async () => { throw new Error('timeout'); } },
    { inject: async () => {} },
  );
  await assert.rejects(
    bridge._ensureWWebJS('123@lid'),
    /injection lost and could not be restored: timeout/,
  );
});
