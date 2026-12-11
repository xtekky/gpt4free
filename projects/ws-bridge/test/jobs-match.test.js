'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { globToRegExp, matchesJob } = require('../src/jobs');

test('glob matching', () => {
  assert.equal(globToRegExp('opencode-*').test('opencode-12'), true);
  assert.equal(globToRegExp('opencode-?').test('opencode-1'), true);
  assert.equal(globToRegExp('opencode-?').test('opencode-12'), false);
});

test('stop patterns match ids, engines and engine/suffix forms', () => {
  const job = { id: 'opencode-7', engine: 'opencode' };
  assert.equal(matchesJob(job, '*'), true);
  assert.equal(matchesJob(job, 'all'), true);
  assert.equal(matchesJob(job, 'opencode'), true);
  assert.equal(matchesJob(job, 'opencode-7'), true);
  assert.equal(matchesJob(job, 'opencode/*'), true);
  assert.equal(matchesJob(job, 'opencode/7'), true);
  assert.equal(matchesJob(job, 'opencode/8'), false);
  assert.equal(matchesJob(job, 'pi/*'), false);
  assert.equal(matchesJob(job, 'pi-1'), false);
});
