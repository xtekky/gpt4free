'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { parseLeadingOptions, splitArgs, UsageError } = require('../src/args');

test('splitArgs handles quotes, escapes and whitespace', () => {
  assert.deepEqual(splitArgs('client "hello world" --x=\'a b\''), ['client', 'hello world', "--x=a b"]);
  assert.deepEqual(splitArgs('a\\ b "c\\"d"'), ['a b', 'c"d']);
  assert.deepEqual(splitArgs('  one   two\nthree  '), ['one', 'two', 'three']);
});

test('splitArgs reports unterminated quotes', () => {
  assert.throws(() => splitArgs('"oops'), UsageError);
});

test('parseLeadingOptions keeps the prompt whitespace and newlines', () => {
  const spec = {
    '--model': { key: 'model', value: true },
    '-m': { key: 'model', value: true },
    '--new': { key: 'new', bool: true },
  };
  const parsed = parseLeadingOptions('--model gpt-4o --new\nfix the\ntests', spec);
  assert.equal(parsed.flags.model, 'gpt-4o');
  assert.equal(parsed.flags.new, true);
  assert.equal(parsed.prompt, 'fix the\ntests');
});

test('parseLeadingOptions supports = values and -- delimiter', () => {
  const spec = {
    '--model': { key: 'model', value: true },
    '--file': { key: 'file', value: true, repeat: true },
  };
  const parsed = parseLeadingOptions('--model=sonnet --file a --file b -- -starts-with-dash', spec);
  assert.equal(parsed.flags.model, 'sonnet');
  assert.deepEqual(parsed.flags.file, ['a', 'b']);
  assert.equal(parsed.prompt, '-starts-with-dash');
});

test('parseLeadingOptions rejects unknown flags unless asked to stop', () => {
  assert.throws(() => parseLeadingOptions('--wat x', {}), /unknown option/);
  const parsed = parseLeadingOptions('--wat x', {}, { stopAtUnknown: true });
  assert.equal(parsed.prompt, '--wat x');
});
