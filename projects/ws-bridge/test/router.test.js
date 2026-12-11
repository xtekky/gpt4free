'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {
  IMMEDIATE_COMMANDS,
  helpText,
  matchIgnoredPrefix,
  parseCommand,
  splitBatch,
} = require('../src/router');

test('parseCommand keeps multi-line prompts', () => {
  const command = parseCommand('/opencode --new fix the\nfailing test');
  assert.equal(command.name, 'opencode');
  assert.equal(command.engine, 'opencode');
  assert.equal(command.rest, '--new fix the\nfailing test');
});

test('parseCommand returns null for plain text', () => {
  assert.equal(parseCommand('hello /stop'), null);
});

test('immediate commands are recognized', () => {
  for (const name of ['stop', 'status', 'jobs', 'new', 'model', 'cd', 'pwd', 'help', 'ping', 'version', 'id']) {
    assert.equal(IMMEDIATE_COMMANDS.has(name), true, name);
  }
});

test('plain messages become one default-engine job', () => {
  const segments = splitBatch(
    [
      { id: '1', text: 'explain this' },
      { id: '2', text: 'and give an example' },
    ],
    'g4f',
  );
  assert.equal(segments.length, 1);
  assert.equal(segments[0].engine, 'g4f');
  assert.equal(segments[0].prompt, 'explain this\nand give an example');
  assert.deepEqual(segments[0].sourceIds, ['1', '2']);
});

test('a command starts a new segment and following messages append to it', () => {
  const segments = splitBatch(
    [
      { id: '1', text: 'hello' },
      { id: '2', text: '/opencode fix the bug' },
      { id: '3', text: 'the tests are in test/' },
    ],
    'g4f',
  );
  assert.equal(segments.length, 2);
  assert.equal(segments[0].engine, 'g4f');
  assert.equal(segments[0].prompt, 'hello');
  assert.equal(segments[1].engine, 'opencode');
  assert.equal(segments[1].prompt, 'fix the bug\nthe tests are in test/');
});

test('aliases map to canonical engines', () => {
  assert.equal(splitBatch([{ id: '1', text: '/oc hi' }])[0].engine, 'opencode');
  assert.equal(splitBatch([{ id: '1', text: '/go status' }])[0].engine, 'g4f-go');
  assert.equal(splitBatch([{ id: '1', text: '/ask hi' }])[0].engine, 'g4f');
});

test('unknown slash commands run through the shell', () => {
  const cat = splitBatch([{ id: '1', text: '/cat .env' }]);
  assert.equal(cat.length, 1);
  assert.equal(cat[0].engine, 'shell');
  assert.equal(cat[0].prompt, 'cat .env');

  const git = splitBatch([{ id: '1', text: '/git status --short' }]);
  assert.equal(git[0].engine, 'shell');
  assert.equal(git[0].prompt, 'git status --short');

  const explicit = splitBatch([{ id: '1', text: '/sh printf "hi\\n"' }]);
  assert.equal(explicit[0].engine, 'shell');
  assert.equal(explicit[0].prompt, 'printf "hi\\n"');
});

test('a shell command starts a new segment', () => {
  const segments = splitBatch([
    { id: '1', text: 'hello' },
    { id: '2', text: '/cat .env' },
    { id: '3', text: '/g4f summarize that' },
  ]);
  assert.deepEqual(
    segments.map((segment) => segment.engine),
    ['g4f', 'shell', 'g4f'],
  );
  assert.equal(segments[1].prompt, 'cat .env');
});

test('plain messages after a shell command start a new default segment', () => {
  const segments = splitBatch([
    { id: '1', text: '/cat .env' },
    { id: '2', text: 'thanks, now explain it' },
  ]);
  assert.deepEqual(
    segments.map((segment) => segment.engine),
    ['shell', 'g4f'],
  );
  assert.equal(segments[0].prompt, 'cat .env');
  assert.equal(segments[1].prompt, 'thanks, now explain it');
});

test('empty explicit command survives so the engine can print usage', () => {
  const segments = splitBatch([{ id: '1', text: '/opencode' }]);
  assert.equal(segments.length, 1);
  assert.equal(segments[0].engine, 'opencode');
  assert.equal(segments[0].prompt, '');
});

test('help mentions the stop wildcard', () => {
  assert.match(helpText({ defaultEngine: 'g4f' }), /stop opencode\/\*/);
});

test('notes starting with - are recognized and ignored', () => {
  assert.equal(matchIgnoredPrefix('- buy milk', ['-']), '-');
  assert.equal(matchIgnoredPrefix('   - indented note', ['-']), '-');
  assert.equal(matchIgnoredPrefix('ask about - flags', ['-']), null);
  assert.equal(matchIgnoredPrefix('/status', ['-']), null);
  assert.equal(matchIgnoredPrefix('- note', []), null);
  assert.equal(matchIgnoredPrefix('! important', ['-', '!']), '!');
});
