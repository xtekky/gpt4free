'use strict';

const PROMPT_ALIASES = new Map([
  ['g4f', 'g4f'],
  ['ask', 'g4f'],
  ['chat', 'g4f'],
  ['g4f-go', 'g4f-go'],
  ['g4fgo', 'g4f-go'],
  ['go', 'g4f-go'],
  ['opencode', 'opencode'],
  ['oc', 'opencode'],
  ['code', 'opencode'],
  ['pi', 'pi'],
]);

const IMMEDIATE_COMMANDS = new Set([
  'help',
  'start',
  'stop',
  'status',
  'jobs',
  'new',
  'clear',
  'model',
  'cd',
  'pwd',
  'ping',
  'version',
  'id',
  'gen',
  'image',
  'imagine',
  'yt',
  'youtube',
  'play',
  'open',
  'url',
  'openurl',
  'browse',
]);

const SHELL_ALIASES = new Set(['sh', 'shell', 'exec']);

const ENGINE_LABELS = {
  g4f: 'g4f',
  'g4f-go': 'g4f-go',
  opencode: 'opencode',
  pi: 'pi',
  shell: 'shell',
  image: 'image',
  youtube: 'youtube',
  play: 'play',
};

function parseCommand(text) {
  const value = String(text ?? '');
  const match = /^[/!]([A-Za-z0-9_-]+)(?:[ \t]+([^\n]*))?(?:\n([\s\S]*))?$/.exec(value);
  if (!match) return null;
  const rest = [match[2] ?? '', match[3] ?? ''].filter((part) => part !== '').join('\n');
  return {
    name: match[1].toLowerCase(),
    rest,
    engine: PROMPT_ALIASES.get(match[1].toLowerCase()) || null,
  };
}

function canonicalEngine(name) {
  return PROMPT_ALIASES.get(String(name || '').toLowerCase()) || null;
}

function matchIgnoredPrefix(text, prefixes = []) {
  const trimmed = String(text ?? '').trimStart();
  for (const prefix of prefixes) {
    if (prefix && trimmed.startsWith(prefix)) return prefix;
  }
  return null;
}

function shellCommandText(command) {
  if (!command) return '';
  if (SHELL_ALIASES.has(command.name)) return command.rest.trim();
  return `${command.name}${command.rest ? ` ${command.rest}` : ''}`;
}

function describeCommand(command) {
  if (!command) return null;
  if (IMMEDIATE_COMMANDS.has(command.name)) return { type: 'immediate', name: command.name, rest: command.rest };
  if (PROMPT_ALIASES.has(command.name)) {
    return { type: 'prompt', engine: PROMPT_ALIASES.get(command.name), name: command.name, rest: command.rest };
  }
  return { type: 'unknown', name: command.name, rest: command.rest };
}

/**
 * Turn a debounced burst of messages into one or more jobs.
 *
 * - A known prompt command at the start of a message starts a new segment.
 * - Following messages are appended to that segment's prompt with newlines.
 * - Plain messages before any command become a default-engine segment.
 * - Unknown /commands are treated as plain prompt text.
 */
function splitBatch(items, defaultEngine = 'g4f') {
  const segments = [];
  let current = null;

  const start = (engine, firstText) => {
    current = {
      engine,
      parts: firstText ? [firstText] : [],
      sourceIds: [],
      itemCount: 0,
    };
    segments.push(current);
  };

  for (const item of items) {
    const text = String(item.text ?? '').replace(/\r\n/g, '\n').trim();
    if (!text) continue;
    const command = parseCommand(text);
    if (command && PROMPT_ALIASES.has(command.name)) {
      start(PROMPT_ALIASES.get(command.name), command.rest.trim());
      current.sourceIds.push(item.id);
      current.itemCount += 1;
      continue;
    }
    if (command) {
      // /sh <command>, /shell <command>, /exec <command>, or any unknown
      // /command such as /cat .env or /git status runs through the shell.
      const shellText = shellCommandText(command);      start('shell', shellText);
      current.sourceIds.push(item.id);
      current.itemCount += 1;
      // Do not merge later plain messages into a shell command by accident.
      current = null;
      continue;
    }
    if (!current) start(defaultEngine, '');
    current.parts.push(text);
    current.sourceIds.push(item.id);
    current.itemCount += 1;
  }

  return segments.map((segment) => ({
    ...segment,
    prompt: segment.parts.filter((part) => part !== '').join('\n').trim(),
    parts: undefined,
  }));
}

function helpText(config) {
  const def = config?.defaultEngine || 'g4f';
  return [
    '*ws-bridge*',
    '',
    `Write a message without a command to use *${def}*. Send several messages quickly and they are combined into one job after a short delay.`,
    '',
    '*Chat*',
    '• `/g4f [prompt]` – g4f / g4f.space chat',
    '• `/model [name]` – show or set the g4f model',
    '',
    '*Agents*',
    '• `/opencode [--model m] [--new] <prompt>` – OpenCode run',
    '• `/pi [--model m] [--new] <prompt>` – Pi run',
    '',
    '*g4f-go*',
    '• `/g4f-go <args...>` – run any g4f-go command',
    '• `/g4f-go api --port 8080` – start the API server',
    '• `/g4f-go client "hello"` – one-shot CLI call',
    '',
    '*Shell*',
    '• `/sh <command>` – run a shell command explicitly',
    '• `/cat .env`, `/ls -la`, `/git status` – unknown /commands run too',
    '',
    '*Media*',
    '• `/gen <prompt>` – generate an image (`/image`, `/imagine` too)',
    '• `/gen --n 3 <prompt>` – generate up to 4 images',
    '• `/yt <query>` – search YouTube, send mp3 + cover + info as a zip',
    '• `/play <query|URL|file>` – send a playable video (`--audio` for mp3)',
    '• `/open <query|URL|file>` – alias for `/play`',
    '• `/url <url>` – open a URL in the host browser (`/browse` too)',
    '',
    '*Control*',
    '• `/stop` – stop the newest job',
    '• `/stop opencode/*` – stop all OpenCode jobs',
    '• `/stop *` – stop everything',
    '• `/status` – running and recent jobs',
    '• `/new [g4f|opencode|pi|all]` – reset conversation/session',
    '• `/cd <dir>` / `/pwd` – working directory for agents',
    '• `/id` – show chat and sender ids',
    '• `/ping`, `/version`, `/help`',
    '',
    'Use `--` before a prompt that starts with `-`.',
    'Messages starting with `-` are ignored as personal notes.',
    'Voice notes and audio files are transcribed and then handled like text.',
  ].join('\n');
}

function describeSegment(segment) {
  const label = ENGINE_LABELS[segment.engine] || segment.engine;
  return { engine: segment.engine, label, prompt: segment.prompt };
}

module.exports = {
  ENGINE_LABELS,
  IMMEDIATE_COMMANDS,
  PROMPT_ALIASES,
  SHELL_ALIASES,
  canonicalEngine,
  describeCommand,
  describeSegment,
  helpText,
  matchIgnoredPrefix,
  parseCommand,
  shellCommandText,
  splitBatch,
};
