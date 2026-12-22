'use strict';

const { UsageError, parseLeadingOptions } = require('../args');
const { runProcess } = require('../process');
const { resolveWorkingDir } = require('../util');
const { briefValue, oneLine } = require('../format');

const OPTIONS = {
  '--model': { key: 'model', value: true },
  '-m': { key: 'model', value: true },
  '--agent': { key: 'agent', value: true },
  '--session': { key: 'session', value: true },
  '-s': { key: 'session', value: true },
  '--continue': { key: 'continue', bool: true },
  '-c': { key: 'continue', bool: true },
  '--new': { key: 'new', bool: true },
  '--cwd': { key: 'cwd', value: true },
  '--title': { key: 'title', value: true },
  '--file': { key: 'file', value: true, repeat: true },
  '--auto': { key: 'auto', bool: true },
  '--thinking': { key: 'thinking', bool: true },
};

function toolNotice(part) {
  if (!part) return '';
  const name = part.tool || part.name || 'tool';
  const state = part.state || {};
  const title = state.title || state.input?.description || state.input?.command || state.input?.path || '';
  return `🔧 ${name}${title ? `: ${oneLine(briefValue(title), 120)}` : ''}`;
}

/**
 * Folds `opencode run --format json` lines into text/notices/usage.
 * Exported separately so it can be tested without spawning OpenCode.
 */
class OpencodeParser {
  constructor({ onText, onNotice, onSession, onUsage, onError, onReasoning } = {}) {
    this.onText = onText;
    this.onNotice = onNotice;
    this.onSession = onSession;
    this.onUsage = onUsage;
    this.onError = onError;
    this.onReasoning = onReasoning;
    this.seenParts = new Set();
    this.lastPartId = null;
    this.fatalError = null;
    this.sessionId = null;
    this.cost = 0;
    this.tokens = { input: 0, output: 0, reasoning: 0, cacheRead: 0, cacheWrite: 0 };
  }

  push(line) {
    if (!line || !line.trim()) return;
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      // Older OpenCode versions or stray progress output: keep it visible.
      this.onText?.(`${line}\n`);
      return;
    }
    if (!event || typeof event !== 'object') return;

    if (event.sessionID && event.sessionID !== this.sessionId) {
      this.sessionId = event.sessionID;
      this.onSession?.(this.sessionId);
    }

    switch (event.type) {
      case 'text': {
        const part = event.part || {};
        const text = typeof part.text === 'string' ? part.text : '';
        if (!text) return;
        const partId = part.id || `${event.messageID || ''}:${this.lastPartId || ''}`;
        if (partId && this.seenParts.has(partId)) return;
        if (partId) this.seenParts.add(partId);
        if (this.lastPartId && partId !== this.lastPartId) this.onText?.('\n\n');
        this.lastPartId = partId;
        this.onText?.(text);
        break;
      }
      case 'reasoning': {
        const text = event.part?.text;
        if (text) this.onReasoning?.(text);
        break;
      }
      case 'tool_use': {
        const notice = toolNotice(event.part);
        if (notice) this.onNotice?.(notice);
        break;
      }
      case 'step_finish': {
        const part = event.part || {};
        const usage = part.tokens || {};
        this.cost += Number(part.cost) || 0;
        this.tokens.input += Number(usage.input) || 0;
        this.tokens.output += Number(usage.output) || 0;
        this.tokens.reasoning += Number(usage.reasoning) || 0;
        if (usage.cache) {
          this.tokens.cacheRead += Number(usage.cache.read) || 0;
          this.tokens.cacheWrite += Number(usage.cache.write) || 0;
        }
        this.onUsage?.({ cost: this.cost, tokens: { ...this.tokens }, reason: part.reason });
        break;
      }
      case 'error': {
        const message =
          event.error?.data?.message ||
          event.error?.message ||
          event.error?.name ||
          'opencode reported an error';
        this.fatalError = String(message);
        this.onError?.(this.fatalError);
        break;
      }
      default:
        break;
    }
  }
}

async function runOpencode(job, ctx) {
  const { config, state, logger } = ctx;
  const parsed = parseLeadingOptions(job.prompt, OPTIONS);
  const prompt = parsed.prompt;
  if (!prompt) {
    throw new UsageError('usage: /opencode [--model m] [--agent a] [--new] <prompt>');
  }
  const flags = parsed.flags;
  const chat = state.getChat(job.chatId);
  const cwd = resolveWorkingDir(config, flags.cwd || chat.cwd || config.cwdDefault);
  const previous = chat.sessions.opencode;

  let session = null;
  if (flags.new) session = null;
  else if (flags.session) session = flags.session;
  else if (!flags.continue) session = previous || null;

  const args = ['run', '--format', 'json'];
  const model = flags.model || config.opencode.model;
  const agent = flags.agent || config.opencode.agent;
  if (model) args.push('--model', model);
  if (agent) args.push('--agent', agent);
  if (session) args.push('--session', session);
  if (flags.continue) args.push('--continue');
  if (flags.auto) args.push('--auto');
  if (flags.thinking) args.push('--thinking');
  if (flags.title) args.push('--title', flags.title);
  for (const file of flags.file || []) args.push('--file', file);
  args.push(...config.opencode.args);
  if (prompt.startsWith('-')) args.push('--');
  args.push(prompt);

  job.setMeta({ cwd, model: model || '(default)', sessionId: session });

  const parser = new OpencodeParser({
    onText: (text) => job.append(text),
    onNotice: (text) => {
      if (config.showTools) job.notice(text);
    },
    onSession: (id) => {
      session = id;
      job.setMeta({ sessionId: id });
    },
    onUsage: (usage) => job.setMeta({ usage }),
    onError: (message) => {
      job.setMeta({ opencodeError: message });
    },
  });

  logger.debug(`opencode ${job.id}: cwd=${cwd} session=${session || '(new)'}`);
  const result = await runProcess(job, config, {
    command: config.opencode.bin,
    args,
    cwd,
    timeoutMs: config.opencode.timeoutMs,
    onLine: (line) => parser.push(line),
    onStderrLine: (line) => {
      logger.debug(`opencode stderr: ${line}`);
      if (config.showStderr && line.trim()) job.notice(`⚠️ ${line}`);
    },
  });

  if (session) {
    chat.sessions.opencode = session;
    chat.updatedAt = Date.now();
    state.scheduleSave();
  }

  if (job.cancelRequested) {
    throw new Error(job.cancelReason || 'stopped');
  }
  if (parser.fatalError) {
    throw new Error(`opencode: ${parser.fatalError}`);
  }
  if (result.timedOut) {
    throw new Error(`opencode timed out after ${Math.round(config.opencode.timeoutMs / 1000)}s`);
  }
  if (result.code !== 0) {
    const detail = result.stderr ? `\n${result.stderr}` : '';
    throw new Error(`opencode exited with code ${result.code}${detail}`);
  }

  job.setMeta({
    sessionId: session,
    cost: parser.cost,
    tokens: parser.tokens,
    cwd,
  });
}

module.exports = {
  OPTIONS,
  OpencodeParser,
  runOpencode,
  toolNotice,
};
