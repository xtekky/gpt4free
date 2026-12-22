'use strict';

const crypto = require('node:crypto');
const { UsageError, parseLeadingOptions } = require('../args');
const { runProcess } = require('../process');
const { resolveWorkingDir } = require('../util');
const { briefValue, oneLine } = require('../format');

const OPTIONS = {
  '--model': { key: 'model', value: true },
  '-m': { key: 'model', value: true },
  '--provider': { key: 'provider', value: true },
  '--thinking': { key: 'thinking', value: true },
  '--session': { key: 'session', value: true },
  '-s': { key: 'session', value: true },
  '--continue': { key: 'continue', bool: true },
  '-c': { key: 'continue', bool: true },
  '--new': { key: 'new', bool: true },
  '--cwd': { key: 'cwd', value: true },
  '--name': { key: 'name', value: true },
  '-n': { key: 'name', value: true },
  '--no-session': { key: 'noSession', bool: true },
};

function messageText(message) {
  if (!message) return '';
  if (typeof message.content === 'string') return message.content;
  if (!Array.isArray(message.content)) return '';
  return message.content
    .filter((part) => part && part.type === 'text' && typeof part.text === 'string')
    .map((part) => part.text)
    .join('');
}

function toolArgsText(args) {
  if (!args || typeof args !== 'object') return '';
  const candidate =
    args.command ||
    args.description ||
    args.path ||
    args.file ||
    args.pattern ||
    args.query ||
    args.cmd ||
    args.url;
  return candidate ? oneLine(briefValue(candidate), 120) : '';
}

function newPiSessionId(chatId, cwd = '') {
  const base = crypto.createHash('sha1').update(`${chatId}\0${cwd}`).digest('hex').slice(0, 10);
  const suffix = crypto.randomBytes(3).toString('hex');
  return `ws-${base}-${suffix}`;
}

/**
 * Folds Pi `--mode json` records into text/notices. Pi emits delta-only
 * message_update records and an authoritative message_end per message.
 */
class PiParser {
  constructor({ onText, onNotice, onSession, onUsage, onError, onReasoning } = {}) {
    this.onText = onText;
    this.onNotice = onNotice;
    this.onSession = onSession;
    this.onUsage = onUsage;
    this.onError = onError;
    this.onReasoning = onReasoning;
    this.currentText = '';
    this.sessionId = null;
    this.fatalError = null;
    this.aborted = false;
    this.usage = null;
  }

  push(line) {
    if (!line || !line.trim()) return;
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      this.onText?.(`${line}\n`);
      return;
    }
    if (!event || typeof event !== 'object') return;

    if (event.type === 'session' && event.id) {
      this.sessionId = event.id;
      this.onSession?.(event.id);
      return;
    }
    if (event.id && !this.sessionId) {
      this.sessionId = event.id;
      this.onSession?.(event.id);
    }

    switch (event.type) {
      case 'message_start': {
        if (event.message?.role === 'assistant') this.currentText = '';
        break;
      }
      case 'message_update': {
        const update = event.assistantMessageEvent || {};
        if (event.usage) {
          this.usage = event.usage;
          this.onUsage?.(event.usage);
        }
        if (update.type === 'text_delta' && typeof update.delta === 'string') {
          this.currentText += update.delta;
          this.onText?.(update.delta);
        } else if (update.type === 'text_end' && typeof update.content === 'string') {
          // If a provider did not send deltas, surface the whole block once.
          if (!this.currentText) {
            this.currentText = update.content;
            this.onText?.(update.content);
          }
        } else if (update.type === 'thinking_delta' && typeof update.delta === 'string') {
          this.onReasoning?.(update.delta);
        } else if (update.type === 'error') {
          const message =
            update.error?.message || update.reason || update.error?.name || 'provider stream error';
          this.fatalError = String(message);
          this.onError?.(this.fatalError);
        }
        break;
      }
      case 'message_end': {
        const message = event.message || {};
        if (message.role === 'assistant') {
          const full = messageText(message);
          if (full) {
            if (!this.currentText) {
              this.onText?.(full);
            } else if (full.startsWith(this.currentText)) {
              const suffix = full.slice(this.currentText.length);
              if (suffix) this.onText?.(suffix);
            } else if (!this.currentText.startsWith(full)) {
              this.onText?.(`\n\n${full}`);
            }
          }
          this.currentText = '';
          if (message.stopReason === 'error' || message.stopReason === 'aborted') {
            this.fatalError = message.errorMessage || `assistant stopped: ${message.stopReason}`;
            this.onError?.(this.fatalError);
          }
        }
        break;
      }
      case 'tool_execution_start': {
        const name = event.toolName || 'tool';
        const args = toolArgsText(event.args);
        this.onNotice?.(`🔧 ${name}${args ? `: ${args}` : ''}`);
        break;
      }
      case 'tool_execution_end': {
        if (event.isError) this.onNotice?.(`⚠️ ${event.toolName || 'tool'} failed`);
        break;
      }
      case 'agent_settled': {
        if (event.aborted) this.aborted = true;
        break;
      }
      case 'error': {
        const message =
          event.error?.message || event.error?.data?.message || event.error?.name || 'pi reported an error';
        this.fatalError = String(message);
        this.onError?.(this.fatalError);
        break;
      }
      case 'agent_end': {
        if (event.willRetry) this.onNotice?.('🔁 retrying');
        break;
      }
      default:
        break;
    }
  }
}

async function runPi(job, ctx) {
  const { config, state, logger } = ctx;
  const parsed = parseLeadingOptions(job.prompt, OPTIONS);
  const prompt = parsed.prompt;
  if (!prompt) {
    throw new UsageError('usage: /pi [--model m] [--provider p] [--new] <prompt>');
  }
  const flags = parsed.flags;
  const chat = state.getChat(job.chatId);
  const cwd = resolveWorkingDir(config, flags.cwd || chat.cwd || config.cwdDefault);

  let sessionId = null;
  let noSession = !!flags.noSession;
  if (!noSession) {
    if (flags.new) {
      sessionId = newPiSessionId(job.chatId, cwd);
    } else if (flags.session) {
      sessionId = flags.session;
    } else if (flags.continue) {
      // Let Pi resolve its own most recent session.
      sessionId = null;
    } else {
      sessionId = chat.sessions.pi || newPiSessionId(job.chatId, cwd);
    }
  }

  const args = ['--mode', 'json'];
  const model = flags.model || config.pi.model;
  const provider = flags.provider || config.pi.provider;
  const thinking = flags.thinking || config.pi.thinking;
  if (model) args.push('--model', model);
  if (provider) args.push('--provider', provider);
  if (thinking) args.push('--thinking', thinking);
  if (flags.name) args.push('--name', flags.name);
  if (flags.continue) args.push('--continue');
  else if (sessionId) args.push('--session-id', sessionId);
  if (noSession) args.push('--no-session');
  args.push(...config.pi.args);
  if (prompt.startsWith('-')) args.push('--');
  args.push(prompt);

  if (sessionId) {
    chat.sessions.pi = sessionId;
    chat.updatedAt = Date.now();
    state.scheduleSave();
  }

  job.setMeta({ cwd, model: model || '(default)', provider: provider || '(default)', sessionId });

  const parser = new PiParser({
    onText: (text) => job.append(text),
    onNotice: (text) => {
      if (config.showTools) job.notice(text);
    },
    onSession: (id) => {
      sessionId = id;
      if (!noSession) {
        chat.sessions.pi = id;
        state.scheduleSave();
      }
      job.setMeta({ sessionId: id });
    },
    onUsage: (usage) => job.setMeta({ usage }),
    onError: (message) => job.setMeta({ piError: message }),
  });

  logger.debug(`pi ${job.id}: cwd=${cwd} session=${sessionId || '(continue)'}`);
  const result = await runProcess(job, config, {
    command: config.pi.bin,
    args,
    cwd,
    timeoutMs: config.pi.timeoutMs,
    onLine: (line) => parser.push(line),
    onStderrLine: (line) => {
      logger.debug(`pi stderr: ${line}`);
      if (config.showStderr && line.trim()) job.notice(`⚠️ ${line}`);
    },
  });

  if (sessionId) {
    chat.sessions.pi = sessionId;
    chat.updatedAt = Date.now();
    state.scheduleSave();
  }

  if (job.cancelRequested) {
    throw new Error(job.cancelReason || 'stopped');
  }
  if (parser.fatalError) {
    throw new Error(`pi: ${parser.fatalError}`);
  }
  if (parser.aborted) {
    throw new Error('pi run was aborted');
  }
  if (result.timedOut) {
    throw new Error(`pi timed out after ${Math.round(config.pi.timeoutMs / 1000)}s`);
  }
  if (result.code !== 0) {
    const detail = result.stderr ? `\n${result.stderr}` : '';
    throw new Error(`pi exited with code ${result.code}${detail}`);
  }

  job.setMeta({
    sessionId,
    usage: parser.usage,
    cwd,
  });
}

module.exports = {
  OPTIONS,
  PiParser,
  messageText,
  newPiSessionId,
  runPi,
};
