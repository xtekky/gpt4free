'use strict';

const { UsageError, splitArgs } = require('../args');
const { runProcess } = require('../process');
const { resolveWorkingDir } = require('../util');

const EXAMPLES = [
  'usage: /g4f-go <g4f-go args...>',
  '',
  'examples:',
  '  /g4f-go status',
  '  /g4f-go client "What is gpt4free?"',
  '  /g4f-go api --port 8080',
  '  /g4f-go browser install',
  '  /g4f-go freeflow --port 9090',
].join('\n');

async function runG4fGo(job, ctx) {
  const { config, state, logger } = ctx;
  let args;
  try {
    args = splitArgs(job.prompt);
  } catch (err) {
    throw new UsageError(err.message);
  }
  if (!args.length) throw new UsageError(EXAMPLES);

  const chat = state.getChat(job.chatId);
  const cwd = resolveWorkingDir(config, chat.cwd || config.cwdDefault);
  job.setMeta({ cwd });

  logger.debug(`g4f-go ${job.id}: ${args.join(' ')} (cwd=${cwd})`);
  const result = await runProcess(job, config, {
    command: config.g4fGo.bin,
    args,
    cwd,
    timeoutMs: config.g4fGo.timeoutMs,
    onLine: (line) => job.append(`${line}\n`),
    onStderrLine: (line) => {
      logger.debug(`g4f-go stderr: ${line}`);
      if (config.showStderr && line.trim()) job.notice(`⚠️ ${line}`);
    },
  });

  if (job.cancelRequested) throw new Error(job.cancelReason || 'stopped');
  if (result.timedOut) {
    throw new Error(`g4f-go timed out after ${Math.round(config.g4fGo.timeoutMs / 1000)}s`);
  }
  if (result.code !== 0) {
    const detail = result.stderr ? `\n${result.stderr}` : '';
    throw new Error(`g4f-go exited with code ${result.code}${detail}`);
  }
}

module.exports = { EXAMPLES, runG4fGo };
