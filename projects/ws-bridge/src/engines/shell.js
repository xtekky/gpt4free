'use strict';

const { UsageError } = require('../args');
const { runProcess } = require('../process');
const { resolveWorkingDir, tail } = require('../util');
const { oneLine } = require('../format');

function shellInvocation(commandText, config) {
  if (process.platform === 'win32') {
    return {
      command: config.shell.bin || process.env.ComSpec || 'cmd.exe',
      args: ['/d', '/s', '/c', commandText],
    };
  }
  return {
    command: config.shell.bin || '/bin/sh',
    args: ['-c', commandText],
  };
}

async function runShell(job, ctx) {
  const { config, state, logger } = ctx;
  if (!config.shell.enabled) {
    throw new UsageError('shell commands are disabled (set WS_BRIDGE_SHELL=true to enable)');
  }

  const commandText = job.prompt.trim();
  if (!commandText) {
    throw new UsageError('usage: /sh <command>  or  /<command> [args...]\nexample: /cat .env');
  }

  const chat = state.getChat(job.chatId);
  const cwd = resolveWorkingDir(config, chat.cwd || config.cwdDefault);
  const invocation = shellInvocation(commandText, config);
  job.setMeta({
    cwd,
    shell: invocation.command,
    command: oneLine(commandText, 160),
  });

  logger.debug(`shell ${job.id}: ${invocation.command} -c ${commandText} (cwd=${cwd})`);
  const result = await runProcess(job, config, {
    command: invocation.command,
    args: invocation.args,
    cwd,
    timeoutMs: config.shell.timeoutMs,
    onLine: (line) => job.append(`${line}\n`),
    onStderrLine: (line) => {
      // stderr is part of the command's output for a shell user.
      job.append(`${line}\n`);
    },
  });

  job.setMeta({ exitCode: result.code, signal: result.signal || null });

  if (job.cancelRequested) throw new Error(job.cancelReason || 'stopped');
  if (result.timedOut) {
    throw new Error(`shell timed out after ${Math.round(config.shell.timeoutMs / 1000)}s`);
  }
  if (result.code !== 0) {
    const detail = result.stderr ? `\n${tail(result.stderr, 12)}` : '';
    const reason = result.signal ? `terminated by ${result.signal}` : `exited with code ${result.code}`;
    throw new Error(`shell ${reason}${detail}`);
  }
}

module.exports = { runShell, shellInvocation };
