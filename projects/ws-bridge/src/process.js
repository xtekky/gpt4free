'use strict';

const { spawn } = require('node:child_process');
const { StringDecoder } = require('node:string_decoder');

class LineSplitter {
  constructor() {
    this.buffer = '';
    this.decoder = new StringDecoder('utf8');
  }

  push(chunk) {
    this.buffer += typeof chunk === 'string' ? chunk : this.decoder.write(chunk);
    return this._take();
  }

  end() {
    this.buffer += this.decoder.end();
    const lines = this._take();
    if (this.buffer) {
      lines.push(this.buffer);
      this.buffer = '';
    }
    return lines;
  }

  _take() {
    const lines = [];
    let index;
    while ((index = this.buffer.indexOf('\n')) >= 0) {
      lines.push(this.buffer.slice(0, index).replace(/\r$/, ''));
      this.buffer = this.buffer.slice(index + 1);
    }
    return lines;
  }
}

function killTree(child, signal = 'SIGTERM') {
  if (!child || child.killed || child.exitCode !== null) return;
  if (process.platform === 'win32') {
    try {
      spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
    } catch {
      try {
        child.kill(signal);
      } catch {
        // ignore
      }
    }
    return;
  }
  try {
    process.kill(-child.pid, signal);
    return;
  } catch {
    // Process group may have already gone away.
  }
  try {
    child.kill(signal);
  } catch {
    // ignore
  }
}

/**
 * Spawn a child process, stream stdout/stderr by line, and resolve on exit.
 * The child gets its own process group on POSIX so cancel() can kill the whole
 * tree (agents frequently spawn grandchildren).
 */
function runProcess(job, config, options = {}) {
  const {
    command,
    args = [],
    cwd,
    env = {},
    timeoutMs = 0,
    onLine,
    onStderrLine,
  } = options;

  return new Promise((resolve, reject) => {
    let child;
    try {
      child = spawn(command, args, {
        cwd,
        env: {
          ...process.env,
          NO_COLOR: '1',
          FORCE_COLOR: '0',
          TERM: 'dumb',
          WS_BRIDGE_JOB_ID: job.id,
          ...env,
        },
        stdio: ['ignore', 'pipe', 'pipe'],
        detached: process.platform !== 'win32',
        windowsHide: true,
      });
    } catch (err) {
      reject(err);
      return;
    }

    job.attachChild(child);
    const stdout = new LineSplitter();
    const stderr = new LineSplitter();
    const stderrTail = [];
    let settled = false;
    let timedOut = false;
    let killTimer = null;
    let timeoutTimer = null;

    const rememberStderr = (line) => {
      if (!line) return;
      stderrTail.push(line.length > 2000 ? line.slice(0, 2000) : line);
      if (stderrTail.length > 200) stderrTail.shift();
    };

    const finish = (result) => {
      if (settled) return;
      settled = true;
      if (timeoutTimer) clearTimeout(timeoutTimer);
      if (killTimer) clearTimeout(killTimer);
      job.detachChild(child);
      resolve({ ...result, timedOut, stderr: stderrTail.join('\n') });
    };

    const fail = (err) => {
      if (settled) return;
      settled = true;
      if (timeoutTimer) clearTimeout(timeoutTimer);
      if (killTimer) clearTimeout(killTimer);
      job.detachChild(child);
      reject(err);
    };

    const hardKill = () => {
      if (child.exitCode === null && !child.killed) killTree(child, 'SIGKILL');
    };

    if (timeoutMs > 0) {
      timeoutTimer = setTimeout(() => {
        timedOut = true;
        job.notice?.('⏱️ timeout reached, stopping process');
        killTree(child, 'SIGTERM');
        killTimer = setTimeout(hardKill, config.killGraceMs);
        killTimer.unref?.();
      }, timeoutMs);
      timeoutTimer.unref?.();
    }

    child.once('error', (err) => {
      if (err.code === 'ENOENT') {
        fail(new Error(`command not found: ${command}`));
        return;
      }
      fail(err);
    });

    child.stdout.on('data', (chunk) => {
      try {
        for (const line of stdout.push(chunk)) onLine?.(line);
      } catch (err) {
        killTree(child, 'SIGKILL');
        fail(err);
      }
    });

    child.stderr.on('data', (chunk) => {
      try {
        for (const line of stderr.push(chunk)) {
          rememberStderr(line);
          onStderrLine?.(line);
        }
      } catch (err) {
        killTree(child, 'SIGKILL');
        fail(err);
      }
    });

    child.once('close', (code, signal) => {
      try {
        for (const line of stdout.end()) onLine?.(line);
        for (const line of stderr.end()) {
          rememberStderr(line);
          onStderrLine?.(line);
        }
      } catch (err) {
        fail(err);
        return;
      }
      finish({ code, signal, stderrTail });
    });
  });
}

async function commandExists(command, env = process.env) {
  if (!command) return false;
  if (command.includes('/') || command.includes('\\')) {
    try {
      fsAccess(command);
      return true;
    } catch {
      return false;
    }
  }
  const pathValue = env.PATH || '';
  for (const dir of pathValue.split(require('node:path').delimiter)) {
    if (!dir) continue;
    try {
      fsAccess(require('node:path').join(dir, command));
      return true;
    } catch {
      // keep looking
    }
  }
  return false;
}

function fsAccess(file) {
  require('node:fs').accessSync(file, require('node:fs').constants.X_OK);
}

module.exports = {
  LineSplitter,
  commandExists,
  killTree,
  runProcess,
};
