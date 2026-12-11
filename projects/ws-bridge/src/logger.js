'use strict';

const util = require('node:util');

const LEVELS = {
  error: 0,
  warn: 1,
  info: 2,
  debug: 3,
  trace: 4,
};

function createLogger(level = 'info', { stdout = process.stdout, stderr = process.stderr, prefix = '' } = {}) {
  const threshold = LEVELS[String(level).toLowerCase()] ?? LEVELS.info;

  const write = (name, args) => {
    if (LEVELS[name] > threshold) return;
    const stream = LEVELS[name] <= LEVELS.warn ? stderr : stdout;
    const stamp = new Date().toISOString().slice(11, 23);
    const head = `${stamp} ${name.toUpperCase().padEnd(5)}${prefix ? ` [${prefix}]` : ''}`;
    const line = util.format(...args);
    stream.write(`${head} ${line}\n`);
  };

  const logger = {
    level,
    error: (...args) => write('error', args),
    warn: (...args) => write('warn', args),
    info: (...args) => write('info', args),
    debug: (...args) => write('debug', args),
    trace: (...args) => write('trace', args),
    child(name) {
      return createLogger(level, {
        stdout,
        stderr,
        prefix: prefix ? `${prefix}:${name}` : name,
      });
    },
  };
  return logger;
}

module.exports = { createLogger, LEVELS };
