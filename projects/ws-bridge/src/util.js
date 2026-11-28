'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { UsageError } = require('./args');

function expandHome(value) {
  if (!value) return value;
  if (value === '~') return os.homedir();
  if (value.startsWith('~/') || value.startsWith('~\\')) return path.join(os.homedir(), value.slice(2));
  return value;
}

function isInside(parent, child) {
  const relative = path.relative(parent, child);
  return relative === '' || (!relative.startsWith('..') && !path.isAbsolute(relative));
}

function resolveWorkingDir(config, requested, base) {
  const start = base || config.cwdDefault;
  const target = path.resolve(start, expandHome(String(requested || '.')));
  let stat;
  try {
    stat = fs.statSync(target);
  } catch {
    throw new UsageError(`directory does not exist: ${target}`);
  }
  if (!stat.isDirectory()) throw new UsageError(`not a directory: ${target}`);
  const realTarget = safeRealpath(target);
  const allowed = config.allowedCwds.some((root) => isInside(safeRealpath(root), realTarget));
  if (!allowed) {
    throw new UsageError(
      `directory is outside WS_BRIDGE_ALLOWED_CWDS: ${target}\nallowed roots: ${config.allowedCwds.join(', ')}`,
    );
  }
  return realTarget;
}

function safeRealpath(value) {
  try {
    return fs.realpathSync(value);
  } catch {
    return path.resolve(value);
  }
}

/** Digits/user part of a JID, ignoring the server and device suffix. */
function jidUser(value) {
  const raw = String(value || '').trim();
  if (!raw) return '';
  const user = raw.split('@')[0].split(':')[0];
  const digits = user.replace(/[^\d]/g, '');
  return digits || user.toLowerCase();
}

function sameUser(a, b) {
  const left = jidUser(a);
  const right = jidUser(b);
  return !!left && left === right;
}

/** True for a message from this account to this same account (note-to-self). */
function isSelfNote({ fromMe, from, to } = {}) {
  return !!fromMe && !!from && !!to && sameUser(from, to);
}

function tail(text, lines = 8) {
  return String(text || '')
    .trimEnd()
    .split(/\r?\n/)
    .slice(-lines)
    .join('\n');
}

module.exports = {
  expandHome,
  isInside,
  isSelfNote,
  jidUser,
  resolveWorkingDir,
  safeRealpath,
  sameUser,
  tail,
};
