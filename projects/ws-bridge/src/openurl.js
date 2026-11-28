'use strict';

const { spawn } = require('node:child_process');
const { UsageError } = require('./args');
const { commandExists } = require('./process');

function validateHttpUrl(value) {
  let raw = String(value || '').trim();
  if (!raw) throw new UsageError('usage: /url <https://...>');
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) raw = `https://${raw}`;
  let url;
  try {
    url = new URL(raw);
  } catch {
    throw new UsageError(`not a valid URL: ${value}`);
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new UsageError('only http:// and https:// URLs can be opened');
  }
  return url.toString();
}

async function resolveOpener(config, platform = process.platform) {
  if (config.open.bin) {
    if (!(await commandExists(config.open.bin))) {
      throw new UsageError(`URL opener not found: ${config.open.bin}`);
    }
    return { command: config.open.bin, args: (url) => [url] };
  }

  if (platform === 'win32') {
    return {
      command: 'rundll32.exe',
      args: (url) => ['url.dll,FileProtocolHandler', url],
    };
  }
  if (platform === 'darwin') {
    return { command: 'open', args: (url) => [url] };
  }

  const candidates = [
    { command: 'xdg-open', args: (url) => [url] },
    { command: 'gio', args: (url) => ['open', url] },
    { command: 'sensible-browser', args: (url) => [url] },
  ];
  for (const candidate of candidates) {
    if (await commandExists(candidate.command)) return candidate;
  }
  throw new UsageError(
    'no URL opener found (tried xdg-open, gio, sensible-browser); set WS_BRIDGE_OPEN_BIN',
  );
}

async function openUrl(config, value, logger) {
  if (!config.open.enabled) {
    throw new UsageError('opening URLs on the host is disabled (set WS_BRIDGE_OPEN_URL=true)');
  }
  const url = validateHttpUrl(value);
  const opener = await resolveOpener(config);
  const args = opener.args(url);

  return new Promise((resolve, reject) => {
    let settled = false;
    let stderr = '';
    const child = spawn(opener.command, args, {
      detached: true,
      stdio: ['ignore', 'ignore', 'pipe'],
      windowsHide: true,
    });

    const finish = (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        child.unref();
      } catch {
        // ignore
      }
      if (err) reject(err);
      else resolve({ url, command: opener.command, args });
    };

    const timer = setTimeout(() => {
      logger?.debug?.(`[open] ${opener.command} did not exit within 3s; leaving it running`);
      finish();
    }, 3000);
    timer.unref?.();

    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
      if (stderr.length > 4000) stderr = stderr.slice(-4000);
    });
    child.once('error', (err) => {
      if (err.code === 'ENOENT') finish(new Error(`URL opener not found: ${opener.command}`));
      else finish(err);
    });
    child.once('close', (code) => {
      if (code === 0 || code === null) finish();
      else finish(new Error(`${opener.command} exited with code ${code}${stderr ? `: ${stderr.trim()}` : ''}`));
    });
  });
}

module.exports = { openUrl, resolveOpener, validateHttpUrl };
