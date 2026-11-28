'use strict';

const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { commandExists } = require('../process');

let installPromise = null;

function assetForPlatform() {
  if (process.platform === 'win32') return 'yt-dlp.exe';
  if (process.platform === 'darwin') return 'yt-dlp_macos';
  if (process.platform === 'linux' && process.arch === 'x64') return 'yt-dlp_linux';
  if (process.platform === 'linux' && process.arch === 'arm64') return 'yt-dlp_linux_aarch64';
  if (process.platform === 'linux' && process.arch === 'arm') return 'yt-dlp_linux_armv7l';
  return '';
}

function looksExecutable(file) {
  try {
    const stat = fs.statSync(file);
    if (!stat.isFile() || stat.size < 1_000_000) return false;
    fs.accessSync(file, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

async function downloadYtdlp(target, logger) {
  const asset = assetForPlatform();
  if (!asset) {
    throw new Error(
      `no automatic yt-dlp binary for ${process.platform}/${process.arch}; ` +
        'install yt-dlp and set WS_BRIDGE_YTDLP_BIN',
    );
  }
  const url = `https://github.com/yt-dlp/yt-dlp/releases/latest/download/${asset}`;
  logger.info(`[ytdlp] downloading ${asset} -> ${target}`);
  const response = await fetch(url, {
    redirect: 'follow',
    headers: { 'User-Agent': 'ws-bridge/0.1' },
    signal: AbortSignal.timeout(180_000),
  });
  if (!response.ok) {
    throw new Error(`download failed: HTTP ${response.status} ${response.statusText} from ${url}`);
  }
  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 1_000_000) {
    throw new Error(`downloaded yt-dlp is unexpectedly small (${buffer.length} bytes)`);
  }
  await fsp.mkdir(path.dirname(target), { recursive: true });
  await fsp.writeFile(target, buffer, { mode: 0o755 });
  await fsp.chmod(target, 0o755);
  const check = spawnSync(target, ['--version'], { encoding: 'utf8', timeout: 20_000 });
  if (check.status !== 0) {
    throw new Error(`downloaded yt-dlp does not run: ${check.stderr || check.stdout || 'unknown error'}`);
  }
  logger.info(`[ytdlp] installed ${check.stdout.trim()} at ${target}`);
  return target;
}

/**
 * Return a usable yt-dlp binary. If the configured command is missing and
 * auto-install is enabled, download the official standalone build into
 * <data>/bin (or the configured path).
 */
async function ensureYtdlp(config, logger) {
  const configured = config.youtube.bin || 'yt-dlp';
  if (expectedPath(configured) && looksExecutable(configured)) return configured;
  if (await commandExists(configured)) return configured;

  if (!config.youtube.autoInstall) {
    throw new Error(
      `yt-dlp not found (${configured}); install it or set WS_BRIDGE_YTDLP_BIN. ` +
        'Auto-install is disabled by WS_BRIDGE_YTDLP_AUTO_INSTALL=false.',
    );
  }

  const target = expectedPath(configured)
    ? configured
    : path.join(config.youtube.binDir, process.platform === 'win32' ? 'yt-dlp.exe' : 'yt-dlp');

  if (looksExecutable(target)) return target;

  if (!installPromise) {
    installPromise = downloadYtdlp(target, logger);
  }
  try {
    return await installPromise;
  } catch (err) {
    throw new Error(
      `yt-dlp is not installed and auto-install failed: ${err.message}\n` +
        'Install it manually (for example `pip install -U yt-dlp` or `apt install yt-dlp`) ' +
        'and set WS_BRIDGE_YTDLP_BIN.',
    );
  } finally {
    installPromise = null;
  }
}

function expectedPath(value) {
  return String(value || '').includes('/') || String(value || '').includes('\\');
}

module.exports = { assetForPlatform, ensureYtdlp, expectedPath, looksExecutable };
