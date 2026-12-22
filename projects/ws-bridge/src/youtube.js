'use strict';

const fs = require('node:fs');
const fsp = fs.promises;
const os = require('node:os');
const path = require('node:path');
const { zipSync, strToU8 } = require('fflate');
const { runProcess, commandExists } = require('./process');
const { ensureYtdlp, expectedPath } = require('./tools/ytdlp');
const { formatBytes, formatDuration, oneLine, tail } = require('./format');

const YT_URL_RE = /^https?:\/\//i;
const YOUTUBE_RE = /(^|\.)youtube\.com$|(^|\.)youtu\.be$/i;

function isUrl(value) {
  return YT_URL_RE.test(String(value || '').trim());
}

function isYoutubeUrl(value) {
  try {
    const url = new URL(value);
    return YOUTUBE_RE.test(url.hostname);
  } catch {
    return false;
  }
}

function sanitizeFilename(value, fallback = 'video') {
  const clean = String(value || '')
    .normalize('NFKD')
    .replace(/[^\w.-]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '')
    .slice(0, 80);
  return clean || fallback;
}

function videoDuration(video) {
  const duration = Number(video?.duration);
  return Number.isFinite(duration) && duration > 0 ? duration : null;
}

function videoUrl(video) {
  if (video?.webpage_url) return video.webpage_url;
  if (video?.url && isUrl(video.url)) return video.url;
  if (video?.id) return `https://www.youtube.com/watch?v=${video.id}`;
  return '';
}

function videoThumbnail(video) {
  const thumbnails = Array.isArray(video?.thumbnails) ? video.thumbnails.filter((item) => item?.url) : [];
  if (thumbnails.length) {
    const sorted = thumbnails
      .slice()
      .sort((a, b) => (Number(b.width) || 0) * (Number(b.height) || 0) - (Number(a.width) || 0) * (Number(a.height) || 0));
    return sorted[0].url;
  }
  if (video?.thumbnail) return video.thumbnail;
  if (video?.id) return `https://i.ytimg.com/vi/${video.id}/hqdefault.jpg`;
  return '';
}

function ytdlpBaseArgs(config) {
  const args = ['--no-warnings', '--no-call-home'];
  if (config.youtube.cookies) args.push('--cookies', config.youtube.cookies);
  return args;
}

function ffmpegArgs(config) {
  const bin = config.youtube.ffmpeg;
  if (bin && (bin.includes('/') || bin.includes('\\'))) return ['--ffmpeg-location', bin];
  return [];
}

async function runYtdlp(job, config, bin, args, { cwd, timeoutMs, onLine } = {}) {
  const stderr = [];
  const result = await runProcess(job, config, {
    command: bin,
    args,
    cwd: cwd || config.cwdDefault,
    timeoutMs: timeoutMs === undefined ? config.youtube.timeoutMs : timeoutMs,
    onLine: (line) => {
      if (line) onLine?.(line);
    },
    onStderrLine: (line) => {
      stderr.push(line);
    },
  });
  if (job.cancelRequested) throw new Error(job.cancelReason || 'stopped');
  if (result.timedOut) {
    throw new Error(`yt-dlp timed out after ${Math.round((timeoutMs ?? config.youtube.timeoutMs) / 1000)}s`);
  }
  if (result.code !== 0) {
    const detail = stderr.length ? `\n${tail(stderr.join('\n'), 8)}` : '';
    throw new Error(`yt-dlp exited with code ${result.code}${detail}`);
  }
  return result;
}

async function ensureFfmpeg(config) {
  if (await commandExists(config.youtube.ffmpeg)) return true;
  if (expectedPath(config.youtube.ffmpeg) && fs.existsSync(config.youtube.ffmpeg)) return true;
  throw new Error(
    `ffmpeg not found (${config.youtube.ffmpeg}); install ffmpeg or set WS_BRIDGE_FFMPEG_BIN`,
  );
}

/**
 * Search YouTube (or resolve a URL) with yt-dlp. Returns the chosen entry and
 * whether it exceeds the requested duration limit.
 */
async function resolveVideo(job, config, query, { maxDurationSec = config.youtube.maxDurationSec, logger } = {}) {
  const text = String(query || '').trim();
  if (!text) throw new Error('usage: /yt <search query or URL>');

  const bin = await ensureYtdlp(config, logger || { info: () => {}, warn: () => {} });
  const direct = isUrl(text);
  const target = direct ? text : `ytsearch${config.youtube.searchResults}:${text.replace(/\s+/g, ' ')}`;
  const args = [
    '--dump-single-json',
    '--skip-download',
    ...ytdlpBaseArgs(config),
    ...(direct ? ['--no-playlist'] : ['--flat-playlist']),
    target,
  ];

  let output = '';
  await runYtdlp(job, config, bin, args, {
    timeoutMs: 90_000,
    onLine: (line) => {
      output += line;
    },
  });

  let data;
  try {
    data = JSON.parse(output);
  } catch {
    throw new Error(`cannot parse yt-dlp metadata: ${oneLine(output, 300)}`);
  }

  const entries = Array.isArray(data?.entries) ? data.entries : [data];
  const usable = entries.filter((entry) => entry && entry.id && !entry.is_live);
  if (!usable.length) throw new Error('YouTube returned no usable results');

  const limit = Number(maxDurationSec) || 0;
  const within = usable.filter((entry) => {
    const duration = videoDuration(entry);
    return !limit || !duration || duration <= limit;
  });

  let chosen;
  let overLimit = false;
  if (within.length) {
    chosen = within[0];
  } else {
    chosen = usable
      .slice()
      .sort((a, b) => (videoDuration(a) || Number.MAX_SAFE_INTEGER) - (videoDuration(b) || Number.MAX_SAFE_INTEGER))[0];
    overLimit = true;
  }

  return {
    bin,
    chosen,
    entries: usable,
    overLimit,
    url: videoUrl(chosen),
    title: chosen.title || chosen.id,
    id: chosen.id,
    duration: videoDuration(chosen),
    uploader: chosen.channel || chosen.uploader || '',
  };
}

async function fetchToFile(url, destination, { timeoutMs = 60_000, maxBytes = 100 * 1024 * 1024 } = {}) {
  const response = await fetch(url, {
    redirect: 'follow',
    headers: { 'User-Agent': 'ws-bridge/0.1' },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) throw new Error(`download failed: HTTP ${response.status} from ${url}`);
  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length > maxBytes) {
    throw new Error(`file is too large: ${formatBytes(buffer.length)} (limit ${formatBytes(maxBytes)})`);
  }
  await fsp.mkdir(path.dirname(destination), { recursive: true });
  await fsp.writeFile(destination, buffer);
  return { path: destination, size: buffer.length, contentType: response.headers.get('content-type') || '' };
}

async function ensureCover(video, dir, config) {
  const target = path.join(dir, 'cover.jpg');
  const url = videoThumbnail(video);
  if (url) {
    try {
      await fetchToFile(url, target, { timeoutMs: 30_000, maxBytes: 10 * 1024 * 1024 });
      return target;
    } catch {
      // fall through to the predictable hqdefault URL
    }
  }
  if (video?.id) {
    await fetchToFile(`https://i.ytimg.com/vi/${video.id}/hqdefault.jpg`, target, {
      timeoutMs: 30_000,
      maxBytes: 10 * 1024 * 1024,
    });
    return target;
  }
  return null;
}

function findFile(dir, extensions) {
  const files = fs.readdirSync(dir);
  for (const ext of extensions) {
    const match = files.find((file) => file.toLowerCase().endsWith(ext));
    if (match) return path.join(dir, match);
  }
  return null;
}

async function downloadAudio(job, config, resolved, dir, { maxFileMb = config.youtube.maxFileMb, timeoutMs } = {}) {
  await ensureFfmpeg(config);
  const args = [
    '--no-playlist',
    '--no-warnings',
    '--no-progress',
    '--extract-audio',
    '--audio-format',
    'mp3',
    '--audio-quality',
    config.youtube.audioQuality,
    '--write-thumbnail',
    '--convert-thumbnails',
    'jpg',
    '--output',
    path.join(dir, '%(id)s.%(ext)s'),
    ...ytdlpBaseArgs(config),
    ...ffmpegArgs(config),
    resolved.url,
  ];
  await runYtdlp(job, config, resolved.bin, args, { cwd: dir, timeoutMs });
  const audio = findFile(dir, ['.mp3']);
  if (!audio) throw new Error(`yt-dlp finished but produced no mp3 in ${dir}`);
  const size = fs.statSync(audio).size;
  if (size > maxFileMb * 1024 * 1024) {
    throw new Error(
      `audio is ${formatBytes(size)}, larger than ${maxFileMb} MB (WS_BRIDGE_YT_MAX_FILE_MB / WS_BRIDGE_PLAY_MAX_FILE_MB)`,
    );
  }
  const cover =
    findFile(dir, ['.jpg', '.jpeg', '.png', '.webp']) ||
    (await ensureCover(resolved.chosen, dir, config).catch(() => null));
  return { audio, cover, size };
}

async function downloadVideo(job, config, resolved, dir, { height = config.play.height, maxFileMb = config.play.maxFileMb } = {}) {
  await ensureFfmpeg(config);
  const format =
    `bestvideo[ext=mp4][height<=${height}]+bestaudio[ext=m4a]/` +
    `best[ext=mp4][height<=${height}]/best[height<=${height}]/best`;
  const args = [
    '--no-playlist',
    '--no-warnings',
    '--no-progress',
    '-f',
    format,
    '--merge-output-format',
    'mp4',
    '--output',
    path.join(dir, '%(id)s.%(ext)s'),
    ...ytdlpBaseArgs(config),
    ...ffmpegArgs(config),
    resolved.url,
  ];
  await runYtdlp(job, config, resolved.bin, args, { cwd: dir, timeoutMs: config.play.timeoutMs });
  const video = findFile(dir, ['.mp4', '.mkv', '.webm']);
  if (!video) throw new Error(`yt-dlp finished but produced no video in ${dir}`);
  const size = fs.statSync(video).size;
  if (size > maxFileMb * 1024 * 1024) {
    const error = new Error(`video is ${formatBytes(size)}, larger than ${maxFileMb} MB`);
    error.code = 'TOO_LARGE';
    error.size = size;
    throw error;
  }
  return { video, size };
}

function createZip(files, destination) {
  const entries = {};
  for (const [name, file] of Object.entries(files)) {
    if (file) entries[name] = new Uint8Array(fs.readFileSync(file));
  }
  const archive = zipSync(entries, { level: 6 });
  fs.writeFileSync(destination, Buffer.from(archive));
  return fs.statSync(destination).size;
}

function infoText(resolved, query, extra = '') {
  const duration = resolved.duration ? formatDuration(resolved.duration * 1000) : 'unknown';
  return [
    `Title: ${resolved.title}`,
    `Channel: ${resolved.uploader || 'unknown'}`,
    `Duration: ${duration}`,
    `URL: ${resolved.url}`,
    `Query: ${query}`,
    extra,
  ]
    .filter(Boolean)
    .join('\n');
}

function tempDir(prefix = 'ws-bridge-yt-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function cleanup(dir) {
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // best effort
  }
}

module.exports = {
  cleanup,
  createZip,
  downloadAudio,
  downloadVideo,
  ensureCover,
  fetchToFile,
  findFile,
  formatBytes,
  infoText,
  isUrl,
  isYoutubeUrl,
  resolveVideo,
  sanitizeFilename,
  tempDir,
  videoDuration,
  videoThumbnail,
  videoUrl,
  ytdlpBaseArgs,
};
