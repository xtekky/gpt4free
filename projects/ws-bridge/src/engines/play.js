'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { UsageError, parseLeadingOptions } = require('../args');
const { formatBytes, formatDuration } = require('../format');
const { expandHome, isInside, safeRealpath } = require('../util');
const { openUrl } = require('../openurl');
const {
  cleanup,
  downloadAudio,
  downloadVideo,
  ensureCover,
  fetchToFile,
  isUrl,
  isYoutubeUrl,
  resolveVideo,
  tempDir,
} = require('../youtube');

const OPTIONS = {
  '--audio': { key: 'audio', bool: true },
  '-a': { key: 'audio', bool: true },
  '--video': { key: 'video', bool: true },
  '--height': { key: 'height', value: true },
  '--max-mb': { key: 'maxMb', value: true },
  '--max-duration': { key: 'maxDuration', value: true },
  '--document': { key: 'document', bool: true },
};

const MIME = {
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mkv': 'video/x-matroska',
  '.mov': 'video/quicktime',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
  '.aac': 'audio/aac',
  '.ogg': 'audio/ogg',
  '.oga': 'audio/ogg',
  '.wav': 'audio/wav',
  '.flac': 'audio/flac',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
};

function resolveLocalFile(config, requested, base) {
  const target = safeRealpath(path.resolve(base, expandHome(String(requested || ''))));
  const stat = fs.statSync(target);
  if (!stat.isFile()) throw new UsageError(`not a file: ${target}`);
  if (!config.allowedCwds.some((root) => isInside(safeRealpath(root), target))) {
    throw new UsageError(`file is outside WS_BRIDGE_ALLOWED_CWDS: ${target}`);
  }
  return { file: target, size: stat.size, ext: path.extname(target).toLowerCase() };
}

function mediaOptions(ext, { asDocument = false } = {}) {
  const mimetype = MIME[ext] || 'application/octet-stream';
  const isVideo = mimetype.startsWith('video/');
  const isAudio = mimetype.startsWith('audio/');
  const isImage = mimetype.startsWith('image/');
  return {
    mimetype,
    asDocument: asDocument || (!isVideo && !isAudio && !isImage),
  };
}

async function sendLinkFallback(job, config, resolved, dir, reason) {
  const caption =
    `🎬 ${resolved.title}\n${resolved.url}\n` +
    (resolved.duration ? `${formatDuration(resolved.duration * 1000)} · ` : '') +
    reason;
  try {
    const cover = await ensureCover(resolved.chosen, dir, config);
    await job.sendMedia(cover, { caption });
    return;
  } catch {
    job.append(`${caption}\n`);
  }
}

async function runPlay(job, ctx) {
  const { config, logger } = ctx;
  if (!config.youtube.enabled) {
    throw new UsageError('YouTube commands are disabled (set WS_BRIDGE_YOUTUBE=true)');
  }

  const parsed = parseLeadingOptions(job.prompt, OPTIONS);
  const input = parsed.prompt.trim();
  if (!input) {
    throw new UsageError(
      'usage: /play [--audio] <query|URL|local file>\nexamples:\n/play techno\n/play --audio lofi\n/open https://youtu.be/...',
    );
  }

  const chat = ctx.state.getChat(job.chatId);
  const baseCwd = chat.cwd || config.cwdDefault;
  const maxMb = Number(parsed.flags.maxMb) || config.play.maxFileMb;
  const maxDuration = Number(parsed.flags.maxDuration) || config.play.maxDurationSec;
  const height = Number(parsed.flags.height) || config.play.height;
  const wantAudio = parsed.flags.video ? false : parsed.flags.audio || config.play.defaultAudio;

  // /open or /play with an existing local file sends that file as playable media.
  if (!isUrl(input)) {
    const candidate = path.resolve(baseCwd, expandHome(input));
    if (fs.existsSync(candidate)) {
      const local = resolveLocalFile(config, input, baseCwd);
      if (local.size > maxMb * 1024 * 1024) {
        throw new Error(
          `file is ${formatBytes(local.size)}, larger than WS_BRIDGE_PLAY_MAX_FILE_MB=${maxMb}`,
        );
      }
      const options = mediaOptions(local.ext, { asDocument: parsed.flags.document || config.play.asDocument });
      const caption = `📂 ${path.basename(local.file)} · ${formatBytes(local.size)}`;
      job.notice(`📤 sending ${path.basename(local.file)}...`);
      await job.sendMedia(local.file, {
        caption,
        filename: path.basename(local.file),
        ...options,
      });
      job.setMeta({ file: local.file, size: local.size, mimetype: options.mimetype });
      return;
    }
  }

  const dir = tempDir('ws-bridge-play-');
  try {
    // A direct non-YouTube URL is downloaded as-is.
    if (isUrl(input) && !isYoutubeUrl(input)) {
      job.notice(`⬇️ downloading ${input}...`);
      const raw = path.join(dir, 'download.bin');
      const result = await fetchToFile(input, raw, {
        timeoutMs: config.play.timeoutMs,
        maxBytes: maxMb * 1024 * 1024,
      });
      const type = String(result.contentType || '');
      let ext = '.bin';
      if (type.includes('video/mp4')) ext = '.mp4';
      else if (type.includes('video/webm')) ext = '.webm';
      else if (type.includes('video/')) ext = '.mp4';
      else if (type.includes('audio/mpeg')) ext = '.mp3';
      else if (type.includes('audio/mp4')) ext = '.m4a';
      else if (type.includes('audio/')) ext = '.mp3';
      else if (type.includes('image/png')) ext = '.png';
      else if (type.includes('image/jpeg')) ext = '.jpg';
      else if (type.includes('image/')) ext = '.jpg';

      const urlExt = (() => {
        try {
          return path.extname(new URL(input).pathname).toLowerCase();
        } catch {
          return '';
        }
      })();
      const knownMediaExt = ['.mp4', '.webm', '.mkv', '.mov', '.mp3', '.m4a', '.ogg', '.wav', '.jpg', '.jpeg', '.png', '.gif', '.webp'];
      const isMedia =
        /^(video|audio|image)\//.test(type) || knownMediaExt.includes(urlExt);
      if (!isMedia) {
        job.notice(`🌐 opening ${input} on host...`);
        const opened = await openUrl(config, input, logger);
        job.append(`🌐 opened on host: ${opened.url}\n`);
        job.setMeta({ url: input, opened: true, command: opened.command });
        return;
      }

      const file = ext === '.bin' ? raw : path.join(dir, `download${ext}`);
      if (file !== raw) fs.renameSync(raw, file);
      const options = mediaOptions(ext, { asDocument: parsed.flags.document || config.play.asDocument });
      job.notice(`📤 sending ${formatBytes(result.size)}...`);
      await job.sendMedia(file, {
        caption: `🌐 ${input}`,
        filename: path.basename(file),
        ...options,
      });
      job.setMeta({ url: input, size: result.size, mimetype: options.mimetype });
      return;
    }

    job.notice(`🔎 searching YouTube: ${input}`);
    const resolved = await resolveVideo(job, config, input, {
      maxDurationSec: maxDuration,
      logger,
    });

    if (resolved.overLimit) {
      const shortest = resolved.duration
        ? formatDuration(resolved.duration * 1000)
        : 'unknown duration';
      await sendLinkFallback(
        job,
        config,
        resolved,
        dir,
        `too long to upload (shortest result ${shortest}); open the link to play`,
      );
      job.setMeta({ videoId: resolved.id, url: resolved.url, fallback: 'link', duration: resolved.duration });
      return;
    }

    const durationText = resolved.duration ? formatDuration(resolved.duration * 1000) : 'unknown';
    job.notice(`🎵 ${resolved.title}\n${durationText} · ${resolved.uploader || 'YouTube'}`);

    if (wantAudio) {
      job.notice('⬇️ downloading audio...');
      const { audio, size } = await downloadAudio(job, config, resolved, dir, {
        maxFileMb: maxMb,
        timeoutMs: config.play.timeoutMs,
      });
      job.notice(`📤 sending ${formatBytes(size)} audio...`);
      await job.sendMedia(audio, {
        caption: `🎵 ${resolved.title}\n${resolved.url}\n${durationText}`,
        filename: `${resolved.id}.mp3`,
        mimetype: 'audio/mpeg',
        asDocument: parsed.flags.document || config.play.asDocument,
      });
      job.setMeta({
        videoId: resolved.id,
        title: resolved.title,
        url: resolved.url,
        duration: resolved.duration,
        size,
        kind: 'audio',
      });
      return;
    }

    job.notice('⬇️ downloading video...');
    let video;
    try {
      video = await downloadVideo(job, config, resolved, dir, {
        height,
        maxFileMb: maxMb,
      });
    } catch (err) {
      if (err.code === 'TOO_LARGE') {
        await sendLinkFallback(
          job,
          config,
          resolved,
          dir,
          `${err.message}; open the link to play`,
        );
        job.setMeta({
          videoId: resolved.id,
          url: resolved.url,
          fallback: 'link',
          size: err.size,
          duration: resolved.duration,
        });
        return;
      }
      throw err;
    }

    const ext = path.extname(video.video).toLowerCase();
    const options = mediaOptions(ext, { asDocument: parsed.flags.document || config.play.asDocument });
    job.notice(`📤 sending ${formatBytes(video.size)} video...`);
    await job.sendMedia(video.video, {
      caption: `🎬 ${resolved.title}\n${resolved.url}\n${durationText} · ${formatBytes(video.size)}`,
      filename: `${resolved.id}${ext}`,
      ...options,
    });
    job.setMeta({
      videoId: resolved.id,
      title: resolved.title,
      url: resolved.url,
      duration: resolved.duration,
      size: video.size,
      kind: 'video',
    });
  } finally {
    cleanup(dir);
  }
}

module.exports = { OPTIONS, mediaOptions, resolveLocalFile, runPlay };
