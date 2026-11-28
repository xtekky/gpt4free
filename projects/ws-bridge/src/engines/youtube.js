'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { UsageError } = require('../args');
const {
  cleanup,
  createZip,
  downloadAudio,
  formatBytes,
  infoText,
  resolveVideo,
  sanitizeFilename,
  tempDir,
} = require('../youtube');
const { formatDuration } = require('../format');

async function runYoutube(job, ctx) {
  const { config, logger } = ctx;
  if (!config.youtube.enabled) {
    throw new UsageError('YouTube commands are disabled (set WS_BRIDGE_YOUTUBE=true)');
  }
  const query = job.prompt.trim();
  if (!query) {
    throw new UsageError('usage: /yt <search query or URL>\nexample: /yt techno');
  }

  const dir = tempDir('ws-bridge-yt-');
  try {
    job.notice(`🔎 searching YouTube: ${query}`);
    const resolved = await resolveVideo(job, config, query, {
      maxDurationSec: config.youtube.maxDurationSec,
      logger,
    });

    if (resolved.overLimit) {
      const shortest = resolved.duration ? formatDuration(resolved.duration * 1000) : 'unknown duration';
      throw new Error(
        `no YouTube result under ${Math.round(config.youtube.maxDurationSec / 60)} min ` +
          `(shortest: ${shortest}). Increase WS_BRIDGE_YT_MAX_DURATION.`,
      );
    }

    const durationText = resolved.duration ? formatDuration(resolved.duration * 1000) : 'unknown';
    job.notice(`🎵 ${resolved.title}\n${durationText} · ${resolved.uploader || 'YouTube'}`);

    job.notice('⬇️ downloading audio...');
    const { audio, cover, size } = await downloadAudio(job, config, resolved, dir);

    // Package silently; the final media message is enough.
    const infoFile = path.join(dir, 'info.txt');
    fs.writeFileSync(infoFile, `${infoText(resolved, query)}\nAudio: ${formatBytes(size)}\n`);
    const zipFile = path.join(dir, `youtube-${sanitizeFilename(resolved.id)}.zip`);
    const zipSize = createZip(
      {
        'audio.mp3': audio,
        'cover.jpg': cover,
        'info.txt': infoFile,
      },
      zipFile,
    );
    if (zipSize > config.youtube.maxFileMb * 1024 * 1024) {
      throw new Error(
        `zip is ${formatBytes(zipSize)}, larger than WS_BRIDGE_YT_MAX_FILE_MB=${config.youtube.maxFileMb}`,
      );
    }

    const caption =
      `🎵 ${resolved.title}\n` +
      `${resolved.url}\n` +
      `${durationText} · ${formatBytes(zipSize)}` +
      (resolved.uploader ? ` · ${resolved.uploader}` : '');
    // Send quietly; WhatsApp shows upload progress.
    await job.sendMedia(zipFile, {
      caption,
      filename: path.basename(zipFile),
      mimetype: 'application/zip',
      asDocument: true,
    });

    job.setMeta({
      videoId: resolved.id,
      title: resolved.title,
      url: resolved.url,
      duration: resolved.duration,
      zipSize,
    });
  } finally {
    cleanup(dir);
  }
}

module.exports = { runYoutube };
