'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');

let transcriberPromise = null;
let transcriberKey = '';

const EXTENSIONS = {
  'audio/ogg': '.ogg',
  'audio/opus': '.opus',
  'audio/mpeg': '.mp3',
  'audio/mp3': '.mp3',
  'audio/mp4': '.m4a',
  'audio/m4a': '.m4a',
  'audio/x-m4a': '.m4a',
  'audio/aac': '.aac',
  'audio/wav': '.wav',
  'audio/x-wav': '.wav',
  'audio/webm': '.webm',
  'video/mp4': '.mp4',
  'video/webm': '.webm',
};

function audioExtension(mimetype) {
  const type = String(mimetype || '').split(';')[0].trim().toLowerCase();
  return EXTENSIONS[type] || '.ogg';
}

const AUDIO_FILE_EXTENSIONS = new Set([
  '.aac', '.flac', '.m4a', '.mp3', '.oga', '.ogg', '.opus', '.wav',
]);

function isAudioMimetype(mimetype) {
  return String(mimetype || '').split(';')[0].trim().toLowerCase().startsWith('audio/');
}

/** Audio files sent out by the bridge; video files stay video. */
function isAudioFile(filePath, mimetype) {
  if (isAudioMimetype(mimetype)) return true;
  if (mimetype) return false;
  return AUDIO_FILE_EXTENSIONS.has(path.extname(String(filePath || '')).toLowerCase());
}

function normalizeSpeechText(text) {
  return String(text || '')
    .trim()
    .replace(/^(?:slash|forward slash)\s+/i, '/')
    .replace(/\s+/g, ' ')
    .trim();
}

function ffmpegToF32(input, output, { ffmpeg, maxSeconds, timeoutMs }) {
  return new Promise((resolve, reject) => {
    const args = ['-hide_banner', '-loglevel', 'error', '-y', '-i', input];
    if (maxSeconds > 0) args.push('-t', String(maxSeconds));
    args.push('-ar', '16000', '-ac', '1', '-f', 'f32le', output);

    let stderr = '';
    let settled = false;
    const child = spawn(ffmpeg, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        child.kill('SIGKILL');
      } catch {
        // ignore
      }
      reject(new Error(`ffmpeg audio conversion timed out after ${Math.round(timeoutMs / 1000)}s`));
    }, timeoutMs);
    timer.unref?.();

    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
      if (stderr.length > 8000) stderr = stderr.slice(-8000);
    });
    child.once('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (err.code === 'ENOENT') {
        reject(new Error(`ffmpeg not found (${ffmpeg}); install ffmpeg or set WS_BRIDGE_STT_FFMPEG`));
      } else {
        reject(err);
      }
    });
    child.once('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg exited with code ${code}${stderr ? `: ${stderr.trim()}` : ''}`));
    });
  });
}

async function getTranscriber(config, logger) {
  const key = `${config.stt.model}|${config.stt.cacheDir}`;
  if (transcriberKey === key && transcriberPromise) return transcriberPromise;

  transcriberKey = key;
  transcriberPromise = (async () => {
    let transformers;
    try {
      transformers = await import('@huggingface/transformers');
    } catch (err) {
      throw new Error(
        `speech-to-text dependency missing (${err.message}); run: npm install @huggingface/transformers`,
      );
    }
    const { pipeline, env } = transformers;
    env.cacheDir = config.stt.cacheDir;
    env.allowRemoteModels = true;
    logger.info(
      `[stt] loading model ${config.stt.model} (first use downloads it to ${config.stt.cacheDir})`,
    );
    const started = Date.now();
    const pipelineOptions = {};
    if (config.stt.dtype && !/^(auto|default|none)$/i.test(config.stt.dtype)) {
      pipelineOptions.dtype = config.stt.dtype;
    }
    const transcriber = await pipeline(
      'automatic-speech-recognition',
      config.stt.model,
      pipelineOptions,
    );
    logger.info(`[stt] model ready in ${((Date.now() - started) / 1000).toFixed(1)}s`);
    return transcriber;
  })();

  try {
    return await transcriberPromise;
  } catch (err) {
    transcriberPromise = null;
    transcriberKey = '';
    throw err;
  }
}

async function runTranscription(buffer, mimetype, config, logger) {
  if (!config.stt.enabled) throw new Error('speech-to-text is disabled (WS_BRIDGE_STT=false)');
  if (!buffer || !buffer.length) throw new Error('empty audio');

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-stt-'));
  try {
    const input = path.join(dir, `audio${audioExtension(mimetype)}`);
    const pcmFile = path.join(dir, 'audio.f32');
    fs.writeFileSync(input, buffer);
    await ffmpegToF32(input, pcmFile, {
      ffmpeg: config.stt.ffmpeg,
      maxSeconds: config.stt.maxSeconds,
      timeoutMs: config.stt.timeoutMs,
    });

    const raw = fs.readFileSync(pcmFile);
    const samples = Math.floor(raw.byteLength / 4);
    if (!samples) throw new Error('audio contained no samples');
    const audio = new Float32Array(samples);
    for (let i = 0; i < samples; i += 1) audio[i] = raw.readFloatLE(i * 4);

    const transcriber = await getTranscriber(config, logger);
    const options = {
      task: 'transcribe',
      chunk_length_s: 30,
      stride_length_s: 5,
    };
    if (config.stt.language && !/^(auto|detect|none)$/i.test(config.stt.language)) {
      options.language = config.stt.language;
    }
    const result = await transcriber(audio, options);
    return normalizeSpeechText(result?.text || '');
  } finally {
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch {
      // best effort
    }
  }
}

// One model instance is shared by incoming and outgoing audio; keep calls
// sequential so a burst of voice notes cannot race the same pipeline.
let transcriptionQueue = Promise.resolve();
function transcribeBuffer(buffer, mimetype, config, logger) {
  const next = transcriptionQueue.then(() => runTranscription(buffer, mimetype, config, logger));
  transcriptionQueue = next.catch(() => {});
  return next;
}

module.exports = {
  audioExtension,
  isAudioFile,
  isAudioMimetype,
  normalizeSpeechText,
  transcribeBuffer,
};
