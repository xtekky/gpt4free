'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { UsageError, parseLeadingOptions } = require('../args');
const { formatBytes } = require('../format');

const OPTIONS = {
  '--count': { key: 'count', value: true },
  '--n': { key: 'count', value: true },
  '-n': { key: 'count', value: true },
  '--model': { key: 'model', value: true },
  '-m': { key: 'model', value: true },
  '--size': { key: 'size', value: true },
  '--document': { key: 'document', bool: true },
};

function extensionFor(contentType, url) {
  const type = String(contentType || '').toLowerCase();
  if (type.includes('image/png')) return '.png';
  if (type.includes('image/webp')) return '.webp';
  if (type.includes('image/gif')) return '.gif';
  if (type.includes('image/jpeg') || type.includes('image/jpg')) return '.jpg';
  try {
    const ext = path.extname(new URL(url).pathname).toLowerCase();
    if (['.png', '.jpg', '.jpeg', '.webp', '.gif'].includes(ext)) return ext === '.jpeg' ? '.jpg' : ext;
  } catch {
    // ignore
  }
  return '.jpg';
}

function extractImage(payload) {
  const data = payload?.data || payload?.images || payload;
  const first = Array.isArray(data) ? data[0] : data;
  if (!first) return null;
  if (typeof first === 'string') {
    if (first.startsWith('data:')) return { dataUri: first };
    if (/^https?:\/\//i.test(first)) return { url: first };
    return { base64: first };
  }
  const url = first.url || first.image_url || first.image;
  const b64 = first.b64_json || first.base64 || first.b64;
  if (url) return { url, revisedPrompt: first.revised_prompt };
  if (b64) return { base64: b64, revisedPrompt: first.revised_prompt };
  if (first.data) return extractImage(first);
  return null;
}

function headersFor(config) {
  const headers = {
    'Content-Type': 'application/json',
    Accept: 'application/json',
    'User-Agent': 'ws-bridge/0.1 (+https://github.com/xtekky/gpt4free)',
    ...config.images.headers,
  };
  if (config.images.apiKey) headers.Authorization = `Bearer ${config.images.apiKey}`;
  return headers;
}

async function withAbort(job, timeoutMs, fn) {
  const controller = new AbortController();
  const onAbort = () => controller.abort(new Error(job.cancelReason || 'stopped'));
  job.signal.addEventListener('abort', onAbort, { once: true });
  const timer =
    timeoutMs > 0
      ? setTimeout(() => controller.abort(new Error('image request timed out')), timeoutMs)
      : null;
  timer?.unref?.();
  try {
    return await fn(controller.signal);
  } finally {
    if (timer) clearTimeout(timer);
    job.signal.removeEventListener('abort', onAbort);
  }
}

async function saveImage(config, image, destination, job) {
  if (image.dataUri) {
    const match = /^data:([^;]+);base64,([\s\S]+)$/.exec(image.dataUri);
    if (!match) throw new Error('image response contained an invalid data URI');
    const buffer = Buffer.from(match[2], 'base64');
    const ext = extensionFor(match[1], '');
    const file = `${destination}${ext}`;
    fs.writeFileSync(file, buffer);
    return { file, mimetype: match[1], size: buffer.length };
  }
  if (image.base64) {
    const buffer = Buffer.from(image.base64, 'base64');
    const file = `${destination}.png`;
    fs.writeFileSync(file, buffer);
    return { file, mimetype: 'image/png', size: buffer.length };
  }
  if (!image.url) throw new Error('image response had neither url nor b64_json');

  const response = await withAbort(job, config.images.timeoutMs, (signal) =>
    fetch(image.url, {
      redirect: 'follow',
      headers: { 'User-Agent': 'ws-bridge/0.1' },
      signal,
    }),
  );
  if (!response.ok) {
    throw new Error(`image download failed: HTTP ${response.status} from ${image.url}`);
  }
  const contentType = response.headers.get('content-type') || '';
  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length > 40 * 1024 * 1024) {
    throw new Error(`image is too large (${formatBytes(buffer.length)})`);
  }
  const ext = extensionFor(contentType, image.url);
  const file = `${destination}${ext}`;
  fs.writeFileSync(file, buffer);
  return { file, mimetype: contentType || `image/${ext.slice(1)}`, size: buffer.length };
}

function parseSize(size) {
  const match = /^(\d{2,5})x(\d{2,5})$/i.exec(String(size || '').trim());
  if (!match) return { width: 1024, height: 1024 };
  return {
    width: Math.min(2048, Math.max(128, Number(match[1]))),
    height: Math.min(2048, Math.max(128, Number(match[2]))),
  };
}

async function savePollinations(config, prompt, model, size, destination, job) {
  const { width, height } = parseSize(size);
  const base = config.images.fallbackBaseUrl.replace(/\/+$/, '');
  const seed = Math.floor(Math.random() * 2_147_483_647);
  const url =
    `${base}/${encodeURIComponent(prompt)}` +
    `?width=${width}&height=${height}&nologo=true&model=${encodeURIComponent(model)}&seed=${seed}`;
  const headers = { 'User-Agent': 'ws-bridge/0.1' };
  if (config.images.pollinationsKey) headers.Authorization = `Bearer ${config.images.pollinationsKey}`;

  const retries = Math.max(0, config.images.rateLimitRetries || 0);
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const response = await withAbort(job, config.images.timeoutMs, (signal) =>
      fetch(url, { redirect: 'follow', headers, signal }),
    );

    if (response.ok) {
      const contentType = response.headers.get('content-type') || '';
      if (!contentType.startsWith('image/')) {
        throw new Error(`Pollinations returned ${contentType || 'an unknown content type'}`);
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      if (buffer.length > 40 * 1024 * 1024) {
        throw new Error(`image is too large (${formatBytes(buffer.length)})`);
      }
      const ext = extensionFor(contentType, url);
      const file = `${destination}${ext}`;
      fs.writeFileSync(file, buffer);
      return { file, mimetype: contentType, size: buffer.length, via: 'pollinations' };
    }

    const detail = await response.text().catch(() => '');
    if ((response.status === 402 || response.status === 429) && attempt < retries) {
      const retryMatch = /retry after\s+(\d+)\s*s/i.exec(detail);
      const headerDelay = Number(response.headers.get('retry-after'));
      const waitMs = Math.min(
        120_000,
        Math.max(
          1000,
          retryMatch ? Number(retryMatch[1]) * 1000 : 0,
          Number.isFinite(headerDelay) && headerDelay > 0 ? headerDelay * 1000 : 0,
          config.images.rateLimitWaitMs,
        ),
      );
      job.notice(`⏳ image service is rate-limited; waiting ${Math.ceil(waitMs / 1000)}s...`);
      await waitFor(waitMs, job);
      continue;
    }
    throw new Error(
      `Pollinations HTTP ${response.status}${detail ? `: ${detail.slice(0, 300)}` : ''}` +
        (response.status === 402 || response.status === 429
          ? '\nSet WS_BRIDGE_POLLINATIONS_API_KEY for a higher image limit.'
          : ''),
    );
  }
  throw new Error('Pollinations image generation failed');
}

function waitFor(ms, job) {
  return new Promise((resolve, reject) => {
    if (job.cancelRequested) {
      reject(new Error(job.cancelReason || 'stopped'));
      return;
    }
    const timer = setTimeout(() => {
      job.signal.removeEventListener('abort', onAbort);
      resolve();
    }, Math.max(0, ms));
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error(job.cancelReason || 'stopped'));
    };
    job.signal.addEventListener('abort', onAbort, { once: true });
  });
}

async function generateViaApi(config, prompt, model, size, destination, job) {
  const payload = await withAbort(job, config.images.timeoutMs, async (signal) => {
    const response = await fetch(`${config.images.baseUrl}/images/generations`, {
      method: 'POST',
      headers: headersFor(config),
      body: JSON.stringify({ model, prompt, n: 1, size }),
      signal,
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      throw new Error(
        `image API HTTP ${response.status} ${response.statusText}` +
          (detail ? `: ${detail.slice(0, 800)}` : ''),
      );
    }
    return response.json();
  });

  const image = extractImage(payload);
  if (!image) throw new Error('image API returned no image');
  return saveImage(config, image, destination, job);
}

async function runImage(job, ctx) {
  const { config, logger } = ctx;
  const parsed = parseLeadingOptions(job.prompt, OPTIONS);
  const prompt = parsed.prompt.trim();
  if (!prompt) {
    throw new UsageError('usage: /gen [--n 1] [--model flux] <prompt>\nexample: /gen a red apple on a table');
  }

  const count = Math.min(
    config.images.maxCount,
    Math.max(1, Number(parsed.flags.count) || config.images.count),
  );
  const model = parsed.flags.model || config.images.model;
  const size = parsed.flags.size || config.images.size;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ws-bridge-gen-'));

  try {
    const files = [];
    for (let index = 0; index < count; index += 1) {
      if (job.cancelRequested) throw new Error(job.cancelReason || 'stopped');
      job.notice(`🎨 generating image ${index + 1}/${count}...`);
      const destination = path.join(dir, `image-${index + 1}`);
      let saved;
      if (config.images.provider === 'pollinations') {
        saved = await savePollinations(config, prompt, model, size, destination, job);
      } else {
        try {
          saved = await generateViaApi(config, prompt, model, size, destination, job);
        } catch (err) {
          if (job.cancelRequested) throw err;
          if (config.images.provider === 'api' || !config.images.fallback) throw err;
          logger.warn(`[image] ${job.id}: API failed, falling back to Pollinations: ${err.message}`);
          job.notice(`⚠️ image API failed, using Pollinations fallback...`);
          try {
            saved = await savePollinations(config, prompt, model, size, destination, job);
          } catch (fallbackErr) {
            throw new Error(`${err.message}; Pollinations fallback also failed: ${fallbackErr.message}`);
          }
        }
      }

      files.push(saved.file);
      const caption =
        `🎨 ${prompt}` +
        (count > 1 ? ` (${index + 1}/${count})` : '') +
        `\n${model}${saved.via ? ` via ${saved.via}` : ''} · ${formatBytes(saved.size)}`;
      job.notice(`📤 sending image ${index + 1}/${count}...`);
      await job.sendMedia(saved.file, {
        caption,
        filename: path.basename(saved.file),
        mimetype: saved.mimetype,
        asDocument: parsed.flags.document || false,
      });
      logger.info(`[image] ${job.id}: sent ${saved.file} (${formatBytes(saved.size)})`);
    }
    job.setMeta({ model, count, prompt, files });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

module.exports = { OPTIONS, extractImage, extensionFor, runImage };
