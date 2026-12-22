'use strict';

const { UsageError } = require('../args');

function extractContent(payload) {
  if (!payload || typeof payload !== 'object') return { text: '', reasoning: '' };
  const choice = payload.choices?.[0];
  const delta = choice?.delta || choice?.message || {};
  let text = '';
  let reasoning = '';

  const read = (value) => {
    if (typeof value === 'string') return value;
    if (Array.isArray(value)) {
      return value
        .map((part) => {
          if (typeof part === 'string') return part;
          if (part && typeof part.text === 'string') return part.text;
          if (part && part.type === 'text' && typeof part.content === 'string') return part.content;
          return '';
        })
        .join('');
    }
    if (value && typeof value.text === 'string') return value.text;
    return '';
  };

  text = read(delta.content);
  if (!text && typeof choice?.text === 'string') text = choice.text;
  if (!text && typeof payload.text === 'string') text = payload.text;
  if (!text && typeof payload.content === 'string') text = payload.content;
  reasoning = read(delta.reasoning_content ?? delta.reasoning ?? payload.reasoning_content);
  return { text, reasoning };
}

/**
 * Incremental SSE parser. Accepts arbitrary chunk boundaries and understands
 * both LF and CRLF framing, comment lines and multi-line data fields.
 */
function createSseParser({ onData, onDone } = {}) {
  let buffer = '';
  let dataLines = [];
  let done = false;

  const flushEvent = () => {
    if (!dataLines.length) return;
    const data = dataLines.join('\n');
    dataLines = [];
    if (data.trim() === '[DONE]') {
      done = true;
      onDone?.();
      return;
    }
    try {
      onData?.(JSON.parse(data));
    } catch {
      // Some providers send keep-alives or non-JSON data. Ignore them.
    }
  };

  const processLine = (line) => {
    if (done) return;
    if (line === '') {
      flushEvent();
      return;
    }
    if (line.startsWith(':')) return;
    if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).replace(/^ /, ''));
    }
  };

  return {
    push(chunk) {
      if (done) return;
      buffer += String(chunk).replace(/\r\n/g, '\n').replace(/\r/g, '\n');
      let index;
      while ((index = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, index);
        buffer = buffer.slice(index + 1);
        processLine(line);
        if (done) return;
      }
    },
    end() {
      if (done) return;
      if (buffer) {
        processLine(buffer.replace(/\r$/, ''));
        buffer = '';
      }
      flushEvent();
      if (!done) {
        done = true;
        onDone?.();
      }
    },
    get done() {
      return done;
    },
  };
}

async function readErrorBody(response) {
  try {
    const text = await response.text();
    return text.length > 1200 ? `${text.slice(0, 1200)}…` : text;
  } catch {
    return '';
  }
}

function buildHeaders(config) {
  const headers = {
    'Content-Type': 'application/json',
    Accept: 'text/event-stream, application/json',
    'User-Agent': 'ws-bridge/0.1 (+https://github.com/xtekky/gpt4free)',
    ...config.g4f.headers,
  };
  if (config.g4f.apiKey) headers.Authorization = `Bearer ${config.g4f.apiKey}`;
  return headers;
}

function historyFor(chat, limit) {
  if (!limit) return [];
  return Array.isArray(chat.history) ? chat.history.slice(-limit) : [];
}

function retryAfterMs(response) {
  const raw = response.headers.get('retry-after');
  if (!raw) return null;
  const seconds = Number.parseInt(raw, 10);
  if (Number.isFinite(seconds) && seconds >= 0) return Math.min(15_000, seconds * 1000);
  const date = Date.parse(raw);
  if (Number.isFinite(date)) return Math.min(15_000, Math.max(0, date - Date.now()));
  return null;
}

function delay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason || new Error('cancelled'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener?.('abort', onAbort);
      resolve();
    }, Math.max(0, ms));
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason || new Error('cancelled'));
    };
    signal?.addEventListener?.('abort', onAbort, { once: true });
  });
}

async function runG4f(job, ctx) {
  const { config, state, logger } = ctx;
  const prompt = job.prompt.trim();
  if (!prompt) {
    throw new UsageError('usage: /g4f <prompt>');
  }
  if (typeof fetch !== 'function') {
    throw new Error('Node.js 20+ is required (global fetch is missing)');
  }

  const chat = state.getChat(job.chatId);
  const primaryModel = job.options.model || chat.model || config.g4f.model;
  const models = [...new Set([primaryModel, ...(config.g4f.fallbackModels || [])].filter(Boolean))];
  const systemPrompt = config.g4f.systemPrompt;
  const history = historyFor(chat, config.g4f.history);

  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  messages.push(...history);
  messages.push({ role: 'user', content: prompt });

  const body = {
    messages,
    stream: config.g4f.stream,
  };
  if (config.g4f.maxTokens > 0) body.max_tokens = config.g4f.maxTokens;
  if (config.g4f.temperature !== undefined) body.temperature = config.g4f.temperature;

  const controller = new AbortController();
  const onAbort = () => controller.abort(job.signal.reason || new Error('cancelled'));
  job.signal.addEventListener('abort', onAbort, { once: true });
  let timedOut = false;
  const timer =
    config.g4f.timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort(new Error('g4f request timed out'));
        }, config.g4f.timeoutMs)
      : null;
  timer?.unref?.();

  let assistant = '';
  let reasoningChars = 0;
  let response = null;
  let usedModel = primaryModel;
  let lastError = null;

  try {
    const retries = Math.max(0, config.g4f.retries || 0);
    const retryDelay = Math.max(0, config.g4f.retryDelayMs || 0);

    outer: for (const candidate of models) {
      for (let attempt = 0; attempt <= retries; attempt += 1) {
        if (job.cancelRequested) throw new Error('cancelled');
        logger.debug(
          `g4f ${job.id}: POST ${config.g4f.baseUrl}/chat/completions model=${candidate} attempt=${attempt + 1}`,
        );
        try {
          response = await fetch(`${config.g4f.baseUrl}/chat/completions`, {
            method: 'POST',
            headers: buildHeaders(config),
            body: JSON.stringify({ ...body, model: candidate }),
            signal: controller.signal,
          });
        } catch (err) {
          if (job.cancelRequested || controller.signal.aborted) throw err;
          lastError = err;
          if (attempt < retries) {
            await delay(retryDelay * (attempt + 1), controller.signal);
            continue;
          }
          break;
        }

        if (response.ok) {
          usedModel = candidate;
          break outer;
        }

        const detail = await readErrorBody(response);
        const hint =
          response.status === 401 || response.status === 403
            ? '\nSet WS_BRIDGE_G4F_API_KEY or add auth headers with WS_BRIDGE_G4F_HEADERS.'
            : '';
        lastError = new Error(
          `g4f HTTP ${response.status} ${response.statusText}${detail ? `: ${detail}` : ''}${hint}`,
        );

        if (response.status === 401 || response.status === 403) throw lastError;

        if ((response.status === 429 || response.status >= 500) && attempt < retries) {
          const waitMs = retryAfterMs(response) ?? retryDelay * (attempt + 1);
          logger.warn(`g4f ${response.status} from ${candidate}; retrying in ${waitMs}ms`);
          await delay(waitMs, controller.signal);
          continue;
        }

        if (
          response.status === 400 &&
          /model.*not allowed|no route|model unavailable|not support/i.test(detail) &&
          attempt < retries
        ) {
          await delay(retryDelay, controller.signal);
          continue;
        }

        break;
      }
    }

    if (!response || !response.ok) {
      const tried = models.join(', ');
      const message = lastError ? lastError.message : 'g4f request failed';
      throw new Error(
        `${message}\nmodels tried: ${tried}. Use /model <name> or set WS_BRIDGE_G4F_FALLBACK_MODELS.`,
      );
    }

    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('text/event-stream')) {
      if (!response.body) throw new Error('g4f returned an empty stream');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const parser = createSseParser({
        onData(payload) {
          const { text, reasoning } = extractContent(payload);
          if (reasoning) reasoningChars += reasoning.length;
          if (text) {
            assistant += text;
            job.append(text);
          }
          const usage = payload.usage;
          if (usage) job.setMeta({ usage });
        },
      });

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        parser.push(decoder.decode(value, { stream: true }));
      }
      parser.push(decoder.decode());
      parser.end();
    } else {
      const payload = await response.json();
      const { text, reasoning } = extractContent(payload);
      reasoningChars += reasoning.length;
      if (!text) throw new Error('g4f returned no text');
      assistant += text;
      job.append(text);
      if (payload.usage) job.setMeta({ usage: payload.usage });
    }
  } catch (err) {
    if (job.cancelRequested) throw err;
    if (timedOut) throw new Error(`g4f request timed out after ${Math.round(config.g4f.timeoutMs / 1000)}s`);
    if (err.name === 'AbortError') throw new Error('g4f request aborted');
    throw err;
  } finally {
    if (timer) clearTimeout(timer);
    job.signal.removeEventListener('abort', onAbort);
  }

  if (!assistant.trim()) {
    throw new Error('g4f returned an empty response');
  }

  const maxHistory = Math.max(0, config.g4f.history);
  if (maxHistory > 0) {
    chat.history = [
      ...history,
      { role: 'user', content: prompt },
      { role: 'assistant', content: assistant },
    ].slice(-maxHistory);
  } else {
    chat.history = [];
  }
  chat.updatedAt = Date.now();
  state.scheduleSave();

  job.setMeta({ model: usedModel, reasoningChars, sessionId: null });
}

module.exports = {
  createSseParser,
  extractContent,
  runG4f,
};
