'use strict';

/**
 * Configuration loader for ws-bridge.
 *
 * Everything is environment driven. A .env file next to package.json and/or
 * in the current working directory is loaded first; real environment
 * variables always win. No external dotenv package is required.
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { splitArgs } = require('./args');

const ROOT_DIR = path.resolve(__dirname, '..');

function parseEnvFile(content) {
  const out = {};
  for (const rawLine of String(content).split(/\r?\n/)) {
    let line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('export ')) line = line.slice(7).trim();
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue;
    let value = line.slice(eq + 1).trim();
    if (value.startsWith('"') && value.endsWith('"') && value.length >= 2) {
      value = value
        .slice(1, -1)
        .replace(/\\n/g, '\n')
        .replace(/\\r/g, '\r')
        .replace(/\\t/g, '\t')
        .replace(/\\"/g, '"')
        .replace(/\\\\/g, '\\');
    } else if (value.startsWith("'") && value.endsWith("'") && value.length >= 2) {
      value = value.slice(1, -1);
    } else {
      const comment = value.search(/\s+#/);
      if (comment >= 0) value = value.slice(0, comment).trim();
    }
    out[key] = value;
  }
  return out;
}

function readEnvFiles(files) {
  const seen = new Set();
  const out = {};
  for (const file of files) {
    if (!file) continue;
    const resolved = path.resolve(file);
    if (seen.has(resolved)) continue;
    seen.add(resolved);
    try {
      Object.assign(out, parseEnvFile(fs.readFileSync(resolved, 'utf8')));
    } catch (err) {
      if (err && err.code !== 'ENOENT') {
        // A broken .env should be visible, but should not stop --check.
        process.stderr.write(`ws-bridge: cannot read ${resolved}: ${err.message}\n`);
      }
    }
  }
  return out;
}

function normalizeJid(value) {
  if (value === undefined || value === null) return '';
  const raw = String(value).trim();
  if (!raw) return '';
  if (raw === 'self' || raw === 'me' || raw === '@me') return 'self';
  if (raw.includes('@')) return raw.toLowerCase();
  const digits = raw.replace(/[^\d]/g, '');
  return digits ? `${digits}@c.us` : raw;
}

function list(value) {
  if (value === undefined || value === null) return [];
  return String(value)
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
}

function get(env, key, fallback) {
  const names = Array.isArray(key) ? key : [key];
  for (const name of names) {
    if (env[name] !== undefined && env[name] !== '') return env[name];
  }
  return fallback;
}

function getString(env, key, fallback) {
  const value = get(env, key, fallback);
  return value === undefined || value === null ? '' : String(value);
}

function getInt(env, key, fallback, { min = Number.MIN_SAFE_INTEGER, max = Number.MAX_SAFE_INTEGER } = {}) {
  const raw = get(env, key, undefined);
  if (raw === undefined || raw === '') return fallback;
  const value = Number.parseInt(String(raw), 10);
  if (!Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function getBool(env, key, fallback) {
  const raw = get(env, key, undefined);
  if (raw === undefined || raw === '') return fallback;
  return !/^(0|false|no|off|disabled)$/i.test(String(raw).trim());
}

function getJsonArray(env, key, fallback) {
  const raw = get(env, key, undefined);
  if (raw === undefined || raw === '') return fallback;
  try {
    const parsed = JSON.parse(String(raw));
    if (Array.isArray(parsed)) return parsed.map(String);
  } catch {
    // Fall through to shell-like splitting so "a b --c" also works.
  }
  return splitArgs(String(raw));
}

function getJsonObject(env, key, fallback) {
  const raw = get(env, key, undefined);
  if (raw === undefined || raw === '') return fallback;
  try {
    const parsed = JSON.parse(String(raw));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const out = {};
      for (const [name, value] of Object.entries(parsed)) out[name] = String(value);
      return out;
    }
  } catch {
    // Ignore malformed header JSON; --check reports it below.
  }
  return fallback;
}

function boolish(value) {
  return !/^(0|false|no|off|disabled)$/i.test(String(value).trim());
}

function loadConfig(options = {}) {
  const cwd = options.cwd || process.cwd();
  const realEnv = options.env || process.env;
  const files = [
    path.join(ROOT_DIR, '.env'),
    path.join(cwd, '.env'),
    realEnv.WS_BRIDGE_ENV_FILE,
  ];
  const env = { ...readEnvFiles(files), ...realEnv };

  const dataDir = path.resolve(cwd, getString(env, 'WS_BRIDGE_DATA_DIR', path.join(ROOT_DIR, 'data')));
  const defaultCwd = path.resolve(cwd, getString(env, 'WS_BRIDGE_CWD', cwd));

  const allowedCwds = list(getString(env, 'WS_BRIDGE_ALLOWED_CWDS', ''))
    .map((item) => path.resolve(cwd, item.replace(/^~(?=$|\/)/, os.homedir())))
    .filter(Boolean);

  const configuredArgs = getString(env, 'WS_BRIDGE_WHATSAPP_ARGS', '');
  const puppeteerArgs = getJsonArray(env, 'WS_BRIDGE_PUPPETEER_ARGS', [
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--disable-dev-shm-usage',
    '--disable-gpu',
  ]);

  const config = {
    rootDir: ROOT_DIR,
    cwd,
    dataDir,
    stateFile: path.resolve(dataDir, getString(env, 'WS_BRIDGE_STATE_FILE', 'state.json')),

    // Incoming batch window. The bridge waits for quietMs after the last
    // message, but never longer than batchMaxMs after the first one.
    debounceMs: getInt(env, 'WS_BRIDGE_DEBOUNCE_MS', 4000, { min: 100, max: 300_000 }),
    batchMaxMs: getInt(env, 'WS_BRIDGE_BATCH_MAX_MS', 30_000, { min: 500, max: 900_000 }),
    batchMaxMessages: getInt(env, 'WS_BRIDGE_BATCH_MAX_MESSAGES', 20, { min: 1, max: 200 }),
    defaultEngine: getString(env, 'WS_BRIDGE_DEFAULT_ENGINE', 'g4f').toLowerCase(),

    controlChats: list(getString(env, 'WS_BRIDGE_CONTROL_CHATS', 'self')).map(normalizeJid),
    replyChat: normalizeJid(getString(env, 'WS_BRIDGE_REPLY_CHAT', '')),
    allowedUsers: list(getString(env, 'WS_BRIDGE_ALLOWED_USERS', '')).map(normalizeJid),
    allowGroups: getBool(env, 'WS_BRIDGE_ALLOW_GROUPS', false),
    remoteAgents: getBool(env, 'WS_BRIDGE_REMOTE_AGENTS', false),
    ignoreOlderThanMs: getInt(env, 'WS_BRIDGE_IGNORE_OLDER_THAN_S', 0, { min: 0 }) * 1000,
    ignorePrefixes: (() => {
      const raw = getString(env, 'WS_BRIDGE_IGNORE_PREFIXES', '-');
      if (/^(none|off|false)$/i.test(raw.trim())) return [];
      return list(raw);
    })(),

    maxChars: getInt(env, 'WS_BRIDGE_MAX_CHARS', 3500, { min: 200, max: 60_000 }),
    sendDelayMs: getInt(env, 'WS_BRIDGE_SEND_DELAY_MS', 350, { min: 0, max: 10_000 }),
    sendTimeoutMs: getInt(env, 'WS_BRIDGE_SEND_TIMEOUT_MS', 30_000, { min: 1000, max: 300_000 }),
    streamFlushMs: getInt(env, 'WS_BRIDGE_STREAM_FLUSH_MS', 4000, { min: 250, max: 120_000 }),
    streamChunkChars: getInt(env, 'WS_BRIDGE_STREAM_CHUNK_CHARS', 1800, { min: 100, max: 60_000 }),
    streamMode: getString(env, 'WS_BRIDGE_STREAM_MODE', 'append').toLowerCase(),
    showTools: getBool(env, 'WS_BRIDGE_SHOW_TOOLS', true),
    showStderr: getBool(env, 'WS_BRIDGE_SHOW_STDERR', false),
    markdown: getBool(env, 'WS_BRIDGE_FORMAT_MARKDOWN', true),
    startNotices: getBool(env, 'WS_BRIDGE_START_NOTICES', true),

    maxJobs: getInt(env, 'WS_BRIDGE_MAX_JOBS', 3, { min: 1, max: 32 }),
    maxJobsPerChat: getInt(env, 'WS_BRIDGE_MAX_JOBS_PER_CHAT', 1, { min: 1, max: 32 }),
    maxOutputChars: getInt(env, 'WS_BRIDGE_MAX_OUTPUT_CHARS', 500_000, { min: 10_000 }),

    processTimeoutMs: getInt(env, 'WS_BRIDGE_PROCESS_TIMEOUT_MS', 30 * 60_000, { min: 0 }),
    killGraceMs: getInt(env, 'WS_BRIDGE_KILL_GRACE_MS', 4000, { min: 100, max: 60_000 }),

    cwdDefault: defaultCwd,
    allowedCwds: allowedCwds.length
      ? allowedCwds
      : [...new Set([os.homedir(), cwd, ROOT_DIR, defaultCwd].map((item) => path.resolve(item)))],

    g4f: {
      baseUrl: getString(env, ['WS_BRIDGE_G4F_BASE_URL', 'G4F_API_BASE'], 'https://g4f.space/v1').replace(/\/+$/, ''),
      apiKey: getString(env, ['WS_BRIDGE_G4F_API_KEY', 'G4F_API_KEY'], ''),
      model: getString(env, ['WS_BRIDGE_G4F_MODEL', 'G4F_MODEL'], 'auto'),
      fallbackModels: list(getString(env, 'WS_BRIDGE_G4F_FALLBACK_MODELS', 'openrouter/free')),
      retries: getInt(env, 'WS_BRIDGE_G4F_RETRIES', 2, { min: 0, max: 5 }),
      retryDelayMs: getInt(env, 'WS_BRIDGE_G4F_RETRY_DELAY_MS', 1500, { min: 0, max: 30_000 }),
      systemPrompt: getString(
        env,
        ['WS_BRIDGE_G4F_SYSTEM_PROMPT', 'G4F_SYSTEM_PROMPT'],
        'You are a helpful assistant replying through WhatsApp. Keep answers concise. Use short paragraphs and plain text; code blocks are welcome.',
      ),
      history: getInt(env, 'WS_BRIDGE_G4F_HISTORY', 16, { min: 0, max: 100 }),
      timeoutMs: getInt(env, 'WS_BRIDGE_G4F_TIMEOUT_MS', 180_000, { min: 1000 }),
      maxTokens: getInt(env, 'WS_BRIDGE_G4F_MAX_TOKENS', 0, { min: 0 }),
      temperature: Number.parseFloat(getString(env, 'WS_BRIDGE_G4F_TEMPERATURE', '')),
      stream: getBool(env, 'WS_BRIDGE_G4F_STREAM', true),
      headers: getJsonObject(env, 'WS_BRIDGE_G4F_HEADERS', {}),
    },

    opencode: {
      bin: getString(env, 'WS_BRIDGE_OPENCODE_BIN', 'opencode'),
      model: getString(env, 'WS_BRIDGE_OPENCODE_MODEL', ''),
      agent: getString(env, 'WS_BRIDGE_OPENCODE_AGENT', ''),
      args: getJsonArray(env, 'WS_BRIDGE_OPENCODE_ARGS', []),
      timeoutMs: getInt(env, 'WS_BRIDGE_OPENCODE_TIMEOUT_MS', 30 * 60_000, { min: 0 }),
    },

    pi: {
      bin: getString(env, 'WS_BRIDGE_PI_BIN', 'pi'),
      model: getString(env, 'WS_BRIDGE_PI_MODEL', ''),
      provider: getString(env, 'WS_BRIDGE_PI_PROVIDER', ''),
      thinking: getString(env, 'WS_BRIDGE_PI_THINKING', ''),
      args: getJsonArray(env, 'WS_BRIDGE_PI_ARGS', []),
      timeoutMs: getInt(env, 'WS_BRIDGE_PI_TIMEOUT_MS', 30 * 60_000, { min: 0 }),
    },

    g4fGo: {
      bin: getString(env, 'WS_BRIDGE_G4F_GO_BIN', 'g4f-go'),
      timeoutMs: getInt(env, 'WS_BRIDGE_G4F_GO_TIMEOUT_MS', 0, { min: 0 }),
    },

    shell: {
      enabled: getBool(env, 'WS_BRIDGE_SHELL', true),
      bin: getString(
        env,
        'WS_BRIDGE_SHELL_BIN',
        process.platform === 'win32' ? process.env.ComSpec || 'cmd.exe' : '/bin/sh',
      ),
      timeoutMs: getInt(env, 'WS_BRIDGE_SHELL_TIMEOUT_MS', 5 * 60_000, { min: 0 }),
    },

    images: {
      provider: getString(env, 'WS_BRIDGE_IMAGE_PROVIDER', 'pollinations').toLowerCase(),
      baseUrl: getString(env, 'WS_BRIDGE_IMAGE_BASE_URL', 'https://g4f.space/v1').replace(/\/+$/, ''),
      apiKey: getString(
        env,
        'WS_BRIDGE_IMAGE_API_KEY',
        getString(env, ['WS_BRIDGE_G4F_API_KEY', 'G4F_API_KEY'], ''),
      ),
      pollinationsKey: getString(env, 'WS_BRIDGE_POLLINATIONS_API_KEY', ''),
      model: getString(env, 'WS_BRIDGE_IMAGE_MODEL', 'flux'),
      size: getString(env, 'WS_BRIDGE_IMAGE_SIZE', '1024x1024'),
      count: getInt(env, 'WS_BRIDGE_IMAGE_COUNT', 1, { min: 1, max: 4 }),
      maxCount: 4,
      timeoutMs: getInt(env, 'WS_BRIDGE_IMAGE_TIMEOUT_MS', 180_000, { min: 1000 }),
      fallback: getBool(env, 'WS_BRIDGE_IMAGE_FALLBACK', true),
      fallbackBaseUrl: getString(
        env,
        'WS_BRIDGE_IMAGE_FALLBACK_URL',
        'https://image.pollinations.ai/prompt',
      ).replace(/\/+$/, ''),
      rateLimitWaitMs: getInt(env, 'WS_BRIDGE_IMAGE_RATE_LIMIT_WAIT_MS', 45_000, { min: 1000, max: 120_000 }),
      rateLimitRetries: getInt(env, 'WS_BRIDGE_IMAGE_RATE_LIMIT_RETRIES', 1, { min: 0, max: 3 }),
      headers: getJsonObject(env, 'WS_BRIDGE_IMAGE_HEADERS', {}),
    },

    youtube: {
      enabled: getBool(env, 'WS_BRIDGE_YOUTUBE', true),
      bin: getString(env, 'WS_BRIDGE_YTDLP_BIN', 'yt-dlp'),
      autoInstall: getBool(env, 'WS_BRIDGE_YTDLP_AUTO_INSTALL', true),
      binDir: path.join(dataDir, 'bin'),
      ffmpeg: getString(env, 'WS_BRIDGE_FFMPEG_BIN', 'ffmpeg'),
      timeoutMs: getInt(env, 'WS_BRIDGE_YTDLP_TIMEOUT_MS', 10 * 60_000, { min: 0 }),
      searchResults: getInt(env, 'WS_BRIDGE_YT_SEARCH_RESULTS', 5, { min: 1, max: 20 }),
      maxDurationSec: getInt(env, 'WS_BRIDGE_YT_MAX_DURATION', 1800, { min: 0 }),
      audioQuality: getString(env, 'WS_BRIDGE_YT_AUDIO_QUALITY', '5'),
      maxFileMb: getInt(env, 'WS_BRIDGE_YT_MAX_FILE_MB', 50, { min: 1, max: 2000 }),
      cookies: getString(env, 'WS_BRIDGE_YTDLP_COOKIES', ''),
    },

    play: {
      timeoutMs: getInt(env, 'WS_BRIDGE_PLAY_TIMEOUT_MS', 10 * 60_000, { min: 0 }),
      maxDurationSec: getInt(env, 'WS_BRIDGE_PLAY_MAX_DURATION', 600, { min: 0 }),
      maxFileMb: getInt(env, 'WS_BRIDGE_PLAY_MAX_FILE_MB', 60, { min: 1, max: 2000 }),
      height: getInt(env, 'WS_BRIDGE_PLAY_HEIGHT', 720, { min: 144, max: 2160 }),
      asDocument: getBool(env, 'WS_BRIDGE_PLAY_AS_DOCUMENT', false),
      defaultAudio: getBool(env, 'WS_BRIDGE_PLAY_AUDIO', false),
    },

    stt: {
      enabled: getBool(env, 'WS_BRIDGE_STT', true),
      model: getString(env, 'WS_BRIDGE_STT_MODEL', 'onnx-community/whisper-tiny'),
      dtype: getString(env, 'WS_BRIDGE_STT_DTYPE', 'q8'),
      language: getString(env, 'WS_BRIDGE_STT_LANGUAGE', 'de'),
      cacheDir: path.resolve(dataDir, getString(env, 'WS_BRIDGE_STT_CACHE_DIR', 'models/stt')),
      ffmpeg: getString(env, 'WS_BRIDGE_STT_FFMPEG', getString(env, 'WS_BRIDGE_FFMPEG_BIN', 'ffmpeg')),
      maxSeconds: getInt(env, 'WS_BRIDGE_STT_MAX_SECONDS', 300, { min: 5, max: 3600 }),
      maxFileMb: getInt(env, 'WS_BRIDGE_STT_MAX_FILE_MB', 30, { min: 1, max: 500 }),
      downloadTimeoutMs: getInt(env, 'WS_BRIDGE_STT_DOWNLOAD_TIMEOUT_MS', 60_000, { min: 1000 }),
      timeoutMs: getInt(env, 'WS_BRIDGE_STT_TIMEOUT_MS', 600_000, { min: 10_000 }),
      notify: getBool(env, 'WS_BRIDGE_STT_NOTIFY', true),
      outgoing: getBool(env, 'WS_BRIDGE_STT_OUTGOING', true),
    },

    open: {
      enabled: getBool(env, 'WS_BRIDGE_OPEN_URL', true),
      bin: getString(env, 'WS_BRIDGE_OPEN_BIN', ''),
    },

    whatsapp: {
      authClientId: getString(env, 'WS_BRIDGE_AUTH_CLIENT_ID', 'ws-bridge'),
      headless: getBool(env, 'WS_BRIDGE_WHATSAPP_HEADLESS', true),
      authTimeoutMs: getInt(env, 'WS_BRIDGE_AUTH_TIMEOUT_MS', 120_000, { min: 5000 }),
      readyTimeoutMs: getInt(env, 'WS_BRIDGE_READY_TIMEOUT_MS', 120_000, { min: 0 }),
      exitOnReadyTimeout: getBool(env, 'WS_BRIDGE_EXIT_ON_READY_TIMEOUT', false),
      chromePath: getString(env, ['WS_BRIDGE_CHROME_PATH', 'PUPPETEER_EXECUTABLE_PATH'], ''),
      browser: getString(env, 'WS_BRIDGE_BROWSER', 'chrome').toLowerCase(),
      browserURL: getString(env, 'WS_BRIDGE_BROWSER_URL', 'http://127.0.0.1:9222'),
      browserFallback: getBool(env, 'WS_BRIDGE_BROWSER_FALLBACK', true),
      puppeteerArgs,
      webVersion: getString(env, 'WS_BRIDGE_WEB_VERSION', ''),
      webVersionCacheUrl: getString(env, 'WS_BRIDGE_WEB_VERSION_CACHE_URL', ''),
      extraArgs: configuredArgs ? splitArgs(configuredArgs) : [],
    },

    qrTerminal: getBool(env, 'WS_BRIDGE_QR_TERMINAL', true),
    onlineNotice: getBool(env, 'WS_BRIDGE_ONLINE_NOTICE', true),
    traceMessages: getBool(env, 'WS_BRIDGE_TRACE_MESSAGES', true),
    heartbeatMs: getInt(env, 'WS_BRIDGE_HEARTBEAT_MS', 0, { min: 0, max: 3_600_000 }),
    pollMs: getInt(env, 'WS_BRIDGE_POLL_MS', 5000, { min: 0, max: 3_600_000 }),
    pollLimit: getInt(env, 'WS_BRIDGE_POLL_LIMIT', 20, { min: 1, max: 100 }),
    logLevel: getString(env, 'WS_BRIDGE_LOG_LEVEL', 'info').toLowerCase(),
    debugMessages: getBool(env, 'WS_BRIDGE_DEBUG_MESSAGES', false),
    exitOnDisconnect: getBool(env, 'WS_BRIDGE_EXIT_ON_DISCONNECT', true),
    health: {
      port: getInt(env, 'WS_BRIDGE_HEALTH_PORT', 0, { min: 0, max: 65535 }),
      host: getString(env, 'WS_BRIDGE_HEALTH_HOST', '127.0.0.1'),
    },
  };

  if (config.batchMaxMs < config.debounceMs) config.batchMaxMs = config.debounceMs;
  if (config.streamMode !== 'append' && config.streamMode !== 'final') config.streamMode = 'append';
  if (!['pollinations', 'api', 'auto'].includes(config.images.provider)) config.images.provider = 'pollinations';
  if (Number.isNaN(config.g4f.temperature)) delete config.g4f.temperature;

  return config;
}

function assertConfig(config) {
  const errors = [];
  const warnings = [];
  try {
    const url = new URL(config.g4f.baseUrl);
    if (!/^https?:$/.test(url.protocol)) errors.push('WS_BRIDGE_G4F_BASE_URL must be http(s)');
  } catch {
    errors.push(`WS_BRIDGE_G4F_BASE_URL is not a valid URL: ${config.g4f.baseUrl}`);
  }
  try {
    const url = new URL(config.images.baseUrl);
    if (!/^https?:$/.test(url.protocol)) errors.push('WS_BRIDGE_IMAGE_BASE_URL must be http(s)');
  } catch {
    errors.push(`WS_BRIDGE_IMAGE_BASE_URL is not a valid URL: ${config.images.baseUrl}`);
  }
  if (!config.controlChats.length) errors.push('WS_BRIDGE_CONTROL_CHATS resolved to an empty list');
  if (!config.allowedCwds.length) warnings.push('WS_BRIDGE_ALLOWED_CWDS is empty; /cd will reject every directory');
  if (config.remoteAgents && !config.allowedUsers.length) {
    warnings.push('WS_BRIDGE_REMOTE_AGENTS=true but WS_BRIDGE_ALLOWED_USERS is empty; remote agents stay disabled');
  }
  if (config.streamChunkChars > config.maxChars) {
    warnings.push('WS_BRIDGE_STREAM_CHUNK_CHARS is larger than WS_BRIDGE_MAX_CHARS; chunks will be split');
  }
  return { errors, warnings };
}

function describeConfig(config) {
  const redact = (value) => (value ? '***' : '');
  return {
    node: process.version,
    platform: `${process.platform}/${process.arch}`,
    dataDir: config.dataDir,
    stateFile: config.stateFile,
    controlChats: config.controlChats,
    replyChat: config.replyChat || '(same as control chat)',
    allowedUsers: config.allowedUsers,
    defaultEngine: config.defaultEngine,
    debounceMs: config.debounceMs,
    batchMaxMs: config.batchMaxMs,
    ignorePrefixes: config.ignorePrefixes,
    traceMessages: config.traceMessages,
    pollMs: config.pollMs,
    heartbeatMs: config.heartbeatMs,
    stream: `${config.streamMode}, flush ${config.streamFlushMs}ms, chunk ${config.streamChunkChars}`,
    maxJobs: `${config.maxJobs} total / ${config.maxJobsPerChat} per chat`,
    cwd: config.cwdDefault,
    allowedCwds: config.allowedCwds,
    g4f: {
      baseUrl: config.g4f.baseUrl,
      model: config.g4f.model,
      fallbackModels: config.g4f.fallbackModels,
      retries: config.g4f.retries,
      apiKey: redact(config.g4f.apiKey),
      history: config.g4f.history,
    },
    opencode: { bin: config.opencode.bin, model: config.opencode.model || '(default)' },
    pi: { bin: config.pi.bin, model: config.pi.model || '(default)' },
    g4fGo: { bin: config.g4fGo.bin },
    shell: {
      enabled: config.shell.enabled,
      bin: config.shell.bin,
      timeoutMs: config.shell.timeoutMs || 'none',
    },
    images: {
      provider: config.images.provider,
      baseUrl: config.images.baseUrl,
      model: config.images.model,
      size: config.images.size,
      apiKey: redact(config.images.apiKey),
      pollinationsKey: redact(config.images.pollinationsKey),
    },
    youtube: {
      enabled: config.youtube.enabled,
      bin: config.youtube.bin,
      autoInstall: config.youtube.autoInstall,
      ffmpeg: config.youtube.ffmpeg,
      maxDurationSec: config.youtube.maxDurationSec,
      maxFileMb: config.youtube.maxFileMb,
    },
    play: {
      maxDurationSec: config.play.maxDurationSec,
      maxFileMb: config.play.maxFileMb,
      height: config.play.height,
      asDocument: config.play.asDocument,
    },
    stt: {
      enabled: config.stt.enabled,
      model: config.stt.model,
      dtype: config.stt.dtype,
      language: config.stt.language || '(model default)',
      outgoing: config.stt.outgoing,
      cacheDir: config.stt.cacheDir,
      maxSeconds: config.stt.maxSeconds,
    },
    open: { enabled: config.open.enabled, bin: config.open.bin || '(auto)' },
    whatsapp: {
      browser: config.whatsapp.browser,
      browserURL: config.whatsapp.browserURL,
      browserFallback: config.whatsapp.browserFallback,
      authClientId: config.whatsapp.authClientId,
      chromePath: config.whatsapp.chromePath || '(puppeteer default)',
      headless: config.whatsapp.headless,
      authTimeoutMs: config.whatsapp.authTimeoutMs,
      readyTimeoutMs: config.whatsapp.readyTimeoutMs,
      exitOnReadyTimeout: config.whatsapp.exitOnReadyTimeout,
    },
    health: config.health.port ? `${config.health.host}:${config.health.port}` : 'disabled',
  };
}

module.exports = {
  ROOT_DIR,
  assertConfig,
  describeConfig,
  loadConfig,
  normalizeJid,
  parseEnvFile,
  boolish,
};
