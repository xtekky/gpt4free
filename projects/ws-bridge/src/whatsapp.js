'use strict';

const fs = require('node:fs');
const { spawn } = require('node:child_process');
const { EventEmitter } = require('node:events');
const { Client, LocalAuth, MessageMedia } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');
const { chunkText, formatBytes, stripAnsi, toWhatsAppMarkdown } = require('./format');
const { isAudioFile, transcribeBuffer } = require('./stt');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function withTimeout(promise, ms, message) {
  let timer = null;
  const timeout = new Promise((resolve, reject) => {
    timer = setTimeout(() => reject(new Error(message)), ms);
    timer.unref?.();
  });
  return Promise.race([promise, timeout]).finally(() => {
    if (timer) clearTimeout(timer);
  });
}

function extractOwnJid(info) {
  if (!info) return '';
  const wid = info.wid || info.me || info;
  if (!wid) return '';
  if (typeof wid === 'string') return wid;
  if (wid._serialized) return wid._serialized;
  if (wid.user) return `${wid.user}@${wid.server || 'c.us'}`;
  return '';
}

class WhatsAppBridge extends EventEmitter {
  constructor({ config, logger, outbox, transcribe }) {
    super();
    this.config = config;
    this.logger = logger;
    this.outbox = outbox;
    this.transcribe = transcribe || transcribeBuffer;
    this.client = null;
    this.ownJid = '';
    this.readyAt = 0;
    this.shuttingDown = false;
    this._sendQueues = new Map();
    this._chats = new Map();
    this._seen = new Map();
    this._messagesSeen = 0;
    this._lastMessageAt = 0;
    this._readyTimer = null;
    this._lastState = '';
    this.loadingPercent = null;
    this.authenticatedAt = 0;
    this._lightpandaProcess = null;
    this._injectionPromise = null;
  }

  get isReady() {
    return !!this.readyAt;
  }

  _lightpandaPort() {
    try {
      return new URL(this.config.whatsapp.browserURL).port || '9222';
    } catch {
      return '9222';
    }
  }

  async _ensureLightpanda() {
    const endpoint = this.config.whatsapp.browserURL.replace(/\/+$/, '');
    const versionUrl = `${endpoint}/json/version`;
    try {
      const res = await fetch(versionUrl, { signal: AbortSignal.timeout(2000) });
      if (res.ok) return;
    } catch {
      // Try to auto-start local Lightpanda for compatibility.
    }

    if (!this._isLocalEndpoint(endpoint)) {
      throw new Error(
        `Lightpanda CDP is not reachable at ${versionUrl}. ` +
          `Start a CDP server there, or set WS_BRIDGE_BROWSER=chrome.`,
      );
    }

    await this._startLightpanda();
    await this._waitForCdp(versionUrl, 15_000);
  }

  _isLocalEndpoint(endpoint) {
    try {
      const url = new URL(endpoint);
      return ['127.0.0.1', 'localhost', '::1'].includes(url.hostname);
    } catch {
      return false;
    }
  }

  async _waitForCdp(versionUrl, timeoutMs) {
    const deadline = Date.now() + timeoutMs;
    let lastErr = null;
    while (Date.now() < deadline) {
      try {
        const res = await fetch(versionUrl, { signal: AbortSignal.timeout(1500) });
        if (res.ok) return;
        lastErr = new Error(`HTTP ${res.status}`);
      } catch (err) {
        lastErr = err;
      }
      await sleep(250);
    }
    throw new Error(
      `Lightpanda CDP did not become ready at ${versionUrl}: ${lastErr?.message || 'timeout'}. ` +
        `Check that g4f-go/lightpanda is installed, or set WS_BRIDGE_BROWSER=chrome.`,
    );
  }

  async _startLightpanda() {
    if (this._lightpandaProcess) return;
    const port = this._lightpandaPort();
    const args = ['browser', 'serve', '--host', '127.0.0.1', '--port', String(port)];
    this.logger.info(`starting Lightpanda CDP: g4f-go ${args.join(' ')}`);
    const child = spawn('g4f-go', args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
    });
    this._lightpandaProcess = child;
    child.stdout?.on('data', (chunk) => {
      for (const line of String(chunk).split(/\r?\n/).filter(Boolean)) {
        this.logger.debug(`[lightpanda] ${line}`);
      }
    });
    child.stderr?.on('data', (chunk) => {
      for (const line of String(chunk).split(/\r?\n/).filter(Boolean)) {
        this.logger.debug(`[lightpanda] ${line}`);
      }
    });
    child.once('exit', (code, signal) => {
      if (this._lightpandaProcess === child) this._lightpandaProcess = null;
      if (!this.shuttingDown) {
        this.logger.warn(`Lightpanda exited code=${code ?? '?'} signal=${signal ?? '?'}`);
      }
    });
    child.once('error', (err) => {
      if (this._lightpandaProcess === child) this._lightpandaProcess = null;
      this.logger.warn(`failed to start Lightpanda: ${err.message}`);
    });
  }

  async start() {
    let browser = this.config.whatsapp.browser || 'chrome';
    if (!['chrome', 'lightpanda'].includes(browser)) {
      throw new Error(
        `WS_BRIDGE_BROWSER=${browser} is not supported: Ladybird port 6000 speaks Firefox DevTools, not Puppeteer's CDP. Use chrome or try lightpanda.`,
      );
    }
    if (browser === 'lightpanda') {
      const endpoint = this.config.whatsapp.browserURL;
      if (!/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?\/?$/.test(endpoint)) {
        throw new Error('WS_BRIDGE_BROWSER_URL must be a local Lightpanda HTTP CDP endpoint (e.g. http://127.0.0.1:9222)');
      }
      this.logger.warn('Lightpanda CDP is experimental with whatsapp-web.js; use WS_BRIDGE_BROWSER=chrome for maximum compatibility.');
      try {
        await this._ensureLightpanda();
      } catch (err) {
        if (!this.config.whatsapp.browserFallback) throw err;
        this.logger.warn(`${err.message} Falling back to Chrome.`);
        browser = 'chrome';
      }
    }

    let browserPath = this.config.whatsapp.chromePath;
    if (!browserPath && browser === 'chrome') {
      try {
        browserPath = require('puppeteer').executablePath();
      } catch {
        browserPath = '';
      }
    }
    if (browser === 'lightpanda') {
      this.logger.info(`browser: lightpanda ${this.config.whatsapp.browserURL}`);
    } else if (browserPath) {
      this.logger.info(`browser: chrome ${browserPath}`);
      if (this.config.whatsapp.chromePath) {
        this.logger.warn(
          'using a system browser via WS_BRIDGE_CHROME_PATH; if "authenticated" hangs, ' +
            'remove that setting so Puppeteer can use its bundled Chrome',
        );
      }
    } else {
      this.logger.warn('browser path unknown; puppeteer will choose its default');
    }

    const puppeteer = {
      headless: this.config.whatsapp.headless,
      args: [...this.config.whatsapp.puppeteerArgs, ...this.config.whatsapp.extraArgs],
    };
    if (browser === 'lightpanda') {
      puppeteer.browserURL = this.config.whatsapp.browserURL;
    } else if (this.config.whatsapp.chromePath) {
      puppeteer.executablePath = this.config.whatsapp.chromePath;
    }

    const options = {
      authStrategy: new LocalAuth({
        clientId: this.config.whatsapp.authClientId,
        dataPath: this.config.dataDir,
      }),
      puppeteer,
      authTimeoutMs: this.config.whatsapp.authTimeoutMs,
    };
    if (this.config.whatsapp.webVersion) {
      options.webVersion = this.config.whatsapp.webVersion;
    }
    if (this.config.whatsapp.webVersionCacheUrl) {
      options.webVersionCache = {
        type: 'remote',
        remotePath: this.config.whatsapp.webVersionCacheUrl,
      };
    }

    this.client = new Client(options);
    this._wire();
    this.logger.info('starting WhatsApp Web (first run prints a QR code)');
    try {
      await this.client.initialize();
    } catch (err) {
      if (browser === 'lightpanda' && /Failed to fetch browser webSocket URL|fetch failed|ECONNREFUSED|ECONNRESET/i.test(String(err.message))) {
        throw new Error(
          `Cannot connect to Lightpanda CDP at ${this.config.whatsapp.browserURL}. ` +
            `Start it with: g4f-go browser serve --port ${this._lightpandaPort()} --host 127.0.0.1, ` +
            `or set WS_BRIDGE_BROWSER=chrome. Original: ${err.message}`,
        );
      }
      throw err;
    }
  }

  _wire() {
    const client = this.client;

    client.on('qr', (qr) => {
      this.emit('qr', qr);
      if (!this.config.qrTerminal) return;
      this.logger.info('scan this QR code with WhatsApp > Linked devices');
      qrcode.generate(qr, { small: true });
    });

    client.on('loading_screen', (percent, message) => {
      const previous = this.loadingPercent;
      this.loadingPercent = percent;
      if (percent === 100 || previous === null || percent - previous >= 10) {
        this.logger.info(`WhatsApp loading ${percent}%${message ? ` ${message}` : ''}`);
      } else {
        this.logger.debug(`WhatsApp loading ${percent}% ${message || ''}`.trim());
      }
    });

    client.on('change_state', (state) => {
      if (state === this._lastState) return;
      this._lastState = state;
      this.logger.info(`WhatsApp state: ${state}`);
    });

    client.on('authenticated', () => {
      this.authenticatedAt = Date.now();
      this.logger.info('WhatsApp authenticated');
      this._logWebVersion('authenticated');
      this._startReadyWatchdog();
      this.emit('authenticated');
    });

    client.on('auth_failure', (message) => {
      this.logger.error(`WhatsApp authentication failed: ${message || 'unknown reason'}`);
      this.emit('auth_failure', message);
    });

    client.on('ready', () => {
      this.ownJid = extractOwnJid(client.info);
      this.readyAt = Date.now();
      this._clearReadyWatchdog();
      this._logWebVersion('ready');
      this.logger.info(
        `WhatsApp ready${this.ownJid ? ` as ${this.ownJid}` : ' (own JID could not be read)'}`,
      );
      this.logger.info(
        `client.info: platform=${client.info?.platform || '?'} pushname=${client.info?.pushname || '?'} ` +
          `wid=${client.info?.wid?._serialized || client.info?.wid || '?'}`,
      );
      this.emit('ready', { ownJid: this.ownJid });
    });

    client.on('disconnected', (reason) => {
      this.readyAt = 0;
      this._clearReadyWatchdog();
      this.logger.warn(`WhatsApp disconnected: ${reason || 'unknown reason'}`);
      this.emit('disconnected', reason);
    });

    client.on('message_create', (message) => {
      this._handleMessage(message, 'message_create').catch((err) => {
        this.logger.error(`cannot process WhatsApp message_create: ${err.stack || err.message}`);
      });
    });

    // Some versions emit only `message` for incoming direct messages.
    client.on('message', (message) => {
      this._handleMessage(message, 'message').catch((err) => {
        this.logger.error(`cannot process WhatsApp message: ${err.stack || err.message}`);
      });
    });

    client.on('remote_session_saved', () => {
      this.logger.debug('WhatsApp remote session saved');
    });
  }

  _logWebVersion(label) {
    if (!this.client?.getWWebVersion) return;
    Promise.resolve()
      .then(() => this.client.getWWebVersion())
      .then((version) => this.logger.info(`WhatsApp Web version (${label}): ${version}`))
      .catch((err) => this.logger.debug(`cannot read WhatsApp Web version: ${err.message}`));
  }

  _clearReadyWatchdog() {
    if (this._readyTimer) {
      clearTimeout(this._readyTimer);
      this._readyTimer = null;
    }
  }

  _startReadyWatchdog() {
    const timeoutMs = this.config.whatsapp.readyTimeoutMs;
    if (!timeoutMs || this._readyTimer) return;
    this._readyTimer = setTimeout(async () => {
      this._readyTimer = null;
      if (this.readyAt) return;
      const elapsed = Math.round((Date.now() - (this.authenticatedAt || Date.now())) / 1000);
      let state = '?';
      let url = '?';
      let version = '?';
      try {
        state = await this.client.getState();
      } catch (err) {
        state = `error: ${err.message}`;
      }
      try {
        url = await this.client.pupPage?.url();
      } catch {
        // ignore
      }
      try {
        version = await this.client.getWWebVersion();
      } catch {
        // ignore
      }
      this.logger.error(
        `WhatsApp authenticated ${elapsed}s ago but the ready event did not fire. ` +
          `state=${state} loading=${this.loadingPercent ?? '?'}% version=${version} url=${url}`,
      );
      this.logger.error(
        'This is a known whatsapp-web.js session-restore bug on newer WhatsApp Web builds. ' +
          'This project pins the upstream Socket fix (main commit 38eb45b). If it still happens: ' +
          'remove WS_BRIDGE_CHROME_PATH / PUPPETEER_EXECUTABLE_PATH so Puppeteer uses its bundled Chrome, ' +
          'or delete data/session-ws-bridge and scan the QR again.',
      );
      this.emit('ready_timeout', { elapsed, state, version, url, loading: this.loadingPercent });
    }, timeoutMs);
  }

  async _handleMessage(message, source = 'event') {
    const trace = this.config.traceMessages
      ? this.logger.info.bind(this.logger)
      : this.logger.debug.bind(this.logger);

    if (this.shuttingDown || !message) return;

    const chatId = message.id?.remote || (message.fromMe ? message.to : message.from);
    const rawId = message.id?._serialized || message.id?.id || '';
    trace(
      `[wa:${source}] id=${rawId || '?'} me=${!!message.fromMe} chat=${chatId || '?'} ` +
        `from=${message.from || '?'} to=${message.to || '?'} type=${message.type || '?'} ` +
        `body=${JSON.stringify(String(message.body || '').slice(0, 120))}`,
    );

    if (!chatId) {
      trace(`[wa:${source}] dropped: no chat id`);
      return;
    }
    if (chatId === 'status@broadcast' || message.from === 'status@broadcast') {
      trace(`[wa:${source}] dropped: status broadcast`);
      return;
    }
    if (chatId.endsWith('@broadcast')) {
      trace(`[wa:${source}] dropped: broadcast chat`);
      return;
    }

    const messageId = message.id?._serialized || message.id?.id || '';
    if (messageId) {
      const now = Date.now();
      for (const [id, expires] of this._seen) {
        if (expires <= now) this._seen.delete(id);
      }
      if (this._seen.has(messageId)) {
        trace(`[wa:${source}] dropped: duplicate id=${messageId}`);
        return;
      }
      this._seen.set(messageId, now + 30 * 60_000);
    }

    const fromMe = !!message.fromMe;
    const senderId = fromMe ? this.ownJid || message.from : message.author || message.from || '';
    const timestamp = Number(message.timestamp) || Math.floor(Date.now() / 1000);

    const event = {
      id: messageId,
      chatId,
      senderId,
      fromMe,
      from: message.from || '',
      to: message.to || '',
      body: message.body || '',
      mimetype: message._data?.mimetype || message.mimetype || '',
      timestamp,
      hasMedia: !!message.hasMedia,
      type: message.type,
      isGroup: chatId.endsWith('@g.us'),
      isNewsletter: chatId.endsWith('@newsletter'),
      raw: message,
    };

    if (this.config.debugMessages) {
      this.logger.debug(
        `message chat=${chatId} from=${senderId} me=${fromMe} type=${event.type} body=${event.body.slice(0, 80)}`,
      );
    }
    this._messagesSeen += 1;
    this._lastMessageAt = Date.now();
    event.source = source;
    trace(`[wa:${source}] emit chat=${chatId} sender=${senderId} me=${fromMe}`);
    this.emit('message', event);
  }

  stats() {
    return {
      ready: this.isReady,
      ownJid: this.ownJid || null,
      messagesSeen: this._messagesSeen,
      lastMessageAt: this._lastMessageAt || null,
      seenIds: this._seen.size,
      chats: this._chats.size,
      queuedSends: this._sendQueues.size,
    };
  }

  /**
   * Fallback for WhatsApp Web versions that do not emit message_create for
   * messages typed on the phone. Returns newly seen Message objects.
   */
  async pollChat(chatId, { limit = 20, baseline = false } = {}) {
    if (!this.client || this.shuttingDown) return [];
    const chat = await this._getChat(chatId);
    const messages = await withTimeout(
      chat.fetchMessages({ limit }),
      15_000,
      `fetchMessages timed out for ${chatId}`,
    );
    const fresh = [];
    const now = Date.now();
    for (const message of messages || []) {
      const id = message.id?._serialized || message.id?.id;
      if (id && this._seen.has(id)) continue;
      if (baseline) {
        if (id) this._seen.set(id, now + 30 * 60_000);
        continue;
      }
      fresh.push(message);
    }
    const mode = baseline ? 'baseline' : 'fresh';
    this.logger.debug(
      `[poll] ${chatId}: fetched=${messages?.length || 0} ${mode}=${baseline ? 'marked' : fresh.length}`,
    );
    if (baseline) return [];
    for (const message of fresh) {
      await this._handleMessage(message, 'poll');
    }
    return fresh;
  }

  _enqueue(chatId, task) {
    const previous = this._sendQueues.get(chatId) || Promise.resolve();
    const next = previous.then(task, task);
    this._sendQueues.set(chatId, next);
    const cleanup = () => {
      if (this._sendQueues.get(chatId) === next) this._sendQueues.delete(chatId);
    };
    next.then(cleanup, cleanup);
    return next;
  }

  /**
   * whatsapp-web.js keeps its page-side API in window.WWebJS. A WhatsApp Web
   * reload can clear that global while the Node client still reports ready;
   * every subsequent send then fails with
   * "Cannot read properties of undefined (reading 'getChat')". Wait for the
   * library to re-inject, and re-run injection ourselves if it does not.
   */
  async _ensureWWebJS(chatId) {
    if (!this.client?.pupPage || this.shuttingDown) return;
    if (this._injectionPromise) return this._injectionPromise;

    this._injectionPromise = (async () => {
      const page = this.client.pupPage;
      let injected = false;
      try {
        injected = await page.evaluate(() => typeof window.WWebJS !== 'undefined');
      } catch (err) {
        this.logger.debug(`[inject] cannot check WhatsApp Web API: ${err.message}`);
      }
      if (injected) return;

      this.logger.warn(`[inject] WhatsApp Web API missing before send to ${chatId}; waiting for re-injection`);
      try {
        await page.waitForFunction('typeof window.WWebJS !== "undefined"', { timeout: 15_000 });
        this.logger.info('[inject] WhatsApp Web API restored');
        return;
      } catch {
        // The library's navigation handler may not run, or may miss the reload.
      }

      this.logger.warn('[inject] re-running whatsapp-web.js injection');
      try {
        await this.client.inject();
        await page.waitForFunction('typeof window.WWebJS !== "undefined"', { timeout: 30_000 });
      } catch (err) {
        throw new Error(`WhatsApp Web API injection lost and could not be restored: ${err.message}`);
      }
      this.logger.info('[inject] WhatsApp Web API restored after re-inject');
    })();

    try {
      return await this._injectionPromise;
    } finally {
      this._injectionPromise = null;
    }
  }

  /**
   * Format, chunk and send text. Called from inside a chat's send queue, so
   * neither send() nor sendMedia() can deadlock by calling each other.
   */
  async _sendText(chatId, text) {
    const trace = this.config.traceMessages
      ? this.logger.info.bind(this.logger)
      : this.logger.debug.bind(this.logger);
    if (!this.client) throw new Error('WhatsApp client is not initialized');
    await this._ensureWWebJS(chatId);
    const body = this.config.markdown ? toWhatsAppMarkdown(text) : stripAnsi(text);
    const chunks = chunkText(body, this.config.maxChars);
    if (!chunks.length) return [];
    trace(`[send] -> ${chatId} chunks=${chunks.length} text=${JSON.stringify(body.slice(0, 120))}`);
    const sent = [];
    for (let i = 0; i < chunks.length; i += 1) {
      const chunk = chunks[i];
      this.outbox.expect(chatId, chunk);
      try {
        const message = await withTimeout(
          this.client.sendMessage(chatId, chunk, {
            linkPreview: false,
            sendSeen: false,
          }),
          this.config.sendTimeoutMs,
          `WhatsApp send timed out after ${this.config.sendTimeoutMs}ms`,
        );
        const id = message?.id?._serialized || message?.id?.id;
        this.outbox.record(chatId, chunk, id);
        sent.push(id || chunk.slice(0, 20));
        trace(`[send] ok ${i + 1}/${chunks.length} chat=${chatId} id=${id || '?'}`);
      } catch (err) {
        this.outbox.cancel(chatId, chunk);
        this.logger.error(`[send] FAILED ${i + 1}/${chunks.length} chat=${chatId}: ${err.message}`);
        throw err;
      }
      if (i < chunks.length - 1 && this.config.sendDelayMs > 0) {
        await sleep(this.config.sendDelayMs);
      }
    }
    return sent;
  }

  /**
   * Send text to a chat. Formatting and chunking happen here so every caller
   * (jobs, command replies, health warnings) follows the same rules.
   */
  send(chatId, text) {
    return this._enqueue(chatId, () => this._sendText(chatId, text));
  }

  /** Outgoing audio is delivered as its German transcript, never as audio. */
  async _sendAudioTranscript(chatId, filePath, options) {
    const stt = this.config.stt;
    const buffer = fs.readFileSync(filePath);
    if (buffer.length > stt.maxFileMb * 1024 * 1024) {
      throw new Error(
        `audio is ${formatBytes(buffer.length)}, larger than WS_BRIDGE_STT_MAX_FILE_MB=${stt.maxFileMb}`,
      );
    }
    const transcript = await this.transcribe(buffer, options.mimetype || '', this.config, this.logger);
    if (!transcript) {
      this.logger.info(`[stt] no speech detected in outgoing audio ${filePath}`);
      return [];
    }
    this.logger.info(`[stt] outgoing transcript (${transcript.length} chars): ${transcript.slice(0, 160)}`);
    return this._sendText(chatId, transcript);
  }

  async _getChat(chatId) {
    await this._ensureWWebJS(chatId);
    if (this._chats.has(chatId)) return this._chats.get(chatId);
    const chat = await this.client.getChatById(chatId);
    this._chats.set(chatId, chat);
    return chat;
  }

  /**
   * Send an image/video/audio/document from a local file.
   */
  sendMedia(chatId, filePath, options = {}) {
    return this._enqueue(chatId, async () => {
      const trace = this.config.traceMessages
        ? this.logger.info.bind(this.logger)
        : this.logger.debug.bind(this.logger);
      if (!this.client) throw new Error('WhatsApp client is not initialized');
      await this._ensureWWebJS(chatId);
      if (this.config.stt?.enabled && this.config.stt.outgoing && isAudioFile(filePath, options.mimetype)) {
        trace(`[stt] -> ${chatId} transcribing outgoing audio ${filePath}`);
        return this._sendAudioTranscript(chatId, filePath, options);
      }
      const media = MessageMedia.fromFilePath(filePath);
      if (options.mimetype) media.mimetype = options.mimetype;
      if (options.filename) media.filename = options.filename;
      const caption = options.caption
        ? (this.config.markdown ? toWhatsAppMarkdown(options.caption) : options.caption).slice(0, 1024)
        : undefined;
      const asDocument = !!options.asDocument;
      trace(
        `[media] -> ${chatId} file=${filePath} type=${media.mimetype} ` +
          `document=${asDocument} caption=${JSON.stringify(caption || '')}`,
      );
      if (caption) this.outbox.expect(chatId, caption);
      try {
        const message = await withTimeout(
          this.client.sendMessage(chatId, media, {
            caption,
            sendMediaAsDocument: asDocument,
            sendAudioAsVoice: !!options.asVoice,
            sendSeen: false,
            linkPreview: false,
          }),
          this.config.sendTimeoutMs,
          `WhatsApp media send timed out after ${this.config.sendTimeoutMs}ms`,
        );
        const id = message?.id?._serialized || message?.id?.id;
        if (caption) this.outbox.record(chatId, caption, id);
        trace(`[media] ok chat=${chatId} id=${id || '?'}`);
        return id;
      } catch (err) {
        if (caption) this.outbox.cancel(chatId, caption);
        this.logger.error(`[media] FAILED chat=${chatId}: ${err.message}`);
        throw err;
      }
    });
  }

  async setTyping(chatId, typing) {
    if (!this.client) return;
    try {
      const chat = await this._getChat(chatId);
      if (typing) await chat.sendStateTyping();
      else await chat.clearState();
    } catch (err) {
      this.logger.debug(`typing state failed for ${chatId}: ${err.message}`);
    }
  }

  async downloadMedia(message, timeoutMs = 60_000) {
    if (!message?.downloadMedia) throw new Error('message does not contain downloadable media');
    const media = await withTimeout(
      message.downloadMedia(),
      timeoutMs,
      `WhatsApp media download timed out after ${timeoutMs}ms`,
    );
    if (!media || !media.data) throw new Error('WhatsApp returned empty media');
    return {
      buffer: Buffer.from(media.data, 'base64'),
      mimetype: media.mimetype || 'application/octet-stream',
      filename: media.filename || '',
    };
  }

  /**
   * Own JID plus the LID/phone aliases WhatsApp now uses interchangeably.
   * The bridge accepts commands in either form.
   */
  async getSelfJids() {
    const jids = new Set();
    if (this.ownJid) jids.add(this.ownJid);
    if (this.client?.getContactLidAndPhone && this.ownJid) {
      try {
        const [pair] = await this.client.getContactLidAndPhone([this.ownJid]);
        if (pair?.lid) jids.add(pair.lid);
        if (pair?.pn) jids.add(pair.pn);
      } catch (err) {
        this.logger.debug(`cannot resolve own LID/PN aliases: ${err.message}`);
      }
    }
    return [...jids].filter(Boolean);
  }

  async destroy() {
    this.shuttingDown = true;
    this._clearReadyWatchdog();
    this._sendQueues.clear();
    if (this.client) {
      try {
        await Promise.race([
          this.client.destroy(),
          sleep(5000).then(() => {
            throw new Error('client.destroy timed out');
          }),
        ]);
      } catch (err) {
        this.logger.warn(`WhatsApp client shutdown: ${err.message}`);
      }
    }
    if (this._lightpandaProcess) {
      const child = this._lightpandaProcess;
      this._lightpandaProcess = null;
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
    }
  }
}

module.exports = { WhatsAppBridge, extractOwnJid };
