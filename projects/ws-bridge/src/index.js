#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const pkg = require('../package.json');
const { assertConfig, describeConfig, loadConfig, normalizeJid } = require('./config');
const { createLogger } = require('./logger');
const { Outbox } = require('./outbox');
const { StateStore } = require('./state');
const { ChatBatcher } = require('./debounce');
const { JobManager } = require('./jobs');
const { IMMEDIATE_COMMANDS, PROMPT_ALIASES, helpText, matchIgnoredPrefix, parseCommand, shellCommandText, splitBatch } = require('./router');
const { isSelfNote, jidUser, resolveWorkingDir, sameUser } = require('./util');
const { commandExists } = require('./process');
const { openUrl } = require('./openurl');
const { formatDuration, formatBytes, oneLine } = require('./format');
const { transcribeBuffer } = require('./stt');

const startedAt = Date.now();

const AUDIO_MESSAGE_TYPES = new Set(['ptt', 'audio']);

function isAudioEvent(event) {
  if (!event?.hasMedia) return false;
  if (AUDIO_MESSAGE_TYPES.has(String(event.type || '').toLowerCase())) return true;
  return String(event.mimetype || '').toLowerCase().startsWith('audio/');
}

function printCliHelp() {
  process.stdout.write(`ws-bridge ${pkg.version}

Usage:
  node src/index.js             start the WhatsApp bridge
  node src/index.js --check     validate configuration and print resolved settings
  node src/index.js --version   print version
  node src/index.js --help      this help

Configuration is read from environment variables and .env files.
See .env.example and README.md.
`);
}

function resolveJid(value, ownJid) {
  if (!value) return '';
  const normalized = normalizeJid(value);
  if (normalized === 'self') return ownJid || '';
  return normalized;
}

async function runCheck() {
  const config = loadConfig();
  const logger = createLogger('error');
  const { errors, warnings } = assertConfig(config);
  const report = describeConfig(config);
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);

  const major = Number.parseInt(process.versions.node.split('.')[0], 10);
  if (major < 20) errors.push(`Node.js 20+ required, running ${process.version}`);

  try {
    fs.mkdirSync(config.dataDir, { recursive: true });
    fs.accessSync(config.dataDir, fs.constants.W_OK);
    process.stdout.write(`data dir: ${config.dataDir} (writable)\n`);
  } catch (err) {
    errors.push(`data dir is not writable: ${config.dataDir}: ${err.message}`);
  }

  for (const root of config.allowedCwds) {
    if (!fs.existsSync(root)) warnings.push(`allowed cwd does not exist: ${root}`);
  }

  for (const [name, bin] of Object.entries({
    g4f: '(HTTP API, no binary required)',
    'g4f-go': config.g4fGo.bin,
    opencode: config.opencode.bin,
    pi: config.pi.bin,
  })) {
    if (name === 'g4f') continue;
    if (await commandExists(bin)) process.stdout.write(`${name}: ${bin} found\n`);
    else warnings.push(`${name}: command not found on PATH: ${bin}`);
  }

  if (await commandExists(config.youtube.ffmpeg)) {
    process.stdout.write(`ffmpeg: ${config.youtube.ffmpeg} found\n`);
  } else {
    warnings.push(`ffmpeg: not found; /yt, /play and /stt need it (${config.youtube.ffmpeg})`);
  }
  if (await commandExists(config.youtube.bin)) {
    process.stdout.write(`yt-dlp: ${config.youtube.bin} found\n`);
  } else if (config.youtube.autoInstall) {
    warnings.push(`yt-dlp: not found; it will be auto-installed into ${config.youtube.binDir} on first /yt or /play`);
  } else {
    warnings.push(`yt-dlp: not found and auto-install is disabled (${config.youtube.bin})`);
  }

  if (config.stt.enabled) {
    try {
      require.resolve('@huggingface/transformers');
      process.stdout.write('stt: @huggingface/transformers found\n');
    } catch {
      warnings.push('stt: @huggingface/transformers is not installed; run npm install @huggingface/transformers');
    }
    const modelDir = path.join(config.stt.cacheDir, config.stt.model);
    if (fs.existsSync(modelDir)) process.stdout.write(`stt model cache: ${modelDir}\n`);
    else warnings.push(`stt: model ${config.stt.model} will download to ${modelDir} on first audio`);
  }

  if (config.whatsapp.chromePath) {
    if (fs.existsSync(config.whatsapp.chromePath)) {
      process.stdout.write(`chrome: ${config.whatsapp.chromePath} found\n`);
    } else {
      errors.push(`WS_BRIDGE_CHROME_PATH does not exist: ${config.whatsapp.chromePath}`);
    }
  }

  for (const warning of warnings) process.stderr.write(`warning: ${warning}\n`);
  for (const error of errors) process.stderr.write(`error: ${error}\n`);
  if (errors.length) return 1;
  if (warnings.length) process.stderr.write(`${warnings.length} warning(s); configuration is usable.\n`);
  else process.stderr.write('configuration OK\n');
  return 0;
}

async function runBridge() {
  const config = loadConfig();
  const { errors, warnings } = assertConfig(config);
  if (errors.length) {
    for (const error of errors) process.stderr.write(`ws-bridge: ${error}\n`);
    process.exitCode = 1;
    return;
  }

  fs.mkdirSync(config.dataDir, { recursive: true });
  const logger = createLogger(config.logLevel);
  const trace = (...args) => (config.traceMessages ? logger.info(...args) : logger.debug(...args));
  for (const warning of warnings) logger.warn(warning);

  const { WhatsAppBridge } = require('./whatsapp');
  const state = new StateStore(config.stateFile, { logger }).load();
  const outbox = new Outbox();
  const bridge = new WhatsAppBridge({ config, logger, outbox });
  const jobs = new JobManager({ config, logger, state, sender: bridge });

  const controlChats = new Set();
  const discoveredSelfChats = new Set();
  const replyChatExplicit = Boolean(config.replyChat) && config.replyChat !== 'self';
  let replyChat = '';

  const resolveControlChats = (ownJid) => {
    controlChats.clear();
    for (const entry of config.controlChats) {
      const resolved = resolveJid(entry, ownJid);
      if (resolved) controlChats.add(resolved);
    }
    for (const chatId of discoveredSelfChats) controlChats.add(chatId);
    if (!controlChats.size && ownJid) controlChats.add(ownJid);
    replyChat = resolveJid(config.replyChat, ownJid) || [...controlChats][0] || '';
    if (replyChat) controlChats.add(replyChat);
    config.controlChats = [...controlChats];
    config.replyChat = replyChat;
    if (ownJid) {
      config.allowedUsers = config.allowedUsers
        .map((entry) => (entry === 'self' ? ownJid : entry))
        .filter(Boolean);
    }
    logger.info(`control chat(s): ${[...controlChats].join(', ') || '(none)'}`);
    logger.info(`reply chat: ${replyChat || '(none)'}`);
  };

  if (!config.controlChats.includes('self')) resolveControlChats('');

  const batcher = new ChatBatcher({
    quietMs: config.debounceMs,
    maxWaitMs: config.batchMaxMs,
    maxItems: config.batchMaxMessages,
    logger,
    onFlush: async (chatId, items) => {
      trace(`[batch] flush chat=${chatId} items=${items.length}: ${items.map((item) => item.id).join(', ')}`);
      const fresh = [];
      for (const item of items) {
        if (outbox.match(chatId, item.text, item.id)) {
          logger.debug(`dropping bridge echo ${item.id || item.text.slice(0, 30)}`);
          continue;
        }
        fresh.push(item);
      }
      if (!fresh.length) {
        trace(`[batch] all items were bridge echoes`);
        return;
      }

      const segments = splitBatch(fresh, config.defaultEngine);
      const remote = !fresh.every((item) => item.fromMe);
      const replyChatId = fresh[0].replyChatId || replyChat || chatId;
      trace(
        `[batch] fresh=${fresh.length} remote=${remote} reply=${replyChatId} ` +
          `segments=${segments.map((segment) => `${segment.engine}:${segment.prompt.length}`).join(',')}`,
      );

      for (const segment of segments) {
        if (remote && segment.engine !== 'g4f' && !config.remoteAgents) {
          await safeSend(
            bridge,
            replyChatId,
            `🚫 remote agent/shell commands are disabled (set WS_BRIDGE_REMOTE_AGENTS=true to allow)`,
            logger,
          );
          continue;
        }
        try {
          const job = jobs.submit({
            engine: segment.engine,
            prompt: segment.prompt,
            chatId,
            replyChatId,
            sourceIds: segment.sourceIds,
          });
          trace(`[batch] submitted ${job.id} status=${job.status}`);
        } catch (err) {
          logger.error(`cannot submit ${segment.engine}: ${err.stack || err.message}`);
          await safeSend(bridge, replyChatId, `❌ cannot start ${segment.engine}: ${err.message}`, logger);
        }
      }
    },
  });

  const sendReply = async (chatId, text, fallbackChatId) => {
    trace(`[reply] -> ${chatId} fallback=${fallbackChatId || '-'} text=${JSON.stringify(String(text).slice(0, 100))}`);
    try {
      await bridge.send(chatId, text);
      trace(`[reply] sent to ${chatId}`);
    } catch (err) {
      logger.error(`cannot send to ${chatId}: ${err.stack || err.message}`);
      if (fallbackChatId && fallbackChatId !== chatId) {
        trace(`[reply] retrying in ${fallbackChatId}`);
        await safeSend(bridge, fallbackChatId, text, logger);
      }
    }
  };

  const replyTarget = (event) => {
    if (!event.fromMe) return event.chatId;
    if (replyChatExplicit && replyChat) return replyChat;
    return event.chatId;
  };

  const currentChat = (chatId) => state.getChat(chatId);

  const submitEngine = async (event, engine, prompt) => {
    const replyChatId = replyTarget(event);
    if (!event.fromMe && !config.remoteAgents) {
      await sendReply(replyChatId, '🚫 remote media/agent commands are disabled (set WS_BRIDGE_REMOTE_AGENTS=true to allow)');
      return;
    }
    try {
      const job = jobs.submit({
        engine,
        prompt: String(prompt || ''),
        chatId: event.chatId,
        replyChatId,
      });
      trace(`[cmd] submitted ${job.id} engine=${engine} status=${job.status}`);
    } catch (err) {
      logger.error(`cannot submit ${engine}: ${err.stack || err.message}`);
      await sendReply(replyChatId, `❌ cannot start ${engine}: ${err.message}`);
    }
  };

  const handleCommand = async (event, command) => {
    const chatId = event.chatId;
    const replyChatId = replyTarget(event);
    const reply = (text) => sendReply(replyChatId, text, event.chatId);
    const arg = command.rest.split('\n')[0].trim();
    const name = command.name;
    const chat = currentChat(chatId);
    logger.info(`command /${name} from ${chatId} -> ${replyChatId}`);

    switch (name) {
      case 'help':
      case 'start': {
        await reply(helpText(config));
        return;
      }
      case 'ping': {
        await reply(`pong · ${formatDuration(Date.now() - startedAt)} uptime`);
        return;
      }
      case 'version': {
        await reply(`ws-bridge ${pkg.version} · node ${process.version}`);
        return;
      }
      case 'id': {
        await reply(
          [
            `chat: \`${chatId}\``,
            `sender: \`${event.senderId}\``,
            `own: \`${bridge.ownJid || 'unknown'}\``,
            `reply: \`${replyChatId}\``,
            `control: ${[...controlChats].map((id) => `\`${id}\``).join(', ') || '(none)'}`,
          ].join('\n'),
        );
        return;
      }
      case 'stop': {
        const discarded = batcher.discard(chatId);
        const result = jobs.stop(arg, chatId);
        if (discarded) logger.debug(`discarded ${discarded} pending message(s) for ${chatId}`);
        await reply(result.message);
        return;
      }
      case 'jobs': {
        await reply(jobs.describe(chatId));
        return;
      }
      case 'gen':
      case 'image':
      case 'imagine': {
        await submitEngine(event, 'image', command.rest.trim());
        return;
      }
      case 'yt':
      case 'youtube': {
        await submitEngine(event, 'youtube', command.rest.trim());
        return;
      }
      case 'play':
      case 'open': {
        await submitEngine(event, 'play', command.rest.trim());
        return;
      }
      case 'url':
      case 'openurl':
      case 'browse': {
        const target = command.rest.split('\n')[0].trim();
        if (!target) {
          await reply('usage: /url <https://...>');
          return;
        }
        if (!event.fromMe && !config.remoteAgents) {
          await reply('🚫 remote host actions are disabled (set WS_BRIDGE_REMOTE_AGENTS=true to allow)');
          return;
        }
        try {
          const opened = await openUrl(config, target, logger);
          trace(`[open] ${opened.command} ${opened.args.join(' ')}`);
          await reply(`🌐 opened on host:\n${opened.url}`);
        } catch (err) {
          await reply(`❌ ${err.message}`);
        }
        return;
      }
      case 'status': {
        const lines = [
          jobs.describe(chatId),
          '',
          `ready: ${bridge.isReady ? 'yes' : 'no'} · uptime: ${formatDuration(Date.now() - startedAt)}`,
          `pending: ${batcher.pending(chatId)} message(s)`,
          `engine: ${config.defaultEngine} · model: ${chat.model || config.g4f.model}`,
          `cwd: \`${chat.cwd || config.cwdDefault}\``,
          `opencode session: \`${chat.sessions.opencode || '(new)'}\``,
          `pi session: \`${chat.sessions.pi || '(new)'}\``,
          `g4f: ${config.g4f.baseUrl}`,
        ];
        await reply(lines.join('\n'));
        return;
      }
      case 'new':
      case 'clear': {
        const target = (name === 'clear' ? 'g4f' : arg || 'all').toLowerCase();
        const valid = new Set(['all', 'g4f', 'chat', 'opencode', 'pi']);
        if (!valid.has(target)) {
          await reply('usage: /new [all|g4f|opencode|pi]');
          return;
        }
        const busy = jobs
          .list(chatId)
          .filter((job) => job.status === 'running' && (target === 'all' || job.engine === target || (target === 'chat' && job.engine === 'g4f')));
        if (busy.length) {
          await reply(`⏹ stop ${busy.map((job) => job.id).join(', ')} before resetting that session`);
          return;
        }
        const cleared = [];
        if (target === 'all' || target === 'g4f' || target === 'chat') {
          chat.history = [];
          cleared.push('g4f history');
        }
        if (target === 'all' || target === 'opencode') {
          delete chat.sessions.opencode;
          cleared.push('opencode session');
        }
        if (target === 'all' || target === 'pi') {
          delete chat.sessions.pi;
          cleared.push('pi session');
        }
        chat.updatedAt = Date.now();
        state.scheduleSave();
        await reply(`🧹 reset ${cleared.join(', ')}`);
        return;
      }
      case 'model': {
        if (!arg) {
          await reply(
            `g4f model: \`${chat.model || config.g4f.model}\`\nusage: /model <name> or /model reset`,
          );
          return;
        }
        if (['reset', 'default', 'clear'].includes(arg.toLowerCase())) {
          chat.model = null;
          state.scheduleSave();
          await reply(`g4f model reset to \`${config.g4f.model}\``);
          return;
        }
        chat.model = arg;
        state.scheduleSave();
        await reply(`g4f model set to \`${arg}\``);
        return;
      }
      case 'cd': {
        if (!arg) {
          await reply(`cwd: \`${chat.cwd || config.cwdDefault}\``);
          return;
        }
        let requested = command.rest.trim();
        if ((requested.startsWith('"') && requested.endsWith('"')) || (requested.startsWith("'") && requested.endsWith("'"))) {
          requested = requested.slice(1, -1);
        }
        try {
          const dir = resolveWorkingDir(config, requested, chat.cwd || config.cwdDefault);
          chat.cwd = dir;
          state.scheduleSave();
          await reply(`cwd set to \`${dir}\``);
        } catch (err) {
          await reply(`❌ ${err.message}`);
        }
        return;
      }
      case 'pwd': {
        await reply(`cwd: \`${chat.cwd || config.cwdDefault}\``);
        return;
      }
      default: {
        await reply('unknown command; try /help');
      }
    }
  };

  let sttChain = Promise.resolve();

  async function handleAudio(event, originalText) {
    const replyChatId = replyTarget(event);
    if (!config.stt.enabled) {
      await sendReply(replyChatId, '🎤 speech-to-text is disabled (WS_BRIDGE_STT=false)', event.chatId);
      return;
    }
    bridge.setTyping(event.chatId, true);
    try {
      trace(`[stt] downloading ${event.type || 'audio'} from ${event.chatId} (${event.mimetype || '?'})`);
      const media = await bridge.downloadMedia(event.raw, config.stt.downloadTimeoutMs);
      if (media.buffer.length > config.stt.maxFileMb * 1024 * 1024) {
        throw new Error(
          `audio is ${formatBytes(media.buffer.length)}, larger than WS_BRIDGE_STT_MAX_FILE_MB=${config.stt.maxFileMb}`,
        );
      }
      trace(`[stt] downloaded ${formatBytes(media.buffer.length)} ${media.mimetype}`);
      if (config.stt.notify) {
        await sendReply(replyChatId, `🎤 transcribing ${formatBytes(media.buffer.length)} audio...`, event.chatId);
      }
      const transcript = await transcribeBuffer(media.buffer, media.mimetype, config, logger);
      if (!transcript) {
        await sendReply(replyChatId, '🎤 (no speech detected)', event.chatId);
        return;
      }
      logger.info(`[stt] transcript (${transcript.length} chars): ${oneLine(transcript, 160)}`);
      if (config.stt.notify) {
        await sendReply(replyChatId, `🎤 ${transcript}`, event.chatId);
      }
      // Route the transcript through the normal command/batch pipeline.
      await handleMessage({
        ...event,
        id: `${event.id || 'audio'}:stt`,
        body: transcript,
        hasMedia: false,
        mimetype: '',
        type: 'chat',
        timestamp: Math.floor(Date.now() / 1000),
        source: 'stt',
      });
    } catch (err) {
      logger.error(`[stt] transcription failed: ${err.stack || err.message}`);
      await sendReply(replyChatId, `❌ transcription failed: ${err.message}`, event.chatId);
    } finally {
      bridge.setTyping(event.chatId, false);
    }
  }

  const enqueueTranscription = (event, text) => {
    const next = sttChain.then(() => handleAudio(event, text));
    sttChain = next.catch(() => {});
    return next;
  };

  const handleMessage = async (event) => {
    const chatId = event.chatId;
    const fromMe = event.fromMe;
    const text = String(event.body || '').trim();
    const command = text ? parseCommand(text) : null;
    const selfNote =
      fromMe && (isSelfNote(event) || controlChats.has(event.to) || sameUser(event.to, bridge.ownJid));

    trace(
      `[in] source=${event.source || '?'} id=${event.id || '?'} chat=${chatId} me=${fromMe} ` +
        `selfNote=${selfNote} control=${controlChats.has(chatId)} from=${event.from || '?'} to=${event.to || '?'} ` +
        `text=${JSON.stringify(text.slice(0, 120))}`,
    );

    const ignoredPrefix = matchIgnoredPrefix(text, config.ignorePrefixes);
    if (ignoredPrefix) {
      trace(`[in] ignored note: message starts with ${JSON.stringify(ignoredPrefix)}`);
      return;
    }

    if (outbox.hasId(event.id)) {
      trace(`[in] dropped echo id=${event.id}`);
      return;
    }

    if (fromMe) {
      if (!controlChats.has(chatId) && !selfNote) {
        if (command) {
          logger.warn(
            `ignored self command "${command.name}" in unknown chat ${chatId} ` +
              `(from=${event.from || '?'} to=${event.to || '?'}); ` +
              `configure WS_BRIDGE_CONTROL_CHATS or send in the control chat`,
          );
        } else if (config.debugMessages) {
          logger.debug(`ignoring self message in ${chatId} (from=${event.from} to=${event.to})`);
        }
        return;
      }
      if (selfNote && !controlChats.has(chatId)) {
        discoveredSelfChats.add(chatId);
        controlChats.add(chatId);
        logger.info(`discovered note-to-self chat ${chatId}`);
      }
      trace(`[in] accepted self message chat=${chatId}`);
    } else {
      if (event.isGroup && !config.allowGroups) {
        if (command) {
          logger.warn(
            `ignored command "${command.name}" in group ${chatId}; set WS_BRIDGE_ALLOW_GROUPS=true to allow`,
          );
        }
        return;
      }
      if (event.isNewsletter) return;
      const sender = event.senderId;
      const allowed = config.allowedUsers.some((entry) => jidUser(entry) === jidUser(sender));
      if (!allowed) {
        if (command) {
          logger.warn(
            `ignored command "${command.name}" from ${sender} in ${chatId}; ` +
              `add the number to WS_BRIDGE_ALLOWED_USERS to allow it`,
          );
        } else if (config.debugMessages) {
          logger.debug(`ignoring message from ${event.senderId} in ${chatId}`);
        }
        return;
      }
      trace(`[in] accepted remote message sender=${sender} chat=${chatId}`);
    }

    if (isAudioEvent(event)) {
      trace(`[in] audio message type=${event.type} mimetype=${event.mimetype}`);
      await enqueueTranscription(event, text);
      return;
    }

    if (!text) {
      if (event.hasMedia && !fromMe) {
        const target = replyTarget(event);
        await sendReply(target, 'Only text messages are supported.', event.chatId);
      }
      return;
    }

    // Control commands are never dropped because of the backlog/age filter.
    if (command && IMMEDIATE_COMMANDS.has(command.name)) {
      trace(`[in] immediate command /${command.name}`);
      await handleCommand(event, command);
      return;
    }

    // Unknown /commands and /sh, /shell, /exec run immediately through the
    // shell instead of waiting for the batch window.
    if (command && !PROMPT_ALIASES.has(command.name)) {
      const shellText = shellCommandText(command);
      trace(`[in] shell command /${command.name}: ${JSON.stringify(shellText.slice(0, 160))}`);
      if (!fromMe && !config.remoteAgents) {
        await sendReply(replyTarget(event), '🚫 remote shell commands are disabled (set WS_BRIDGE_REMOTE_AGENTS=true to allow)');
        return;
      }
      try {
        const job = jobs.submit({
          engine: 'shell',
          prompt: shellText,
          chatId,
          replyChatId: replyTarget(event),
        });
        trace(`[in] submitted ${job.id} status=${job.status}`);
      } catch (err) {
        logger.error(`cannot submit shell: ${err.stack || err.message}`);
        await sendReply(replyTarget(event), `❌ cannot start shell: ${err.message}`);
      }
      return;
    }

    if (config.ignoreOlderThanMs > 0) {
      const age = Date.now() - Number(event.timestamp) * 1000;
      if (age > config.ignoreOlderThanMs) {
        trace(`[in] dropped old message from ${chatId} (${Math.round(age / 1000)}s)`);
        return;
      }
    }

    batcher.push(chatId, {
      id: event.id,
      text,
      timestamp: event.timestamp,
      fromMe,
      replyChatId: replyTarget(event),
    });
    trace(`[in] buffered chat=${chatId} pending=${batcher.pending(chatId)}`);
  };

  let pollTimer = null;
  let heartbeatTimer = null;
  let polling = false;
  let lastPollErrorAt = 0;

  const pollOnce = async () => {
    if (!config.pollMs || !bridge.isReady || polling) return;
    polling = true;
    try {
      for (const chatId of controlChats) {
        try {
          const fresh = await bridge.pollChat(chatId, { limit: config.pollLimit });
          if (fresh.length) trace(`[poll] ${chatId}: ${fresh.length} new message(s)`);
        } catch (err) {
          const now = Date.now();
          if (now - lastPollErrorAt > 60_000) {
            lastPollErrorAt = now;
            logger.warn(`[poll] ${chatId} failed: ${err.message}`);
          } else {
            logger.debug(`[poll] ${chatId} failed: ${err.message}`);
          }
        }
      }
    } finally {
      polling = false;
    }
  };

  const startPolling = () => {
    if (!config.pollMs || pollTimer) return;
    logger.info(`control polling enabled every ${config.pollMs}ms (fallback for message_create)`);
    pollTimer = setInterval(() => {
      pollOnce().catch((err) => logger.error(`[poll] ${err.stack || err.message}`));
    }, config.pollMs);
    pollTimer.unref?.();
  };

  const baselinePolling = async () => {
    if (!config.pollMs) return;
    for (const chatId of controlChats) {
      try {
        await bridge.pollChat(chatId, { limit: config.pollLimit, baseline: true });
        trace(`[poll] baseline marked for ${chatId}`);
      } catch (err) {
        logger.warn(`[poll] baseline for ${chatId} failed: ${err.message}`);
      }
    }
  };

  if (config.heartbeatMs > 0) {
    heartbeatTimer = setInterval(() => {
      const stats = bridge.stats();
      const pending = [...controlChats].map((id) => `${id}:${batcher.pending(id)}`).join(', ') || '-';
      logger.info(
        `[heartbeat] ready=${stats.ready} seen=${stats.messagesSeen} ` +
          `last=${stats.lastMessageAt ? new Date(stats.lastMessageAt).toISOString() : 'never'} ` +
          `control=${[...controlChats].join(',') || '-'} pending=${pending} ` +
          `jobs=${JSON.stringify(jobs.snapshot())}`,
      );
    }, config.heartbeatMs);
    heartbeatTimer.unref?.();
  }

  bridge.on('ready', async ({ ownJid }) => {
    resolveControlChats(ownJid);
    try {
      const aliases = await Promise.race([
        bridge.getSelfJids(),
        new Promise((resolve) => {
          const timer = setTimeout(() => resolve([]), 3000);
          timer.unref?.();
        }),
      ]);
      for (const alias of aliases) {
        discoveredSelfChats.add(alias);
        controlChats.add(alias);
      }
      logger.info(`self JID aliases: ${aliases.join(', ') || '(none)'}`);
    } catch (err) {
      logger.warn(`cannot resolve self JID aliases: ${err.message}`);
    }
    logger.info(
      `ready details: own=${ownJid || '?'} control=${[...controlChats].join(',') || '-'} ` +
        `reply=${replyChat || '-'} replyExplicit=${replyChatExplicit} pollMs=${config.pollMs}`,
    );
    if (!controlChats.size) {
      logger.error('no control chat could be resolved; messages will be ignored');
      return;
    }
    await baselinePolling();
    if (config.onlineNotice) {
      const target = replyChat || [...controlChats][0];
      const text =
        `✅ ws-bridge ${pkg.version} online\n` +
        `own: ${ownJid || '?'}\n` +
        `control: ${[...controlChats].join(', ')}\n` +
        `send /help for commands, /status for jobs`;
      const targets = [...new Set([target, ...controlChats])].filter(Boolean);
      for (const candidate of targets) {
        logger.info(`sending online notice to ${candidate}`);
        if (await safeSend(bridge, candidate, text, logger)) break;
      }
      logger.info('online notice send attempt finished');
    }
    startPolling();
  });

  bridge.on('message', (event) => {
    handleMessage(event).catch((err) => logger.error(`message handler failed: ${err.stack || err.message}`));
  });

  bridge.on('disconnected', (reason) => {
    logger.warn(`WhatsApp disconnected (${reason || 'unknown'}); jobs will be stopped`);
    if (config.exitOnDisconnect) shutdown(2, 'disconnected');
  });

  bridge.on('auth_failure', (message) => {
    logger.error(`authentication failed: ${message || 'unknown'}`);
    if (config.exitOnDisconnect) shutdown(3, 'auth failure');
  });

  bridge.on('ready_timeout', (info) => {
    logger.error(
      `ready timeout after ${info.elapsed}s: state=${info.state} loading=${info.loading ?? '?'}% ` +
        `version=${info.version} url=${info.url}`,
    );
    if (config.whatsapp.exitOnReadyTimeout) shutdown(4, 'ready timeout');
  });

  let healthServer = null;
  if (config.health.port > 0) {
    healthServer = http.createServer((req, res) => {
      if (req.url !== '/' && !req.url.startsWith('/healthz')) {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('not found\n');
        return;
      }
      const body = JSON.stringify(
        {
          ok: true,
          version: pkg.version,
          ready: bridge.isReady,
          ownJid: bridge.ownJid || null,
          uptimeMs: Date.now() - startedAt,
          bridge: bridge.stats(),
          controlChats: [...controlChats],
          replyChat: replyChat || null,
          ...jobs.snapshot(),
        },
        null,
        2,
      );
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(`${body}\n`);
    });
    healthServer.listen(config.health.port, config.health.host, () => {
      logger.info(`health endpoint: http://${config.health.host}:${config.health.port}/healthz`);
    });
    healthServer.on('error', (err) => logger.warn(`health endpoint failed: ${err.message}`));
  }

  let shuttingDown = false;
  async function shutdown(code = 0, reason = 'shutdown') {
    if (shuttingDown) return;
    shuttingDown = true;
    logger.info(`${reason}: stopping jobs and WhatsApp client`);
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (heartbeatTimer) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
    batcher.stop();
    try {
      await jobs.shutdown();
    } catch (err) {
      logger.warn(`job shutdown: ${err.message}`);
    }
    await bridge.destroy();
    state.close();
    if (healthServer) healthServer.close();
    process.exit(code);
  }

  process.on('SIGINT', () => {
    shutdown(0, 'SIGINT');
  });
  process.on('SIGTERM', () => {
    shutdown(0, 'SIGTERM');
  });
  process.on('unhandledRejection', (err) => {
    logger.error(`unhandled rejection: ${err && err.stack ? err.stack : err}`);
  });
  process.on('uncaughtException', (err) => {
    logger.error(`uncaught exception: ${err && err.stack ? err.stack : err}`);
    shutdown(1, 'uncaught exception');
  });

  await bridge.start();
}

async function safeSend(bridge, chatId, text, logger) {
  try {
    await bridge.send(chatId, text);
    return true;
  } catch (err) {
    logger.error(`cannot send to ${chatId}: ${err.stack || err.message}`);
    return false;
  }
}

async function main() {
  const args = process.argv.slice(2);
  if (args.includes('--help') || args.includes('-h')) {
    printCliHelp();
    return;
  }
  if (args.includes('--version') || args.includes('-v')) {
    process.stdout.write(`${pkg.version}\n`);
    return;
  }
  if (args.includes('--check')) {
    process.exitCode = await runCheck();
    return;
  }
  await runBridge();
}

if (require.main === module) {
  main().catch((err) => {
    process.stderr.write(`ws-bridge: ${err && err.stack ? err.stack : err}\n`);
    process.exitCode = 1;
  });
}

module.exports = { main, runBridge, runCheck };
