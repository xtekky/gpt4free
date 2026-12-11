'use strict';

const { ENGINES } = require('./engines');
const { killTree } = require('./process');
const { formatDuration, oneLine, stripAnsi } = require('./format');

const RUNNING = new Set(['queued', 'running']);

function globToRegExp(pattern) {
  const escaped = String(pattern)
    .replace(/[.+^${}()|[\]\\]/g, '\\$&')
    .replace(/\*/g, '.*')
    .replace(/\?/g, '.');
  return new RegExp(`^${escaped}$`, 'i');
}

function matchesJob(job, pattern) {
  if (!job) return false;
  const value = String(pattern || '').trim();
  if (!value || value === '*' || value === 'all') return true;

  const id = job.id;
  const engine = job.engine;

  if (value.includes('/')) {
    const [enginePattern, ...restParts] = value.split('/');
    const rest = restParts.join('/');
    const suffix = id.startsWith(`${engine}-`) ? id.slice(engine.length + 1) : id;
    return globToRegExp(enginePattern).test(engine) && (globToRegExp(rest).test(suffix) || globToRegExp(rest).test(id));
  }

  if (value.toLowerCase() === engine.toLowerCase()) return true;
  return globToRegExp(value).test(id);
}

class Job {
  constructor({ id, engine, chatId, replyChatId, prompt, options, manager }) {
    this.id = id;
    this.engine = engine;
    this.chatId = chatId;
    this.replyChatId = replyChatId;
    this.prompt = prompt;
    this.options = options || {};
    this.manager = manager;
    this.status = 'created';
    this.createdAt = Date.now();
    this.startedAt = null;
    this.endedAt = null;
    this.cancelRequested = false;
    this.cancelReason = null;
    this.finished = false;
    this.output = '';
    this.truncated = false;
    this.meta = {};
    this.child = null;
    this.abortController = new AbortController();
    this.buffer = '';
    this.flushTimer = null;
    this.lastError = null;
  }

  get signal() {
    return this.abortController.signal;
  }

  append(text) {
    this.manager._append(this, text);
  }

  notice(text) {
    this.manager._notice(this, text);
  }

  setMeta(patch) {
    if (patch && typeof patch === 'object') {
      this.meta = { ...this.meta, ...patch };
      if (this.meta.sessionId) this.sessionId = this.meta.sessionId;
    }
  }

  setSession(sessionId) {
    this.meta.sessionId = sessionId;
    this.sessionId = sessionId;
  }

  attachChild(child) {
    this.child = child;
  }

  detachChild(child) {
    if (this.child === child) this.child = null;
  }

  cancel(reason = 'stopped') {
    this.manager._cancelJob(this, reason);
  }

  sendMedia(filePath, options = {}) {
    return this.manager._sendMedia(this, filePath, options);
  }
}

class JobManager {
  constructor({ config, logger, state, sender, now = Date.now }) {
    this.config = config;
    this.logger = logger;
    this.state = state;
    this.sender = sender;
    this.now = now;
    this.counter = 0;
    this.all = new Map();
    this.queue = [];
    this.running = new Set();
    this.recent = [];
    this.shuttingDown = false;
    this.ctx = { config, logger, state, sender };
  }

  submit({ engine, prompt, chatId, replyChatId, sourceIds = [], options = {} }) {
    if (!ENGINES[engine]) {
      throw new Error(`unknown engine: ${engine}`);
    }
    if (this.shuttingDown) throw new Error('bridge is shutting down');

    this.counter += 1;
    const job = new Job({
      id: `${engine}-${this.counter}`,
      engine,
      chatId,
      replyChatId: replyChatId || chatId,
      prompt: String(prompt || ''),
      options: { ...options, sourceIds },
      manager: this,
    });
    this.all.set(job.id, job);

    if (this._canStart(job)) {
      this._start(job);
    } else {
      job.status = 'queued';
      this.queue.push(job);
      this.logger.info(`${job.id} queued (${this.queue.length} waiting)`);
      this._sendRaw(job, `⏳ *${job.id}* queued (${this.queue.length} waiting)`);
    }
    return job;
  }

  _canStart(job) {
    return (
      this.running.size < this.config.maxJobs &&
      this._runningInChat(job.chatId) < this.config.maxJobsPerChat
    );
  }

  _runningInChat(chatId) {
    let count = 0;
    for (const id of this.running) {
      const job = this.all.get(id);
      if (job && job.chatId === chatId) count += 1;
    }
    return count;
  }

  _start(job) {
    job.status = 'running';
    job.startedAt = this.now();
    this.running.add(job.id);
    this._setTyping(job.chatId, true);
    this.logger.info(`${job.id} started (${job.engine})`);

    if (this.config.startNotices && job.engine !== 'g4f') {
      let detail = '';
      if (job.prompt) {
        if (job.engine === 'shell') detail = `\n\`$ ${oneLine(job.prompt, 160)}\``;
        else if (['image', 'youtube', 'play'].includes(job.engine)) {
          detail = `\n\`${oneLine(job.prompt, 160)}\``;
        }
      }
      this._sendRaw(job, `▶️ *${job.id}* started${detail}`);
    }

    const runner = ENGINES[job.engine];
    Promise.resolve()
      .then(() => runner(job, this.ctx))
      .then(() => this._finish(job, 'done'))
      .catch((err) => {
        if (job.cancelRequested) this._finish(job, 'cancelled');
        else this._finish(job, 'failed', err);
      });
  }

  _append(job, text) {
    if (!text || job.finished) return;
    const chunk = String(text);
    if (job.output.length >= this.config.maxOutputChars) {
      if (!job.truncated) {
        job.truncated = true;
        this._sendRaw(job, `⚠️ *${job.id}* output limit reached; further output is dropped`);
      }
      return;
    }
    const room = this.config.maxOutputChars - job.output.length;
    const accepted = chunk.length > room ? chunk.slice(0, room) : chunk;
    job.output += accepted;
    if (this.config.streamMode === 'final') return;

    job.buffer += accepted;
    if (job.buffer.length >= this.config.streamChunkChars) {
      this._flush(job);
    } else if (!job.flushTimer) {
      job.flushTimer = setTimeout(() => {
        job.flushTimer = null;
        this._flush(job);
      }, this.config.streamFlushMs);
      job.flushTimer.unref?.();
    }
  }

  _flush(job) {
    if (job.flushTimer) {
      clearTimeout(job.flushTimer);
      job.flushTimer = null;
    }
    const text = job.buffer;
    job.buffer = '';
    if (!text || !stripAnsi(text).trim()) return;
    const prefixed = this._runningInChat(job.chatId) > 1 ? `[${job.id}]\n${text}` : text;
    this._sendRaw(job, prefixed);
  }

  _notice(job, text) {
    if (!text) return;
    this._flush(job);
    const prefixed = this._runningInChat(job.chatId) > 1 ? `[${job.id}] ${text}` : text;
    this._sendRaw(job, prefixed);
  }

  _sendRaw(job, text) {
    const body = String(text ?? '').trim();
    if (!body) return;
    Promise.resolve()
      .then(() => this.sender.send(job.replyChatId, body))
      .catch((err) => {
        this.logger.error(`${job.id}: send to ${job.replyChatId} failed: ${err.message}`);
        if (job.chatId && job.chatId !== job.replyChatId) {
          Promise.resolve()
            .then(() => this.sender.send(job.chatId, body))
            .then(() => this.logger.info(`${job.id}: delivered to fallback chat ${job.chatId}`))
            .catch((fallbackErr) =>
              this.logger.error(`${job.id}: fallback send to ${job.chatId} failed: ${fallbackErr.message}`),
            );
        }
      });
  }

  _setTyping(chatId, on) {
    try {
      Promise.resolve(this.sender.setTyping?.(chatId, on)).catch(() => {});
    } catch {
      // Typing is best effort.
    }
  }

  _sendMedia(job, filePath, options = {}) {
    const deliver = (chatId) => this.sender.sendMedia(chatId, filePath, options);
    return Promise.resolve()
      .then(() => deliver(job.replyChatId))
      .catch((err) => {
        this.logger.error(`${job.id}: media send to ${job.replyChatId} failed: ${err.message}`);
        if (job.chatId && job.chatId !== job.replyChatId) {
          return deliver(job.chatId).then((id) => {
            this.logger.info(`${job.id}: media delivered to fallback chat ${job.chatId}`);
            return id;
          });
        }
        throw err;
      });
  }

  _cancelJob(job, reason) {    if (!job || job.finished) return;
    job.cancelRequested = true;
    job.cancelReason = reason || 'stopped';
    try {
      job.abortController.abort(new Error(job.cancelReason));
    } catch {
      // ignore
    }
    if (job.child) {
      const child = job.child;
      killTree(child, 'SIGTERM');
      const timer = setTimeout(() => killTree(child, 'SIGKILL'), this.config.killGraceMs);
      timer.unref?.();
    }
  }

  _finish(job, status, err) {
    if (job.finished) return;
    if (this.config.streamMode === 'final') job.buffer = job.output;
    this._flush(job);
    job.finished = true;
    job.status = status;
    job.endedAt = this.now();
    job.lastError = err ? String(err.message || err) : null;
    this.running.delete(job.id);

    const duration = formatDuration(job.endedAt - (job.startedAt || job.createdAt));
    this.logger.info(`${job.id} ${status}${job.lastError ? `: ${oneLine(job.lastError, 200)}` : ''} (${duration})`);

    if (status === 'done') {
      // Keep chat quiet: final output/errors are already sent above.
    } else if (status === 'cancelled') {
      this._sendRaw(job, `⏹ *${job.id}* stopped`);
    } else {
      const message = job.lastError || 'unknown error';
      const trimmed = message.length > 1600 ? `${message.slice(0, 1600)}…` : message;
      this._sendRaw(job, `❌ *${job.id}* failed after ${duration}\n${trimmed}`);
    }

    this.recent.push(job.id);
    while (this.recent.length > 20) {
      const old = this.recent.shift();
      const oldJob = this.all.get(old);
      if (oldJob && oldJob.finished) this.all.delete(old);
    }

    if (this._runningInChat(job.chatId) === 0) this._setTyping(job.chatId, false);

    this._drain();
  }

  _details(job) {
    const meta = job.meta || {};
    const parts = [];
    const sessionId = meta.sessionId || job.sessionId;
    if (sessionId) parts.push(`session: \`${sessionId}\``);

    const usage = meta.usage || {};
    const tokens = usage.tokens && typeof usage.tokens === 'object' ? usage.tokens : usage;
    let cost = usage.cost;
    if (cost && typeof cost === 'object') cost = cost.total;
    if (typeof cost === 'number' && cost > 0) parts.push(`cost: $${cost.toFixed(4)}`);
    const input = Number(tokens.input) || 0;
    const output = Number(tokens.output) || 0;
    if (input || output) parts.push(`tokens: ${input} in / ${output} out`);
    if (job.engine === 'shell' && meta.exitCode !== undefined && meta.exitCode !== null) {
      parts.push(`exit: ${meta.exitCode}`);
    }
    if (meta.cwd && job.engine !== 'g4f') parts.push(`cwd: ${meta.cwd}`);
    return parts.join(' · ');
  }

  _drain() {
    if (this.shuttingDown) return;
    let progressed = true;
    while (progressed) {
      progressed = false;
      for (let i = 0; i < this.queue.length; i += 1) {
        const job = this.queue[i];
        if (job.finished) {
          this.queue.splice(i, 1);
          i -= 1;
          continue;
        }
        if (this._canStart(job)) {
          this.queue.splice(i, 1);
          this._start(job);
          progressed = true;
          break;
        }
      }
    }
  }

  list(chatId) {
    const active = [];
    for (const job of this.all.values()) {
      if (job.chatId !== chatId || !RUNNING.has(job.status)) continue;
      active.push(job);
    }
    active.sort((a, b) => a.createdAt - b.createdAt);
    return active;
  }

  describe(chatId, { now = this.now() } = {}) {
    const active = this.list(chatId);
    const recent = this.recent
      .slice()
      .reverse()
      .map((id) => this.all.get(id))
      .filter((job) => job && job.chatId === chatId)
      .slice(0, 6);

    if (!active.length && !recent.length) return 'No jobs for this chat yet.';

    const lines = ['*Jobs*'];
    for (const job of active) {
      const since = now - (job.startedAt || job.createdAt);
      const state = job.status === 'running' ? '▶️ running' : '⏳ queued';
      lines.push(`${state} *${job.id}* · ${formatDuration(since)} · ${oneLine(job.prompt, 90) || '(no prompt)'}`);
    }
    if (this.queue.length) {
      const queued = this.queue.filter((job) => job.chatId === chatId).length;
      if (queued) lines.push(`queue: ${queued} job(s)`);
    }
    for (const job of recent) {
      if (RUNNING.has(job.status)) continue;
      const icon = job.status === 'done' ? '✅' : job.status === 'cancelled' ? '⏹' : '❌';
      const duration = formatDuration((job.endedAt || now) - (job.startedAt || job.createdAt));
      lines.push(`${icon} *${job.id}* · ${duration}`);
    }
    return lines.join('\n');
  }

  stop(pattern, chatId) {
    let candidates = [...this.all.values()].filter(
      (job) => job.chatId === chatId && RUNNING.has(job.status) && !job.finished,
    );
    if (!candidates.length) return { stopped: [], message: 'Nothing to stop.' };

    let targets;
    if (!pattern || !String(pattern).trim()) {
      targets = [
        candidates
          .slice()
          .sort((a, b) => (b.startedAt || b.createdAt) - (a.startedAt || a.createdAt))[0],
      ];
    } else {
      targets = candidates.filter((job) => matchesJob(job, pattern));
    }

    if (!targets.length) {
      return { stopped: [], message: `No running jobs match \`${pattern}\`.` };
    }

    const stopped = [];
    for (const job of targets) {
      if (job.status === 'queued') {
        job.finished = true;
        job.status = 'cancelled';
        job.endedAt = this.now();
        this.queue = this.queue.filter((queued) => queued !== job);
        this._sendRaw(job, `⏹ *${job.id}* cancelled while queued`);
      } else {
        this._cancelJob(job, 'stopped');
      }
      stopped.push(job.id);
    }
    return { stopped, message: `⏹ stopping: ${stopped.join(', ')}` };
  }

  snapshot() {
    return {
      running: this.running.size,
      queued: this.queue.length,
      jobs: [...this.all.values()]
        .filter((job) => RUNNING.has(job.status))
        .map((job) => ({
          id: job.id,
          engine: job.engine,
          chatId: job.chatId,
          status: job.status,
          startedAt: job.startedAt,
          prompt: oneLine(job.prompt, 100),
        })),
    };
  }

  async shutdown() {
    this.shuttingDown = true;
    for (const job of this.queue) {
      job.finished = true;
      job.status = 'cancelled';
    }
    this.queue = [];
    for (const id of [...this.running]) {
      const job = this.all.get(id);
      if (job) this._cancelJob(job, 'bridge shutdown');
    }
    const deadline = Date.now() + 3500;
    while (this.running.size && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    return this.running.size === 0;
  }
}

module.exports = {
  Job,
  JobManager,
  globToRegExp,
  matchesJob,
};
