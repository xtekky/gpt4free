'use strict';

const fs = require('node:fs');
const path = require('node:path');

function emptyChat() {
  return {
    history: [],
    sessions: {},
    model: null,
    cwd: null,
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
}

function normalizeChat(chat) {
  const base = chat && typeof chat === 'object' ? chat : {};
  return {
    ...emptyChat(),
    ...base,
    history: Array.isArray(base.history) ? base.history : [],
    sessions: base.sessions && typeof base.sessions === 'object' ? base.sessions : {},
    model: typeof base.model === 'string' ? base.model : null,
    cwd: typeof base.cwd === 'string' ? base.cwd : null,
  };
}

class StateStore {
  constructor(file, { logger, saveDelayMs = 250, now = Date.now } = {}) {
    this.file = file;
    this.logger = logger;
    this.saveDelayMs = saveDelayMs;
    this.now = now;
    this.data = { version: 1, chats: {} };
    this._timer = null;
    this._dirty = false;
    this._saving = null;
  }

  load() {
    try {
      const raw = fs.readFileSync(this.file, 'utf8');
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') throw new Error('state is not an object');
      this.data = {
        version: 1,
        ...parsed,
        chats:
          parsed.chats && typeof parsed.chats === 'object' && !Array.isArray(parsed.chats)
            ? parsed.chats
            : {},
      };
      for (const [chatId, chat] of Object.entries(this.data.chats)) {
        this.data.chats[chatId] = normalizeChat(chat);
      }
      this.logger?.debug(`state loaded from ${this.file}`);
    } catch (err) {
      if (err.code !== 'ENOENT') {
        this.logger?.warn(`cannot read state file ${this.file}: ${err.message}; starting fresh`);
      } else {
        this.logger?.debug(`state file ${this.file} does not exist yet`);
      }
      this.data = { version: 1, chats: {} };
    }
    return this;
  }

  getChat(chatId) {
    if (!this.data.chats[chatId]) {
      this.data.chats[chatId] = emptyChat();
      this.scheduleSave();
    } else {
      this.data.chats[chatId] = normalizeChat(this.data.chats[chatId]);
    }
    return this.data.chats[chatId];
  }

  peekChat(chatId) {
    return this.data.chats[chatId] || null;
  }

  updateChat(chatId, updater) {
    const chat = this.getChat(chatId);
    const result = updater(chat);
    chat.updatedAt = this.now();
    this.scheduleSave();
    return result === undefined ? chat : result;
  }

  deleteChat(chatId) {
    if (!this.data.chats[chatId]) return false;
    delete this.data.chats[chatId];
    this.scheduleSave();
    return true;
  }

  scheduleSave() {
    this._dirty = true;
    if (this._timer) return;
    this._timer = setTimeout(() => {
      this._timer = null;
      this.saveNow();
    }, this.saveDelayMs);
    this._timer.unref?.();
  }

  saveNow() {
    if (!this._dirty && fs.existsSync(this.file)) return true;
    this._dirty = false;
    const dir = path.dirname(this.file);
    fs.mkdirSync(dir, { recursive: true });
    const temp = `${this.file}.${process.pid}.tmp`;
    try {
      fs.writeFileSync(temp, `${JSON.stringify(this.data, null, 2)}\n`, { mode: 0o600 });
      fs.renameSync(temp, this.file);
      return true;
    } catch (err) {
      this.logger?.error(`cannot write state file ${this.file}: ${err.message}`);
      try {
        fs.unlinkSync(temp);
      } catch {
        // ignore
      }
      return false;
    }
  }

  close() {
    if (this._timer) {
      clearTimeout(this._timer);
      this._timer = null;
    }
    return this.saveNow();
  }
}

module.exports = { StateStore, emptyChat, normalizeChat };
