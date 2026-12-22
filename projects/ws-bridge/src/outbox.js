'use strict';

const crypto = require('node:crypto');

/**
 * Echo suppression for messages the bridge itself sends.
 *
 * WhatsApp Web emits message_create for our own outgoing messages too. We
 * record the message id returned by sendMessage(), and while it is not known
 * yet (the event may race the API response) also count the exact text hash.
 * The debounce delay gives the id time to arrive, so the id path is normally
 * the one that matches.
 */
class Outbox {
  constructor({ ttlMs = 120_000, now = Date.now } = {}) {
    this.ttlMs = ttlMs;
    this.now = now;
    this.byId = new Map(); // id -> { expires, hash }
    this.byHash = new Map(); // hash -> { count, expires }
  }

  _hash(chatId, text) {
    return crypto.createHash('sha1').update(`${chatId}\0${text}`).digest('hex');
  }

  _prune() {
    const now = this.now();
    for (const [id, entry] of this.byId) {
      if (entry.expires <= now) this.byId.delete(id);
    }
    for (const [hash, entry] of this.byHash) {
      if (entry.expires <= now) this.byHash.delete(hash);
    }
  }

  _addHash(chatId, text) {
    const hash = this._hash(chatId, text);
    const existing = this.byHash.get(hash);
    if (existing) {
      existing.count += 1;
      existing.expires = this.now() + this.ttlMs;
    } else {
      this.byHash.set(hash, { count: 1, expires: this.now() + this.ttlMs });
    }
    return hash;
  }

  _consumeHash(hash) {
    const entry = this.byHash.get(hash);
    if (!entry || entry.count <= 0) return false;
    entry.count -= 1;
    if (entry.count <= 0) this.byHash.delete(hash);
    return true;
  }

  /** Call immediately before sendMessage(). */
  expect(chatId, text) {
    this._prune();
    return this._addHash(chatId, text);
  }

  /** Call after sendMessage() resolves with the returned Message. */
  record(chatId, text, messageId) {
    this._prune();
    const hash = this._hash(chatId, text);
    if (!this.byHash.has(hash)) this._addHash(chatId, text);
    if (messageId) {
      this.byId.set(messageId, { expires: this.now() + this.ttlMs, hash });
    }
  }

  /** Call when sendMessage() fails so a later identical user text is not lost. */
  cancel(chatId, text) {
    this._consumeHash(this._hash(chatId, text));
  }

  hasId(messageId) {
    if (!messageId) return false;
    this._prune();
    return this.byId.has(messageId);
  }

  /**
   * Match a message against the outbox. Prefers the id, then falls back to the
   * exact text. Consumes the matching entry.
   */
  match(chatId, text, messageId) {
    this._prune();
    if (messageId && this.byId.has(messageId)) {
      const entry = this.byId.get(messageId);
      this.byId.delete(messageId);
      if (entry.hash) this._consumeHash(entry.hash);
      return true;
    }
    return this._consumeHash(this._hash(chatId, text));
  }

  size() {
    this._prune();
    return this.byId.size + this.byHash.size;
  }
}

module.exports = { Outbox };
