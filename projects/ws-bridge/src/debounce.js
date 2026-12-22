'use strict';

/**
 * Per-chat debouncer used to fold a burst of "note to self" messages into one
 * job. Quiet time is reset by every new message; the max timer is not, so a
 * constant stream of messages still starts working after batchMaxMs.
 */
class ChatBatcher {
  constructor({
    quietMs = 4000,
    maxWaitMs = 30_000,
    maxItems = 20,
    onFlush,
    logger,
    now = Date.now,
    setTimer = setTimeout,
    clearTimer = clearTimeout,
  } = {}) {
    this.quietMs = quietMs;
    this.maxWaitMs = Math.max(maxWaitMs, quietMs);
    this.maxItems = maxItems;
    this.onFlush = onFlush;
    this.logger = logger;
    this.now = now;
    this.setTimer = setTimer;
    this.clearTimer = clearTimer;
    this.buffers = new Map();
  }

  push(chatId, item) {
    let buffer = this.buffers.get(chatId);
    if (!buffer) {
      buffer = {
        items: [],
        firstAt: this.now(),
        quietTimer: null,
        maxTimer: null,
      };
      this.buffers.set(chatId, buffer);
    }

    buffer.items.push(item);

    if (buffer.quietTimer) this.clearTimer(buffer.quietTimer);
    buffer.quietTimer = this.setTimer(() => this.flush(chatId), this.quietMs);
    buffer.quietTimer?.unref?.();

    if (!buffer.maxTimer) {
      const remaining = Math.max(0, this.maxWaitMs - (this.now() - buffer.firstAt));
      buffer.maxTimer = this.setTimer(() => this.flush(chatId), remaining);
      buffer.maxTimer?.unref?.();
    }

    if (buffer.items.length >= this.maxItems) {
      this.flush(chatId);
    }
    return buffer.items.length;
  }

  pending(chatId) {
    const buffer = this.buffers.get(chatId);
    return buffer ? buffer.items.length : 0;
  }

  flush(chatId) {
    const buffer = this.buffers.get(chatId);
    if (!buffer) return;
    this.buffers.delete(chatId);
    if (buffer.quietTimer) this.clearTimer(buffer.quietTimer);
    if (buffer.maxTimer) this.clearTimer(buffer.maxTimer);
    if (!buffer.items.length) return;
    try {
      const result = this.onFlush?.(chatId, buffer.items);
      if (result && typeof result.catch === 'function') {
        result.catch((err) => this.logger?.error(`batch flush failed: ${err.message}`));
      }
    } catch (err) {
      this.logger?.error(`batch flush failed: ${err.message}`);
    }
  }

  discard(chatId) {
    const buffer = this.buffers.get(chatId);
    if (!buffer) return 0;
    this.buffers.delete(chatId);
    if (buffer.quietTimer) this.clearTimer(buffer.quietTimer);
    if (buffer.maxTimer) this.clearTimer(buffer.maxTimer);
    return buffer.items.length;
  }

  stop() {
    for (const chatId of [...this.buffers.keys()]) this.discard(chatId);
  }
}

module.exports = { ChatBatcher };
