'use strict';

const ANSI_RE = /\u001b\[[0-?]*[ -/]*[@-~]/g;

function stripAnsi(text) {
  return String(text ?? '').replace(ANSI_RE, '');
}

function isHighSurrogate(code) {
  return code >= 0xd800 && code <= 0xdbff;
}

function isLowSurrogate(code) {
  return code >= 0xdc00 && code <= 0xdfff;
}

/**
 * Split text into WhatsApp-sized chunks. Prefers paragraph, then line, then
 * word boundaries and never cuts a surrogate pair in half.
 */
function chunkText(input, maxChars = 3500) {
  const max = Math.max(16, Number(maxChars) || 3500);
  let text = String(input ?? '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').trimEnd();
  if (!text.trim()) return [];
  if (text.length <= max) return [text];

  const chunks = [];
  while (text.length > max) {
    let cut = text.lastIndexOf('\n\n', max);
    if (cut < Math.floor(max * 0.5)) cut = text.lastIndexOf('\n', max);
    if (cut < Math.floor(max * 0.5)) cut = text.lastIndexOf(' ', max);
    if (cut <= 0) cut = max;
    if (cut < text.length && isLowSurrogate(text.charCodeAt(cut))) cut -= 1;
    if (cut <= 0) cut = Math.min(max, text.length);

    let chunk = text.slice(0, cut).trimEnd();
    if (!chunk) {
      cut = Math.min(max, text.length);
      chunk = text.slice(0, cut);
    }
    chunks.push(chunk);
    text = text.slice(cut).replace(/^\n+/, '');
  }
  if (text) chunks.push(text);
  return chunks;
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function convertMarkdownSegment(text) {
  let out = text;

  // Links: [label](url) -> label (url)
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '$1 ($2)');

  // Headings -> bold line
  out = out.replace(/^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$/gm, '*$1*');

  // Bold / strike-through. Keep single asterisks alone: WhatsApp uses them.
  out = out.replace(/\*\*([^*\n][\s\S]*?)\*\*/g, '*$1*');
  out = out.replace(/~~([^~\n][\s\S]*?)~~/g, '~$1~');

  // Markdown bullets. Do not touch lines that are part of a table.
  out = out.replace(/^([ \t]*)[-*+][ \t]+(?=\S)/gm, '$1• ');

  // Horizontal rules
  out = out.replace(/^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/gm, '────────');

  // HTML-ish noise that agents sometimes print.
  out = out.replace(/<br\s*\/?>/gi, '\n');

  return out;
}

/**
 * Conservative Markdown -> WhatsApp formatting. Fenced code blocks are left
 * untouched so code survives intact.
 */
function toWhatsAppMarkdown(input) {
  const text = stripAnsi(input).replace(/\r\n/g, '\n');
  const parts = text.split(/(```[\s\S]*?```)/g);
  const converted = parts.map((part) => (part.startsWith('```') ? part : convertMarkdownSegment(part)));
  return converted.join('').replace(/\n{4,}/g, '\n\n\n');
}

function oneLine(text, max = 160) {
  const value = stripAnsi(text).replace(/\s+/g, ' ').trim();
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function tailLines(text, count = 8, maxLine = 400) {
  const lines = stripAnsi(text).trimEnd().split(/\r?\n/);
  return lines
    .slice(-count)
    .map((line) => (line.length > maxLine ? `${line.slice(0, maxLine - 1)}…` : line))
    .join('\n');
}

function formatDuration(ms) {
  const total = Math.max(0, Math.round(Number(ms) || 0));
  const seconds = Math.floor(total / 1000);
  if (seconds < 60) return `${(total / 1000).toFixed(total < 10_000 ? 1 : 0)}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${seconds % 60}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

function briefValue(value, max = 80) {
  if (value === undefined || value === null) return '';
  if (typeof value === 'string') return oneLine(value, max);
  try {
    return oneLine(JSON.stringify(value), max);
  } catch {
    return '';
  }
}

module.exports = {
  briefValue,
  chunkText,
  escapeRegExp,
  formatBytes,
  formatDuration,
  oneLine,
  stripAnsi,
  tailLines,
  toWhatsAppMarkdown,
};
