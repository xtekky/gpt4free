'use strict';

/**
 * Small shell-like argument helpers. The bridge never goes through a shell,
 * so this only has to deal with quoting and escaping for command text typed
 * by the user.
 */

class UsageError extends Error {
  constructor(message) {
    super(message);
    this.name = 'UsageError';
  }
}

function tokenize(input) {
  const text = String(input ?? '');
  const tokens = [];
  let i = 0;
  while (i < text.length) {
    while (i < text.length && /\s/.test(text[i])) i += 1;
    if (i >= text.length) break;
    const start = i;
    let value = '';
    let quoted = false;
    let closed = false;
    while (i < text.length) {
      const ch = text[i];
      if (/\s/.test(ch)) break;
      if (ch === '"' || ch === "'") {
        quoted = true;
        const quote = ch;
        i += 1;
        closed = false;
        while (i < text.length) {
          const inner = text[i];
          if (inner === '\\' && quote === '"' && i + 1 < text.length) {
            const next = text[i + 1];
            if (next === 'n') value += '\n';
            else if (next === 't') value += '\t';
            else if (next === '"' || next === '\\' || next === '$' || next === '`') value += next;
            else value += `\\${next}`;
            i += 2;
            continue;
          }
          if (inner === quote) {
            i += 1;
            closed = true;
            break;
          }
          value += inner;
          i += 1;
        }
        if (!closed) throw new UsageError(`unterminated ${quote === '"' ? 'double' : 'single'} quote`);
        continue;
      }
      if (ch === '\\' && i + 1 < text.length) {
        value += text[i + 1];
        i += 2;
        continue;
      }
      value += ch;
      i += 1;
    }
    tokens.push({ value, start, end: i, quoted });
  }
  return tokens;
}

function splitArgs(input) {
  return tokenize(input).map((token) => token.value);
}

/**
 * Parse options that must appear before the prompt. Unlike splitArgs, the
 * prompt keeps its original whitespace and newlines.
 *
 * spec example:
 *   { '--model': { key: 'model', value: true }, '-m': { key: 'model', value: true } }
 *   { '--new': { key: 'new', bool: true } }
 */
function parseLeadingOptions(input, spec, { stopAtUnknown = false } = {}) {
  const text = String(input ?? '');
  const tokens = tokenize(text);
  const flags = {};
  let restStart = text.length;
  let i = 0;

  const setValue = (name, value) => {
    const def = spec[name];
    if (!def) return false;
    if (def.repeat) {
      if (!Array.isArray(flags[def.key])) flags[def.key] = [];
      flags[def.key].push(value);
    } else {
      flags[def.key] = value;
    }
    return true;
  };

  while (i < tokens.length) {
    const token = tokens[i];
    if (token.value === '--') {
      restStart = i + 1 < tokens.length ? tokens[i + 1].start : text.length;
      break;
    }
    if (!token.value.startsWith('-') || token.value === '-') {
      restStart = token.start;
      break;
    }

    let name = token.value;
    let inline;
    const eq = name.indexOf('=');
    if (eq > 0) {
      inline = name.slice(eq + 1);
      name = name.slice(0, eq);
    }

    let def = spec[name];
    if (!def && /^--[^=]+$/.test(token.value) && spec[`${token.value}=`]) {
      def = spec[`${token.value}=`];
    }
    if (!def) {
      if (stopAtUnknown) {
        restStart = token.start;
        break;
      }
      throw new UsageError(`unknown option ${name}`);
    }

    if (def.bool) {
      if (inline !== undefined) throw new UsageError(`${name} does not take a value`);
      flags[def.key] = true;
      i += 1;
      continue;
    }

    let value = inline;
    if (value === undefined) {
      const next = tokens[i + 1];
      if (!next) throw new UsageError(`${name} needs a value`);
      value = next.value;
      i += 2;
    } else {
      i += 1;
    }
    if (!setValue(name, value)) throw new UsageError(`unknown option ${name}`);
  }

  return {
    flags,
    prompt: text.slice(restStart).replace(/^\s*\n/, '').trim(),
  };
}

function takeOption(args, names, { value = true } = {}) {
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    const match = names.find((name) => arg === name || (value && arg.startsWith(`${name}=`)));
    if (!match) continue;
    if (!value) return { found: true, value: true, rest: [...args.slice(0, i), ...args.slice(i + 1)] };
    if (arg.includes('=')) return { found: true, value: arg.slice(arg.indexOf('=') + 1), rest: [...args.slice(0, i), ...args.slice(i + 1)] };
    if (i + 1 >= args.length) throw new UsageError(`${arg} needs a value`);
    return { found: true, value: args[i + 1], rest: [...args.slice(0, i), ...args.slice(i + 2)] };
  }
  return { found: false, value: undefined, rest: args };
}

module.exports = {
  UsageError,
  parseLeadingOptions,
  splitArgs,
  takeOption,
  tokenize,
};
