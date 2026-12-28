/**
 * g4f extension — colors for log lines: the program's own (ANSI escapes), or
 * by what stands in the line. Both return [{text, className}].
 */

const NAMES = ["dim", "red", "green", "yellow", "blue", "magenta", "cyan", "white"];

function parseAnsi(line) {
  const parts = [];
  let color = "", bold = false, last = 0;
  const push = (text) => {
    if (text) parts.push({ text, className: [color && `c-${color}`, bold && "bold"].filter(Boolean).join(" ") });
  };
  for (const match of line.matchAll(/\x1b\[([\d;]*)([A-Za-z])/g)) {
    push(line.slice(last, match.index));
    last = match.index + match[0].length;
    if (match[2] !== "m") continue; // cursor movement
    const codes = match[1].split(";").map(Number);
    for (let i = 0; i < codes.length; i++) {
      const code = codes[i];
      if (code === 0) { color = ""; bold = false; }
      else if (code === 1) bold = true;
      else if (code === 22) bold = false;
      else if (code === 39) color = "";
      else if (code === 38 || code === 48) i += codes[i + 1] === 5 ? 2 : 4; // 256 and RGB colors
      else if (code >= 30 && code <= 37) color = NAMES[code - 30];
      else if (code >= 90 && code <= 97) color = NAMES[code - 90];
    }
  }
  push(line.slice(last));
  return parts;
}

const RULES = [
  [/\b(?:ERROR|CRITICAL|FATAL)\b|\b[A-Z]\w*(?:Error|Exception)\b|\bfailed\b/, "red bold"],
  [/\bWARN(?:ING)?\b|\baborted\b/, "yellow bold"],
  [/\bINFO\b/, "green bold"],
  [/\bDEBUG\b/, "dim"],
  [/\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b/, "magenta"],
  [/https?:\/\/[^\s"')]+|(?<=\s)\/[\w./:-]+/, "cyan"],
  [/(?<=\s)[23]\d\d(?=\s|$)/, "green"],
  [/(?<=\s)4\d\d(?=\s|$)/, "yellow"],
  [/(?<=\s)5\d\d(?=\s|$)/, "red"],
  [/\(\d+ ms\)/, "dim"],
  [/"[^"]*"|'[^']*'/, "yellow"],
];
const ANY = new RegExp(RULES.map(([rule]) => `(${rule.source})`).join("|"), "g");

function highlight(line) {
  const parts = [];
  let last = 0;
  for (const match of line.matchAll(ANY)) {
    if (match.index > last) parts.push({ text: line.slice(last, match.index), className: "" });
    const [color, bold = ""] = RULES[match.slice(1).findIndex((group) => group !== undefined)][1].split(" ");
    parts.push({ text: match[0], className: `c-${color}${bold && " bold"}` });
    last = match.index + match[0].length;
  }
  if (last < line.length) parts.push({ text: line.slice(last), className: "" });
  return parts;
}

export function colorize(line) {
  return line.includes("\x1b[") ? parseAnsi(line) : highlight(line);
}

export function stripAnsi(line) {
  return line.replace(/\x1b\[[\d;]*[A-Za-z]/g, "");
}

/** "error", "warning" or "" */
export function severity({ kind, text }) {
  if (kind === "error" || /\b(?:ERROR|CRITICAL|FATAL)\b|^\s*Traceback\b|^\s*[A-Z]\w*(?:Error|Exception)\b/.test(text)) return "error";
  if (/\bWARN(?:ING)?\b/.test(text) || (kind === "request" && /\s[45]\d\d \(\d+ ms\)$/.test(text))) return "warning";
  return "";
}
