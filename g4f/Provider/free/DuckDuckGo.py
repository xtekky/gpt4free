from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import mimetypes
import re
import shutil
import threading
import time
import uuid
from typing import Any, Optional, AsyncIterator

# Optional dependency: Any so the None fallback type-checks; _Client
# refuses to run without curl_cffi.
sync_requests: Any = None
AsyncSession: Any = None
try:
    from curl_cffi import requests as _sync_requests
    from curl_cffi.requests import AsyncSession as _AsyncSession

    sync_requests = _sync_requests
    AsyncSession = _AsyncSession
    has_curl_cffi = True
except ImportError:
    has_curl_cffi = False

from ...providers.retry_after import parse_retry_after
from ...errors import RateLimitError
from ...typing import AsyncResult, MediaListType, Messages
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ...providers.response import FinishReason, ImageResponse, Sources
from ...tools.media import merge_media
from ...image import to_bytes

BASE = "https://duck.ai"
STATUS_URL = BASE + "/duckchat/v1/status"
CHAT_URL = BASE + "/duckchat/v1/chat"
MODELS_URL = BASE + "/duckchat/v1/models"

USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
)
_IMPERSONATE = "chrome131_android"
_SEC_CH_UA = '"Chromium";v="131", "Google Chrome";v="131", "Not_A Brand";v="24"'

_SOLVER_PROFILE = {
    "platform": "Linux armv8l", "screenW": 390, "screenH": 844,
    "innerW": 390, "innerH": 844, "dpr": 2.625, "touch": 5, "hw": 8, "mem": 4,
}

# Fallback RSA public key for the durableStream body field, used only when
# the cryptography package cannot generate a fresh per-session key.
PUBLIC_KEY = {'alg': 'RSA-OAEP-256', 'e': 'AQAB', 'ext': True, 'key_ops': ['encrypt'], 'kty': 'RSA', 'n': 'tjrgJOnNBEYMGWk-Kn_geFd1EPfqz3yu3ytjEEeD9ee4U7iRZGDVFYW__kijKnoPF9rLSP3k5VhQ9L4GdRaXFR6C0ihsccsMoUzNLIjSwbAKb3WvlCBTpIWhAl6K5lWN3ZqUozqh0QFb1e2GDNTjcnudVnIFUBQdJkYteHRbJM4RLSxa-EOA6GUiH0keoQfSFJnV0SJEOuR8_eXlVzwSh6OrMakUpxCQT27T9ApLU3p8W112kh5EsGXajNuT5M5ka8lDfoiOrCeS8N8shsWhpsHSBqDz1XAcpYXitxcVVEvTiWfmczkY4HVqUg6iEIblu9EC9iP0_ZEkImvjr-Vg-w', 'use': 'enc'}

_JS_ENV = '\nfunction __nativeFn(name, impl) {\n  const f = impl || function () {};\n  try { Object.defineProperty(f, \'name\', { value: name }); } catch (e) {}\n  f.toString = () => \'function \' + name + \'() { [native code] }\';\n  return f;\n}\nfunction __setGlobal(name, value) {\n  try { Object.defineProperty(globalThis, name, { value, writable: true, configurable: true }); }\n  catch (e) { globalThis[name] = value; }\n}\nconst __VOID = new Set([\'br\', \'img\', \'hr\', \'meta\', \'input\', \'link\']);\nconst __BLOCK = new Set([\n  \'address\', \'article\', \'aside\', \'blockquote\', \'div\', \'dl\', \'fieldset\',\n  \'figure\', \'footer\', \'form\', \'h1\', \'h2\', \'h3\', \'h4\', \'h5\', \'h6\', \'header\',\n  \'hr\', \'li\', \'main\', \'nav\', \'ol\', \'p\', \'pre\', \'section\', \'table\', \'ul\',\n]);\nfunction __parse(html) {\n  const root = { tag: \'#root\', kids: [] };\n  const stack = [root];\n  const closeOpen = (tag) => {\n    for (let k = stack.length - 1; k > 0; k--) {\n      if (stack[k].tag === tag) { stack.length = k; return true; }\n    }\n    return false;\n  };\n  let i = 0;\n  while (i < html.length) {\n    if (html[i] === \'<\') {\n      const end = html.indexOf(\'>\', i);\n      if (end === -1) break;\n      if (html[i + 1] === \'/\') {\n        const tag = html.slice(i + 2, end).trim().toLowerCase();\n        if (tag === \'br\') {\n          stack[stack.length - 1].kids.push({ tag: \'br\', kids: [] });\n        } else if (!closeOpen(tag) && tag === \'p\') {\n          stack[stack.length - 1].kids.push({ tag: \'p\', kids: [] });\n        }\n      } else {\n        const src = html.slice(i + 1, end);\n        const tag = (src.trim().split(/\\s+/)[0] || \'\').toLowerCase().replace(/\\/$/, \'\');\n        if (tag) {\n          if (__BLOCK.has(tag)) closeOpen(\'p\');\n          if (tag === \'li\') closeOpen(\'li\');\n          const el = { tag, kids: [] };\n          stack[stack.length - 1].kids.push(el);\n          if (!__VOID.has(tag) && !/\\/\\s*$/.test(src)) stack.push(el);\n        }\n      }\n      i = end + 1;\n    } else {\n      const next = html.indexOf(\'<\', i);\n      const text = html.slice(i, next === -1 ? html.length : next);\n      if (text) stack[stack.length - 1].kids.push({ text });\n      i = next === -1 ? html.length : next;\n    }\n  }\n  return root;\n}\nfunction __serialize(nodes) {\n  let out = \'\';\n  for (const nd of nodes) {\n    if (nd.text !== undefined) { out += nd.text; continue; }\n    if (__VOID.has(nd.tag)) { out += \'<\' + nd.tag + \'>\'; continue; }\n    out += \'<\' + nd.tag + \'>\' + __serialize(nd.kids || []) + \'</\' + nd.tag + \'>\';\n  }\n  return out;\n}\nfunction __textOf(nodes) {\n  let out = \'\';\n  for (const nd of nodes) {\n    if (nd.text !== undefined) out += nd.text;\n    else out += __textOf(nd.kids || []);\n  }\n  return out;\n}\nclass __Element {}\nclass __HTMLElement extends __Element {}\nclass __HTMLDivElement extends __HTMLElement {}\nclass __HTMLIFrameElement extends __HTMLElement {}\nfunction __NodeList(items) {\n  const vals = items || [];\n  for (let i = 0; i < vals.length; i++) this[i] = vals[i];\n  this.length = vals.length;\n}\n__NodeList.prototype.item = function (i) { return this[i] || null; };\nObject.defineProperty(__NodeList, \'name\', { value: \'NodeList\' });\n__NodeList.prototype.forEach = function (fn) { for (let i = 0; i < this.length; i++) fn(this[i], i, this); };\nfunction __descendants(el) {\n  const out = [];\n  const walk = (kids) => {\n    for (const k of kids || []) {\n      if (k && (k.tag || k.tagName)) {\n        out.push(k);\n        walk(k.kids || k._kids);\n      }\n    }\n  };\n  walk(el._kids);\n  return out;\n}\nfunction __queryAll(el, sel) {\n  const all = __descendants(el);\n  const s = String(sel || \'*\').trim();\n  if (s === \'*\') return all;\n  const tag = s.toLowerCase();\n  return all.filter(\n    (k) => (k.tag || String(k.tagName || \'\').toLowerCase()) === tag\n  );\n}\nfunction __makeEl(tag) {\n  const t = String(tag || \'div\').toLowerCase();\n  const el = t === \'iframe\' ? new __HTMLIFrameElement() : t === \'div\' ? new __HTMLDivElement() : new __HTMLElement();\n  el.tagName = t.toUpperCase();\n  el.nodeName = el.tagName;\n  el.nodeType = 1;\n  el._kids = [];\n  el.style = {\n    cssText: \'\',\n    display: \'inline-block\',\n    getPropertyValue: __nativeFn(\'getPropertyValue\', (p) => String(p).toLowerCase() === \'display\' ? \'inline-block\' : \'\'),\n  };\n  el.offsetWidth = 24; el.offsetHeight = 24;\n  el.scrollHeight = 24; el.scrollWidth = 24;\n  el.clientWidth = 24; el.clientHeight = 24;\n  Object.defineProperty(el, \'innerHTML\', {\n    get() { return __serialize(el._kids); },\n    set(v) { el._kids = __parse(String(v)).kids; },\n    configurable: true,\n  });\n  Object.defineProperty(el, \'textContent\', {\n    get() { return __textOf(el._kids); },\n    set(v) { el._kids = [{ text: String(v) }]; },\n    configurable: true,\n  });\n  Object.defineProperty(el, \'children\', {\n    get() {\n      const kids = el._kids.filter((k) => k && k.tag);\n      return { length: kids.length, item(i) { return kids[i] || null; } };\n    },\n    configurable: true,\n  });\n  el.getBoundingClientRect = __nativeFn(\'getBoundingClientRect\', () => ({ width: 24, height: 24, top: 0, left: 0, right: 24, bottom: 24, x: 0, y: 0 }));\n  el.querySelector = __nativeFn(\'querySelector\', (sel) => __queryAll(el, sel)[0] || null);\n  el.querySelectorAll = __nativeFn(\'querySelectorAll\', (sel) => new __NodeList(__queryAll(el, sel)));\n  el._attrs = {};\n  el.getAttribute = __nativeFn(\'getAttribute\', (n) => {\n    const k = String(n).toLowerCase();\n    return k in el._attrs ? el._attrs[k] : null;\n  });\n  el.setAttribute = __nativeFn(\'setAttribute\', (n, v) => {\n    el._attrs[String(n).toLowerCase()] = String(v);\n  });\n  el.appendChild = __nativeFn(\'appendChild\', (c) => { el._kids.push(c); return c; });\n  el.removeChild = __nativeFn(\'removeChild\', (c) => {\n    const i = el._kids.indexOf(c);\n    if (i >= 0) el._kids.splice(i, 1);\n    return c;\n  });\n  if (t === \'iframe\') {\n    const WindowFn = __nativeFn(\'Window\', function Window() {});\n    const cw = { Window: WindowFn, Proxy: Proxy, document: { body: {} } };\n    cw.self = cw;\n    cw.window = cw;\n    cw.top = cw;\n    cw.parent = cw;\n    Object.defineProperty(cw, \'navigator\', {\n      get() { return globalThis.navigator; },\n    });\n    Object.defineProperty(el, \'srcdoc\', {\n      get() { return el._srcdoc || \'\'; },\n      set(v) { el._srcdoc = String(v); },\n    });\n    Object.defineProperty(el, \'contentWindow\', {\n      get() { return cw; },\n    });\n  }\n  return el;\n}\nconst __B64 = \'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\';\nfunction __atob(s) {\n  s = String(s).replace(/[\\s=]+$/, \'\');\n  let out = \'\';\n  let bits = 0, val = 0;\n  for (const ch of s) {\n    const idx = __B64.indexOf(ch);\n    if (idx === -1) continue;\n    val = (val << 6) | idx; bits += 6;\n    if (bits >= 8) { bits -= 8; out += String.fromCharCode((val >> bits) & 0xff); }\n  }\n  return out;\n}\nfunction __btoa(s) {\n  let out = \'\';\n  for (let i = 0; i < s.length; i += 3) {\n    const a = s.charCodeAt(i), b = i + 1 < s.length ? s.charCodeAt(i + 1) : 0, c = i + 2 < s.length ? s.charCodeAt(i + 2) : 0;\n    out += __B64[a >> 2] + __B64[((a & 3) << 4) | (b >> 4)] + (i + 1 < s.length ? __B64[((b & 15) << 2) | (c >> 6)] : \'=\') + (i + 2 < s.length ? __B64[c & 63] : \'=\');\n  }\n  return out;\n}\nasync function solveChallenge(rawJs, ua, profile) {\n  const P = Object.assign({\n    platform: \'Linux armv8l\', screenW: 390, screenH: 844,\n    innerW: 390, innerH: 844, dpr: 2.625, touch: 5, hw: 8, mem: 4,\n    feTag: \'\', feSha: \'\',\n    csp: "default-src \'none\'; script-src \'unsafe-inline\';",\n    sandbox: \'allow-scripts allow-same-origin\',\n  }, typeof profile === \'string\' ? JSON.parse(profile) : (profile || {}));\n  const bodyKids = [];\n  const jsaDoc = {\n    body: {},\n    querySelector: __nativeFn(\'querySelector\', (sel) => {\n      if (String(sel).includes(\'Content-Security-Policy\')) {\n        return {\n          getAttribute: __nativeFn(\'getAttribute\', (n) =>\n            n === \'content\' ? P.csp : null),\n        };\n      }\n      return null;\n    }),\n    querySelectorAll: __nativeFn(\'querySelectorAll\', () => new __NodeList([])),\n  };\n  let jsaEl = null;\n  const documentObj = {\n    body: {\n      children: bodyKids,\n      appendChild: __nativeFn(\'appendChild\', (el) => { bodyKids.push(el); return el; }),\n      removeChild: __nativeFn(\'removeChild\', (el) => {\n        const i = bodyKids.indexOf(el);\n        if (i >= 0) bodyKids.splice(i, 1);\n        return el;\n      }),\n    },\n    documentElement: { clientWidth: P.innerW, clientHeight: P.innerH },\n    createElement: __nativeFn(\'createElement\', (tag) => __makeEl(tag)),\n    querySelector: __nativeFn(\'querySelector\', (sel) => {\n      if (sel === \'#jsa\') {\n        if (!jsaEl) {\n          jsaEl = __makeEl(\'iframe\');\n          Object.defineProperty(jsaEl, \'contentDocument\', { get() { return jsaDoc; } });\n          if (typeof jsaEl.setAttribute === \'function\') {\n            jsaEl.setAttribute(\'sandbox\', P.sandbox);\n          }\n        }\n        return jsaEl;\n      }\n      return null;\n    }),\n    querySelectorAll: __nativeFn(\'querySelectorAll\', () => new __NodeList([])),\n  };\n  const gcs = __nativeFn(\'getComputedStyle\', () => ({\n    getPropertyValue: __nativeFn(\'getPropertyValue\', (p) => String(p).toLowerCase() === \'display\' ? \'inline-block\' : \'\'),\n  }));\n  const windowObj = {\n    document: documentObj,\n    getComputedStyle: gcs,\n    parseInt, parseFloat, Error, Math, Array, Object, String, Number, JSON, Promise, Symbol,\n    isFinite, isNaN, decodeURIComponent, encodeURIComponent,\n    innerWidth: P.innerW, innerHeight: P.innerH, outerWidth: P.screenW, outerHeight: P.screenH,\n    devicePixelRatio: P.dpr,\n    length: 1,\n    history: { length: 2, state: null, scrollRestoration: \'auto\' },\n    screen: { width: P.screenW, height: P.screenH, availWidth: P.screenW, availHeight: P.screenH, colorDepth: 24, pixelDepth: 24 },\n  };\n  Object.defineProperty(windowObj, Symbol.toStringTag, { get: () => \'Window\' });\n  windowObj.top = windowObj; windowObj.self = windowObj;\n  windowObj.window = windowObj; windowObj.parent = windowObj;\n  windowObj.Window = __nativeFn(\'Window\', function Window() {});\n  const navObj = {\n    userAgent: ua,\n    webdriver: false,\n    language: \'en-US\',\n    languages: [\'en-US\', \'en\'],\n    platform: P.platform,\n    vendor: \'Google Inc.\',\n    hardwareConcurrency: P.hw,\n    maxTouchPoints: P.touch,\n    cookieEnabled: true,\n    deviceMemory: P.mem,\n    plugins: { length: 5 },\n    mimeTypes: { length: 2 },\n  };\n  windowObj.navigator = navObj;\n  __setGlobal(\'document\', documentObj);\n  __setGlobal(\'window\', windowObj);\n  __setGlobal(\'self\', windowObj);\n  __setGlobal(\'top\', windowObj);\n  __setGlobal(\'parent\', windowObj);\n  __setGlobal(\'getComputedStyle\', gcs);\n  __setGlobal(\'Element\', __Element);\n  __setGlobal(\'HTMLElement\', __HTMLElement);\n  __setGlobal(\'HTMLDivElement\', __HTMLDivElement);\n  __setGlobal(\'HTMLIFrameElement\', __HTMLIFrameElement);\n  __setGlobal(\'NodeList\', __NodeList);\n  __setGlobal(\'atob\', __atob);\n  __setGlobal(\'btoa\', __btoa);\n  __setGlobal(\'navigator\', navObj);\n  if (P.feTag) {\n    __setGlobal(\'__DDG_BE_VERSION__\', P.feTag);\n    windowObj.__DDG_BE_VERSION__ = P.feTag;\n  }\n  if (P.feSha) {\n    __setGlobal(\'__DDG_FE_CHAT_HASH__\', P.feSha);\n    windowObj.__DDG_FE_CHAT_HASH__ = P.feSha;\n  }\n  for (const k of Object.keys(windowObj)) {\n    try { globalThis[k] = windowObj[k]; } catch (e) {}\n  }\n  try {\n    Object.defineProperty(globalThis, Symbol.toStringTag, { value: \'Window\', configurable: true });\n  } catch (e) {}\n  globalThis.window = globalThis;\n  globalThis.self = globalThis;\n  globalThis.top = globalThis;\n  globalThis.parent = globalThis;\n  globalThis.document = documentObj;\n  globalThis.navigator = navObj;\n  __setGlobal(\'window\', globalThis);\n  __setGlobal(\'self\', globalThis);\n  __setGlobal(\'top\', globalThis);\n  __setGlobal(\'parent\', globalThis);\n  const result = await eval(rawJs);\n  if (!result || !Array.isArray(result.client_hashes)) throw new Error(\'challenge returned invalid payload\');\n  return result;\n}\n'

_DEFAULT_BUNDLE = "entry.duckai.667361b212739f446cbe.js"
_STACK = 'Error\nat l (https://duck.ai/dist/duckai-dist/{bundle}:2:2394244)\nat async https://duck.ai/dist/duckai-dist/{bundle}:2:2028261'

_RETRY_STATUSES = (401, 403, 418, 429, 500, 502, 503, 504)

_HEADER_ORDER = [
    "x-fe-version", "x-fe-signals", "sec-ch-ua-platform", "Referer",
    "x-duckai-response-id", "sec-ch-ua", "x-ddg-journey-id", "x-vqd-hash-1",
    "sec-ch-ua-mobile", "x-duckai-continuation", "x-duckai-tool-approval",
    "x-duckai-consent-purposes", "User-Agent", "Accept", "Content-Type", "x-vqd-4",
]

_solver_lock = threading.Lock()
_solver_ready = False


async def _solve_with_node(node: str, raw_js: str, profile: dict[str, Any]) -> dict[str, Any]:
    script = _JS_ENV + """
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const output = process.stdout;
globalThis.console = new (require('console').Console)(process.stderr, process.stderr);
solveChallenge(input.challenge, input.user_agent, input.profile).then(
  result => output.write(JSON.stringify(result)),
  error => { process.stderr.write(String(error)); process.exitCode = 1; }
);
"""
    try:
        process = await asyncio.create_subprocess_exec(
            node, "-e", script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise RuntimeError(f"DuckDuckGo: could not start Node.js: {exc}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(json.dumps({
                "challenge": raw_js, "user_agent": USER_AGENT, "profile": profile,
            }).encode("utf-8")),
            timeout=30,
        )
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
        raise
    if process.returncode:
        raise RuntimeError(
            "DuckDuckGo: Node.js challenge failed: "
            + stderr.decode("utf-8", "replace").strip()
        )
    try:
        result: dict[str, Any] = json.loads(stdout)
        return result
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DuckDuckGo: invalid response from Node.js challenge") from exc


async def _solve(challenge_b64: str, profile: dict[str, Any]) -> tuple[Any, ...]:
    started = time.time()
    raw_js = base64.b64decode(challenge_b64).decode("utf-8", "replace")
    try:
        import pythonmonkey as pm
    except ImportError:
        node = shutil.which("node") or shutil.which("nodejs")
        if not node:
            raise RuntimeError(
                "DuckDuckGo provider requires Node.js on PATH or pythonmonkey. "
                "Install Node.js (for sandbox environments: 'sandbox-cli install nodejs') "
                "or pythonmonkey with 'pip install -U \"g4f[duckduckgo]\"' (building it needs npm)."
            )
        result = await _solve_with_node(node, raw_js, profile)
    else:
        global _solver_ready
        with _solver_lock:
            if not _solver_ready:
                pm.eval(_JS_ENV)
                _solver_ready = True
            solve = pm.eval("solveChallenge")
        result = await solve(raw_js, USER_AGENT, json.dumps(profile))
    payload = {
        "server_hashes": result.get("server_hashes"),
        "client_hashes": [str(x) for x in result.get("client_hashes", [])],
        "signals": result.get("signals") or {},
        "meta": result.get("meta") or {},
    }
    duration_ms = int((time.time() - started) * 1000)
    return payload, max(15, min(120, duration_ms))


def _fresh_public_key() -> dict[str, Any]:
    try:
        from cryptography.hazmat.primitives.asymmetric import rsa

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        numbers = key.public_key().public_numbers()

        def b64u(n: int) -> str:
            raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        return {
            "alg": "RSA-OAEP-256",
            "e": b64u(numbers.e),
            "ext": True,
            "key_ops": ["encrypt"],
            "kty": "RSA",
            "n": b64u(numbers.n),
            "use": "enc",
        }
    except Exception:
        return PUBLIC_KEY


def _order_headers(headers: dict[str, Any]) -> dict[str, Any]:
    ordered = {k: headers[k] for k in _HEADER_ORDER if k in headers}
    for k, v in headers.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def _convert_messages(messages: Messages) -> list[Any]:
    systems: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        content = str(content)
        if role in ("system", "developer"):
            if content:
                systems.append(content)
            continue
        if role == "assistant":
            converted.append({"role": "assistant", "content": content})
        else:
            converted.append(
                {"role": "user", "content": [{"type": "text", "text": content}]}
            )
    if systems:
        system_text = "\n\n".join(systems)
        for entry in converted:
            if entry["role"] == "user":
                entry["content"] = [
                    {"type": "text", "text": system_text + "\n\n"}
                ] + entry["content"]
                break
        else:
            converted.insert(
                0,
                {"role": "user", "content": [{"type": "text", "text": system_text}]},
            )
    return converted


_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


def _sniff_mime(data: bytes, name: Optional[str] = None) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if name:
        guessed, _ = mimetypes.guess_type(name)
        if guessed:
            return guessed
    return ""


def _image_block(data: bytes, name: Optional[str] = None) -> dict[str, Any]:
    mime = _sniff_mime(data, name)
    if mime not in _IMAGE_TYPES:
        raise RuntimeError(
            "DuckDuckGo: unsupported image type "
            + (mime or "unknown")
            + " (use PNG, JPEG, WebP or GIF)"
        )
    if len(data) == 0:
        raise RuntimeError("DuckDuckGo: image file is empty")
    if len(data) > 10 * 1024 * 1024:
        raise RuntimeError("DuckDuckGo: image exceeds the 10 MB upstream limit")
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if mime in ("image/jpeg", "image/gif"):
        if Image is None:
            raise RuntimeError(
                "DuckDuckGo: sending JPEG or GIF images requires pillow "
                "(pip install pillow); PNG and WebP work without it"
            )
        buffer = io.BytesIO()
        with Image.open(io.BytesIO(data)) as image:
            image.save(buffer, "PNG")
        data = buffer.getvalue()
        mime = "image/png"
    elif Image is not None:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        except Exception:
            raise RuntimeError(
                "DuckDuckGo: image file is corrupt or not a valid image"
            )
    return {
        "type": "image",
        "mimeType": mime,
        "image": "data:" + mime + ";base64," + base64.b64encode(data).decode(),
    }


def _media_blocks(items: list[Any]) -> list[Any]:
    blocks = []
    images = 0
    files = 0
    for data, name in items:
        raw = to_bytes(data)
        mime = _sniff_mime(raw, name)
        if mime == "application/pdf":
            files += 1
            if files > 3:
                raise RuntimeError(
                    "DuckDuckGo: at most 3 PDF files per conversation "
                    "(upstream limit)"
                )
            if len(raw) > 5 * 1024 * 1024:
                raise RuntimeError(
                    "DuckDuckGo: PDF exceeds the 5 MB upstream limit"
                )
            blocks.append(
                {
                    "type": "file",
                    "content": base64.b64encode(raw).decode(),
                    "encoding": "base64",
                    "mimeType": "application/pdf",
                    "filename": name or "document.pdf",
                }
            )
        elif mime.startswith("image/") or mime == "":
            images += 1
            if images > 3:
                raise RuntimeError(
                    "DuckDuckGo: at most 3 images per message (upstream limit)"
                )
            blocks.append(_image_block(raw, name))
        else:
            raise RuntimeError(
                "DuckDuckGo: unsupported attachment type "
                + mime
                + " (images and PDF files only)"
            )
    return blocks


class _CitationFilter:
    """Strips the upstream's inline <citation> markers from streamed text."""

    _marker = re.compile(r'<citation src="[\d,]+"></citation>')

    def __init__(self) -> None:
        self.pending = ""

    def feed(self, delta: str) -> str:
        self.pending += delta
        hold = 0
        index = self.pending.rfind("<citation")
        if index >= 0 and "</citation>" not in self.pending[index:]:
            hold = len(self.pending) - index
        else:
            for k in range(min(len(self.pending), len("<citation") - 1), 0, -1):
                if "<citation".startswith(self.pending[-k:]):
                    hold = k
                    break
        if hold:
            emit, self.pending = self.pending[:-hold], self.pending[-hold:]
        else:
            emit, self.pending = self.pending, ""
        return self._marker.sub("", emit)

    def flush(self) -> str:
        out = self._marker.sub("", self.pending)
        index = out.rfind("<citation")
        if index >= 0:
            out = out[:index]
        else:
            for k in range(min(len(out), len("<citation") - 1), 1, -1):
                if "<citation".startswith(out[-k:]):
                    out = out[:-k]
                    break
        self.pending = ""
        return out


class _Client:
    def __init__(self, proxy: Optional[str] = None) -> None:
        if not has_curl_cffi:
            raise RuntimeError(
                "DuckDuckGo provider requires 'curl_cffi' — install it with: pip install curl_cffi"
            )
        self.proxy = proxy
        self.session: Any = AsyncSession(impersonate=_IMPERSONATE)
        self.public_key = _fresh_public_key()
        self.hash1: Optional[str] = None
        self.vqd4 = None
        self.fe_version = ""
        self.bundle = _DEFAULT_BUNDLE
        self.csp = ""
        self.sandbox = ""
        self.journey_ms: Optional[int] = None
        self.solve_ms = 30
        self.citations: list[Any] = []

    def _headers(self, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": BASE + "/",
            "Origin": BASE,
            "sec-ch-ua": _SEC_CH_UA,
            "sec-ch-ua-mobile": "?1",
            "sec-ch-ua-platform": '"Android"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
        }
        if extra:
            headers.update(extra)
        return headers

    async def _warmup(self) -> None:
        if self.fe_version:
            return
        try:
            response = await self.session.get(
                BASE + "/",
                headers=self._headers(
                    {
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "sec-fetch-dest": "document",
                        "sec-fetch-mode": "navigate",
                        "sec-fetch-site": "none",
                    }
                ),
                proxy=self.proxy,
                timeout=30,
            )
            html = response.text
            tag = re.search(r'data-version-tag="([^"]+)"', html)
            sha = re.search(r'data-version-sha="([^"]+)"', html)
            if tag and sha:
                self.fe_version = f"{tag.group(1)}-{sha.group(1)}"
            bundle = re.search(r"entry\.duckai\.[a-f0-9]+\.js", html)
            if bundle:
                self.bundle = bundle.group(0)
        except Exception:
            return
        try:
            response = await self.session.get(
                BASE + "/dist/duckai-dist/" + self.bundle,
                headers=self._headers(
                    {
                        "Accept": "*/*",
                        "sec-fetch-dest": "script",
                        "sec-fetch-mode": "no-cors",
                        "sec-fetch-site": "same-origin",
                    }
                ),
                proxy=self.proxy,
                timeout=30,
            )
            if response.status_code == 200:
                csp = re.search(r"default-src[^\"\\]*", response.text)
                if csp:
                    self.csp = csp.group(0)
                sandbox = re.search(r"allow-scripts[^\"\\]*", response.text)
                if sandbox:
                    self.sandbox = sandbox.group(0)
        except Exception:
            pass

    async def _refresh(self) -> None:
        if self.journey_ms is None:
            self.journey_ms = int(time.time() * 1000)
        response = await self.session.get(
            STATUS_URL,
            headers=self._headers(
                {
                    "x-vqd-accept": "1",
                    "Cache-Control": "no-store",
                    "Accept": "*/*",
                    "x-ddg-journey-id": uuid.uuid4().hex,
                }
            ),
            proxy=self.proxy,
            timeout=30,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"DuckDuckGo status endpoint returned {response.status_code}"
            )
        self.vqd4 = response.headers.get("x-vqd-4") or self.vqd4
        challenge = response.headers.get("x-vqd-hash-1")
        if not challenge:
            return
        profile = dict(_SOLVER_PROFILE)
        if self.fe_version and "-" in self.fe_version:
            tag, sha = self.fe_version.rsplit("-", 1)
            profile["feTag"] = tag
            profile["feSha"] = sha
        if self.csp:
            profile["csp"] = self.csp
        if self.sandbox:
            profile["sandbox"] = self.sandbox
        result, self.solve_ms = await _solve(challenge, profile)
        payload = {
            "server_hashes": result.get("server_hashes"),
            "client_hashes": [
                base64.b64encode(hashlib.sha256(str(x).encode()).digest()).decode()
                for x in result.get("client_hashes", [])
            ],
            "signals": result.get("signals") or {},
            "meta": {
                **(result.get("meta") or {}),
                "origin": "https://duck.ai",
                "stack": _STACK.format(bundle=self.bundle),
                "duration": str(self.solve_ms),
            },
        }
        self.hash1 = base64.b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).decode()

    def _fe_signals(self) -> str:
        now = int(time.time() * 1000)
        start = self.journey_ms if self.journey_ms is not None else now
        payload = {"start": start, "events": [], "end": max(now - start, 0)}
        return base64.b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).decode()

    async def chat(
        self, model: str, messages: list[Any], reasoning_effort: str = "none", alt: str = ""
    ) -> AsyncIterator[Any]:
        self.journey_ms = None
        self.citations = []
        await self._warmup()
        await self._refresh()
        body = {
            "model": model,
            "messages": messages,
            "canUseTools": True,
            "reasoningEffort": reasoning_effort,
            "canUseApproxLocation": None,
            "canDelegateImageGeneration": None,
            "replySuggestionsVersion": 1,
            "canShowGreeting": False,
        }
        conversation_id = str(uuid.uuid4())
        for attempt in range(2):
            body["durableStream"] = {
                "messageId": str(uuid.uuid4()),
                "conversationId": conversation_id,
                "publicKey": self.public_key,
            }
            headers = self._headers(
                {
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                    "x-fe-version": self.fe_version,
                    "x-fe-signals": self._fe_signals(),
                    "x-duckai-response-id": str(uuid.uuid4()),
                    "x-ddg-journey-id": uuid.uuid4().hex,
                    "x-duckai-continuation": "resubmit-context",
                    "x-duckai-tool-approval": "web-search",
                    "x-duckai-consent-purposes": "user-location,image-generation,web-search",
                }
            )
            if self.hash1:
                headers["x-vqd-hash-1"] = self.hash1
            if self.vqd4:
                headers["x-vqd-4"] = self.vqd4
            headers = _order_headers(headers)

            yielded = False
            self.citations = []
            citation_filter = _CitationFilter()
            try:
                response = await self.session.post(
                    CHAT_URL,
                    headers=headers,
                    json=body,
                    proxy=self.proxy,
                    timeout=120,
                    stream=True,
                )
            except Exception:
                if attempt == 0:
                    self.hash1 = None
                    if not self.fe_version:
                        await self._warmup()
                    await self._refresh()
                    continue
                raise
            if response.status_code != 200:
                error_text = ""
                try:
                    error_text = (await response.acontent()).decode(
                        errors="replace"
                    )[:200]
                except Exception:
                    pass
                await response.aclose()
                retry_after = parse_retry_after(response.headers)
                if response.status_code == 429 and retry_after is not None:
                    # Fresh tokens won't help when the server set a wait.
                    raise RateLimitError(
                        f"DuckDuckGo chat endpoint returned 429: {error_text}",
                        retry_after=retry_after, status_code=429,
                    )
                if response.status_code in _RETRY_STATUSES and attempt == 0:
                    self.hash1 = None
                    if not self.fe_version:
                        await self._warmup()
                    await self._refresh()
                    continue
                raise RuntimeError(
                    f"DuckDuckGo chat endpoint returned {response.status_code}: {error_text}"
                )
            self.vqd4 = response.headers.get("x-vqd-4") or self.vqd4
            try:
                async for line in response.aiter_lines():
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", "replace")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if (
                        obj.get("role") == "tool-invocation"
                        and obj.get("state") == "result"
                    ):
                        data = obj.get("data")
                        if isinstance(data, dict):
                            for item in data.get("citations") or []:
                                if isinstance(item, dict) and item.get("url"):
                                    self.citations.append(
                                        {
                                            "url": item["url"],
                                            "title": item.get("title") or "",
                                        }
                                    )
                    if (
                        obj.get("role") == "ui-component"
                        and obj.get("name") == "generate-image"
                    ):
                        data = obj.get("data")
                        if isinstance(data, dict) and data.get("b64Image"):
                            yielded = True
                            yield ImageResponse(
                                "data:image/jpeg;base64," + data["b64Image"],
                                alt or "Generated image",
                            )
                    message = obj.get("message") or obj.get("content") or ""
                    if isinstance(message, list):
                        message = "".join(
                            block.get("text", "")
                            if isinstance(block, dict)
                            else str(block)
                            for block in message
                        )
                    if message:
                        message = citation_filter.feed(str(message))
                        if message:
                            yielded = True
                            yield message
                tail = citation_filter.flush()
                if tail:
                    yielded = True
                    yield tail
            except Exception:
                if not yielded and attempt == 0:
                    self.hash1 = None
                    await self._refresh()
                    continue
                raise
            finally:
                await response.aclose()
            return
        raise RuntimeError("DuckDuckGo chat failed after retry")

    async def close(self) -> None:
        await self.session.close()


class DuckDuckGo(AsyncGeneratorProvider, ProviderModelMixin):
    label = "DuckDuckGo"
    url = "https://duck.ai"
    working = True
    supports_stream = True
    supports_system_message = True
    supports_message_history = True

    # Fallback list; live catalog probed 2026-12-16 returned exactly
    # these ids.  Some are Plus/Pro-only: get_models() filters the live
    # catalog by entityHasAccess so anonymous users only see models
    # they can actually call.
    default_model = "gpt-6-luna"
    models = [
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.4-mini",
        "gpt-6.2-sol",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "mistral-small-2603",
        "tinfoil/gpt-oss-120b",
        "tinfoil/gemma4-31b",
    ]
    vision_models = [
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.4-mini",
        "gpt-6.2-sol",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "tinfoil/gemma4-31b",
    ]

    _live_models: Optional[list[Any]] = None

    @classmethod
    def get_models(cls, proxy: Optional[str] = None, **kwargs: Any) -> list[Any]:
        if cls._live_models:
            return cls._live_models
        if not has_curl_cffi:
            return cls.models
        try:
            response = sync_requests.get(
                MODELS_URL,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "*/*",
                    "Referer": BASE + "/",
                },
                impersonate=_IMPERSONATE,
                proxy=proxy,
                timeout=15,
            )
            if response.status_code == 200:
                entries = [
                    m
                    for m in response.json().get("models", [])
                    if isinstance(m, dict) and m.get("id")
                ]
                # Drop models the anonymous entity cannot access
                # (Plus/Pro-only entries carry entityHasAccess=False);
                # entries without the field are kept.
                accessible = [
                    m for m in entries if m.get("entityHasAccess") is not False
                ]
                models = [m["id"] for m in accessible]
                if models:
                    cls._live_models = models
                    if any("supportsImageUpload" in m for m in accessible):
                        cls.vision_models = [
                            m["id"]
                            for m in accessible
                            if m.get("supportsImageUpload")
                        ]
                    return models
        except Exception:
            pass
        return cls.models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        media: Optional[MediaListType] = None,
        proxy: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        model = cls.get_model(model)
        effort = "none"
        if reasoning_effort in ("minimal", "low", "medium", "high"):
            effort = "low"
        elif reasoning_effort == "none":
            effort = "none"
        converted = _convert_messages(messages)
        items = list(merge_media(media or [], messages))
        if items:
            blocks = _media_blocks(items)
            if (
                any(block["type"] == "image" for block in blocks)
                and model not in cls.vision_models
            ):
                raise RuntimeError(
                    f"DuckDuckGo: {model} does not accept image uploads"
                )
            for entry in reversed(converted):
                if entry["role"] == "user":
                    entry["content"] = entry["content"] + blocks
                    break
            else:
                converted.append({"role": "user", "content": blocks})
        alt = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, str):
                    alt = content
                break
        client = _Client(proxy=proxy)
        try:
            async for chunk in client.chat(model, converted, effort, alt):
                yield chunk
            if client.citations:
                sources = []
                seen = set()
                for item in client.citations:
                    if item["url"] not in seen:
                        seen.add(item["url"])
                        sources.append(item)
                yield Sources(sources)
            yield FinishReason("stop")
        finally:
            await client.close()
