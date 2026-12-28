# gpt4free Browser Extension

A Chrome (MV3) extension that brings [gpt4free](https://github.com/xtekky/gpt4free)
into your browser: the **full g4f.dev chat embedded in the side panel**, page
context, image generation, quick actions — with all conversations stored
**locally on your device**.

## Features

- 💬 **Embedded g4f.dev chat** — the complete web chat (model picker, providers,
  files, web search) runs in the side panel. Conversations persist in the chat's
  own IndexedDB, exactly like on g4f.dev.
- 🔁 **Native lite mode** — a lightweight built-in chat (⇆ button) backed by
  `chrome.storage.local`, with a conversation history drawer (☰). Used as a
  fallback when the embed is unavailable, and for popup handoffs.
- 🖼 **Image generation** — type `/img a red cube` in the lite chat
- 📄 **Page context** — chat about the current tab or the selected text
  (checkboxes in the lite chat, or right-click → "Summarize this page")
- ⚡ **Quick actions** — right-click any selection: Ask / Explain / Translate /
  Summarize. The prompt is injected straight into the embedded chat.
- 🧩 **CDP bridge** — let a local g4f server drive this browser as a provider
  (optional, off by default)
- 🐍 **g4f in the browser** — run g4f itself in the extension, without a server
  (experimental, see below)
- **ChatGPT history import** — opt in under Account tracking, then open or
  reload a signed-in `chatgpt.com` tab. The extension imports non-archived
  conversations, checks for updates every 10 minutes while the tab is open,
  and hands text messages to the embedded chat when it is open. Attachments
  are not imported. Import status and errors appear in extension settings.
- ⌨️ Shortcuts: `Alt+Shift+G` (open assistant), `Alt+Shift+S` (toggle side panel)

> **Privacy:** there is no account, no OAuth and no cloud sync. Conversations
> never leave your browser storage (IndexedDB for the embedded chat,
> `chrome.storage.local` for lite mode). When ChatGPT tracking is enabled,
> the extension reads your ChatGPT history using your signed-in session.

## Setup

1. Load the extension:
   - Open `chrome://extensions`
   - Enable **Developer mode**
   - Click **Load unpacked** and select this `browser-extension/` folder

2. The embedded chat uses the public `https://g4f.dev` instance by default.
   To point it at your own server, open the chat's settings (gear icon inside
   the embedded chat) or use the extension options to configure the lite chat's
   server URL (e.g. `http://localhost:1337` from `python -m g4f --port 1337`).

## g4f in the browser

With *Where g4f runs: In this browser* in the settings, the extension needs no
server: the g4f API server, compiled from Python to WebAssembly, runs in an
offscreen document and answers the side panel, the popup and the settings page.

The engine is not in the repository or in the released zip. Build it with
`python etc/web/build.py --extension` (see [etc/web](../../etc/web/README.md))
and reload the extension. Needs Chrome 137 or newer.

Providers do not allow requests from other sites (CORS). So each request is
made from a background tab of the *same origin*, over the DevTools protocol
(`chrome.debugger`):

- The tab shows an empty page which the extension answers itself; none of the
  site's code is loaded. It is closed after a minute without requests.
- The request carries the headers g4f chose (`Origin`, `Referer`, `Cookie`),
  but the user agent of your browser. Without a `Cookie` from g4f, **the
  cookies you have on that site are sent**, as if you had opened it.
- When Cloudflare asks for a browser check, the real site is opened in front
  until the check is passed, and the request is repeated.
- Chrome shows "started debugging this browser" meanwhile. Cancelling that
  ends the running requests.

The **Logs** page (`>_` in the side panel and popup, or in the settings) shows
the server's output and every request to a provider, without its query string.

The full chat at `https://g4f.dev/chat/` uses it too, in the side panel and in
a tab (reload tabs that were open before). The page itself still comes from
g4f.dev; its requests for the providers, their models and answers go to the
extension. Your g4f.dev login is not passed on to providers. Not everything
stays in the browser: the page's *Live* and *Custom* providers, file uploads,
sharing and cloud sync work as on the website, and when a provider fails the
page may try one of those providers next. Only images can be attached.

No other website can use this g4f. Providers that need WebSockets, a browser of
their own (DeepInfra without an API key) or a lasting thread do not work, and
g4f's files (cookies, caches) are lost when the browser is closed.

## How it fits together

- **Side panel (default)** — an iframe with the chat app. It follows the
  configured server URL: `g4f.space` serves its chat UI from `g4f.dev`, any
  other server (e.g. a self-hosted instance) hosts the chat itself under
  `/chat/`. A small
  postMessage bridge (`g4f-ext:ask` / `g4f-chat:ready`) lets the extension
  inject prompts from context menus and the popup into the embedded chat.
- **Lite chat** — plain ES-module UI with streaming over a port
  (`g4f:<streamId>`), markdown rendering, history drawer, `/img` images.
- **Popup** — quick actions and a mini chat; results are handed off to the
  side panel so they persist in history.

## Architecture

```
browser-extension/
├── manifest.json            MV3 manifest (permissions, side panel, commands)
├── background/
│   └── service-worker.js    Message router, streaming owner, context menus, page extraction
├── lib/
│   ├── constants.js         Defaults, storage keys, message types
│   ├── storage.js           chrome.storage wrappers (settings + conversations)
│   ├── g4f-client.js        /v1/models, /v1/chat/completions (SSE), /v1/images/generations
│   ├── cdp-agent.js         Optional browser-as-provider bridge (chrome.debugger)
│   ├── engine.js            g4f in this browser: starts engine/ and sends it requests
│   ├── chat-page.js         Answers the g4f.dev chat page with g4f in this browser
│   ├── page-fetch.js        Requests without CORS from a tab of the same origin (CDP)
│   ├── port-fetch.js        fetch() over a chrome.runtime port
│   ├── markdown.js          Dependency-free markdown renderer
│   └── ui.js                Toasts, copy buttons, spinner
├── engine/                  g4f as WebAssembly (offscreen document; built separately)
├── logs/                    Terminal with the logs of g4f in this browser
├── popup/                   Toolbar popup (quick actions, mini chat → side panel)
├── sidepanel/               Dual-mode panel (embedded g4f.dev chat + native lite chat)
├── options/                 Settings page (server, chat defaults, quick actions, CDP)
├── assets/                  Styles (dark theme)
└── icons/                   Generated icons (16–128 px)
```

### Message flow

```mermaid
flowchart LR
    P[Popup] -->|runtime message| SW[Service Worker]
    S[Side Panel] -->|runtime message| SW
    SW -->|port: g4f:streamId| S
    SW -->|fetch SSE| G[g4f server /v1/chat/completions]
    SW -->|chrome.scripting| T[Active tab: page text / selection]
    S -->|postMessage bridge| C[g4f.dev chat iframe]
    C -->|IndexedDB| L[(Local conversations)]
```

## Development

No build step — plain ES modules (except the optional `engine/`). Reload the extension after edits
(`chrome://extensions` → ↻). Icons are regenerated with PIL (see `bin/`).

`tests/engine-smoke.mjs` runs the extension in Chrome (Puppeteer) against fake
sites, and chats through g4f when `engine/` is built.

## Roadmap

See [FEATURES.md](FEATURES.md) for the planned feature list.
