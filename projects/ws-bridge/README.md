# ws-bridge

A small WhatsApp bridge for **g4f**, **g4f.space**, **g4f-go**, **OpenCode**,
**Pi**, shell commands, image generation and YouTube media. Send a note to
yourself (or to a private channel) and get agent output back in the same chat.
The bridge waits a few seconds for more notes, so a burst of messages becomes
**one job** instead of one process per line.

Written in plain CommonJS for Node.js 20+. The bridge itself needs no Python
runtime: g4f is called over its OpenAI-compatible HTTP API, and the agents are
spawned as normal child processes. This makes it suitable for an agent sandbox,
a container, or a small always-on machine.

```
WhatsApp note  ──▶  debounce  ──▶  job queue  ──▶  g4f / agents / shell / media
      ▲                                                              │
      └──────────────── streaming + media messages ◀───────────────┘
```

## Features

- **Debounced jobs** – several notes sent in quick succession are joined into
  one prompt after a quiet period (default 4 s, hard cap 30 s).
- **Async output** – agent stdout is streamed back to WhatsApp every few
  seconds, including tool-call notices, while the job runs.
- **Multiple engines** – `/g4f`, `/opencode`, `/pi`, `/g4f-go`, plus shell for
  unknown commands and `/sh`, with aliases `/ask`, `/oc`, `/go`.
- **Media commands** – `/gen` for images, `/yt` for YouTube audio+cover zip,
  `/play`/`/open` for playable video/audio or local files.
- **Audio messages** – incoming and outgoing audio is transcribed locally with
  Whisper (Transformers.js, German by default); only the transcript is sent.
- **Host browser** – `/url` opens http(s) links on the host desktop.
- **Stop by wildcard** – `/stop`, `/stop opencode/*`, `/stop *`, `/stop pi-3`.
- **Sessions** – g4f history, OpenCode session ids and Pi session ids are kept
  per chat in `data/state.json`.
- **Private-channel friendly** – the control chat and the reply chat can be
  different. Use your "Message yourself" chat by default, or a private
  channel JID for replies.
- **Echo safe** – outgoing bridge messages are recognized by WhatsApp message
  id (and a short text-hash fallback) so the bridge never answers itself.
- **Small dependency surface** – `whatsapp-web.js`, `qrcode-terminal`,
  `fflate`, plus an optional Whisper model for speech-to-text; no build step,
  no Python, no database.

## Requirements

- Node.js **20+** (22 recommended)
- Chromium/Chrome for `whatsapp-web.js`
- `ffmpeg` for YouTube audio/video conversion and speech-to-text
- `yt-dlp` for YouTube search/download (auto-installed on first use if missing)
- `@huggingface/transformers` (installed as an optional npm dependency) for
  local Whisper speech-to-text
- `opencode` and/or `pi` on `PATH` if you want those engines
- `g4f-go` on `PATH` if you want the g4f-go commands

`whatsapp-web.js` is pinned to the upstream commit with the Socket/ready fix
(the 1.34.8 release predates it). `npm install` fetches it as a tarball, so git
is not required.

`ws-bridge` uses **Chrome via Puppeteer** by default. If you want to avoid
opening an extra Chrome window, you can optionally use Lightpanda; start its
CDP server first:

```bash
g4f-go browser serve --port 9222
```

```env
WS_BRIDGE_BROWSER=lightpanda
WS_BRIDGE_BROWSER_URL=http://127.0.0.1:9222
WS_BRIDGE_BROWSER_FALLBACK=true
```

If Lightpanda is unreachable, the bridge logs a warning and falls back to
Chrome. Set `WS_BRIDGE_BROWSER_FALLBACK=false` to make the failure fatal.

If you install dependencies without Puppeteer's bundled Chrome:

```bash
PUPPETEER_SKIP_DOWNLOAD=1 npm install
```

Lightpanda may not support all CDP commands/features WhatsApp Web needs, and
`LocalAuth` cannot persist its external browser profile the same way as a local
Chrome launch; switch to `WS_BRIDGE_BROWSER=chrome` for maximum compatibility.

Ladybird's DevMode, opened with F12 (Fn+F12 on some keyboards), listens on port
**6000** by default, but uses Firefox DevTools rather than CDP and cannot be
used by `whatsapp-web.js` or `g4f.cdp`.

Optional agent binaries (add whichever you use to `PATH`):

```bash
# g4f-go
curl -fsSL https://raw.githubusercontent.com/xtekky/gpt4free/main/bin/install.sh | bash
# OpenCode
curl -fsSL https://opencode.ai/install | bash
# Pi
curl -fsSL https://pi.dev/install.sh | sh
```

`node src/index.js --check` reports which ones it can find.

`ffmpeg` is required for `/yt` and `/play`:

```bash
# Debian/Ubuntu
sudo apt install ffmpeg
# macOS
brew install ffmpeg
```

If `yt-dlp` is not installed, the bridge downloads the official standalone
binary into `data/bin/` on first `/yt` or `/play` (configurable with
`WS_BRIDGE_YTDLP_AUTO_INSTALL`).

## Quick start

```bash
cd projects/ws-bridge
cp .env.example .env
# edit .env if needed
npm install

node src/index.js --check   # prints resolved settings and warnings
npm start
```

On the first run the terminal prints a QR code. In WhatsApp open
**Linked devices → Link a device** and scan it. The session is stored under
`data/`, so later starts do not need the QR again.

By default the bridge listens to your **"Message yourself"** chat
(`WS_BRIDGE_CONTROL_CHATS=self`). Send a message there:

```
/opencode fix the failing test in src/cache.js
```

Or send several notes quickly:

```
explain how the cache works
and add a test for the eviction path
```

They are combined into one job after the debounce window.

> WhatsApp Web supports one linked-device session per `WS_BRIDGE_AUTH_CLIENT_ID`.
> Use a dedicated number if possible.

## How batching works

For each chat the bridge keeps a buffer. Every new message resets a quiet timer
(`WS_BRIDGE_DEBOUNCE_MS`). The batch is flushed when:

1. no message arrived for `WS_BRIDGE_DEBOUNCE_MS` (default 4000 ms), or
2. the first buffered message is older than `WS_BRIDGE_BATCH_MAX_MS`
   (default 30000 ms), or
3. the buffer reaches `WS_BRIDGE_BATCH_MAX_MESSAGES` (default 20).

Plain messages append to the current prompt. A recognized command at the start
of a message starts a new job segment, so this batch creates two jobs:

```
/opencode fix the cache test
it is in test/cache.test.js
/g4f summarize the diff
```

`/stop` and the other short control commands are **not** batched; they run
immediately. `/stop` also discards the pending batch for that chat.

A shell command is not batched; it runs immediately and is not extended by
later plain messages. Use `/sh` for an explicit shell command.

Messages that start with `-` are **ignored**, so the private chat can also be
used as a notes app:

```text
- buy milk
- check the deployment tomorrow
```

Change `WS_BRIDGE_IGNORE_PREFIXES` (comma separated) to ignore other prefixes,
or set it to `none` to disable this. Ignored notes do not reset the batch timer
and never wake an agent.

## Commands

| Command | What it does |
| --- | --- |
| `/g4f <prompt>` | Chat with the configured g4f endpoint (default `https://g4f.space/v1`) |
| `/ask`, `/chat` | Aliases for `/g4f` |
| `/opencode [opts] <prompt>` | Run `opencode run --format json` |
| `/oc`, `/code` | Aliases for `/opencode` |
| `/pi [opts] <prompt>` | Run `pi --mode json` |
| `/g4f-go <args...>` | Run any `g4f-go` command |
| `/go` | Alias for `/g4f-go` |
| `/sh <command>` | Run a shell command (`/shell`, `/exec` are aliases) |
| `/<command> [args]` | Any unknown slash command runs through the shell: `/cat .env`, `/ls -la`, `/git status` |
| `/gen <prompt>` | Generate an image (`/image`, `/imagine` are aliases) |
| `/gen --n 3 <prompt>` | Generate up to 4 images |
| `/yt <query\|URL>` | Search YouTube and send mp3 + cover + info as a zip |
| `/play [--audio] <query\|URL\|file>` | Send playable video/audio or a local media file |
| `/open <query\|URL\|file>` | Alias for `/play` |
| `/url <url>` | Open an http(s) URL in the host browser (`/openurl`, `/browse`) |
| Voice note / audio | Transcribed locally (German by default); only the transcript is sent |
| `/stop [pattern]` | Stop the newest job, an id, an engine, or a wildcard |
| `/status` | Jobs, sessions, model, cwd and endpoint |
| `/jobs` | Jobs only |
| `/new [all\|g4f\|opencode\|pi]` | Reset history / agent session |
| `/clear` | Same as `/new g4f` |
| `/model [name\|reset]` | Show or set the g4f model for this chat |
| `/cd <dir>` / `/pwd` | Working directory used by agents / g4f-go / shell |
| `/id` | Show chat, sender, own and reply JIDs |
| `/ping`, `/version`, `/help` | Housekeeping |

A prompt that starts with `-` must be separated with `--`; plain messages that
start with `-` are treated as personal notes and ignored:

```
/opencode --new -- --version is a flag, not part of your prompt
```

`/g4f -- -not a note` also bypasses the note filter by using the command path.

### Stop patterns

```text
/stop                 # newest running/queued job in this chat
/stop opencode-3      # one job id
/stop opencode        # every opencode job
/stop opencode/*      # same, wildcard form
/stop pi/*            # every pi job
/stop *               # everything in this chat
```

Stopping a running process kills its process group (`SIGTERM`, then `SIGKILL`
after `WS_BRIDGE_KILL_GRACE_MS`). A queued job is removed immediately.

## Engines

### g4f / g4f.space

`/g4f` uses the OpenAI-compatible chat-completions endpoint and streams SSE.
No Python or `g4f` binary is needed.

```env
WS_BRIDGE_G4F_BASE_URL=https://g4f.space/v1
WS_BRIDGE_G4F_MODEL=auto
# WS_BRIDGE_G4F_FALLBACK_MODELS=openrouter/free
# WS_BRIDGE_G4F_API_KEY=...
```

`auto` lets g4f.space pick a public server. Some familiar model names (for
example `gpt-4o-mini`) are routed to paid models and return HTTP 402, so the
bridge also retries transient 429/5xx responses and falls back to
`openrouter/free` by default. `GET /v1/models` lists what the public endpoint
currently offers; `/model <name>` switches the model for one chat.

For a local server started with `/g4f-go api --port 8080`:

```env
WS_BRIDGE_G4F_BASE_URL=http://127.0.0.1:8080/v1
```

Extra headers (cookies, user agent, gateway keys) can be supplied as JSON:

```env
WS_BRIDGE_G4F_HEADERS={"X-My-Header":"value"}
```

History is kept per chat and capped by `WS_BRIDGE_G4F_HISTORY`.

### OpenCode

```text
/opencode fix the failing test
/opencode --model anthropic/claude-sonnet-4 --agent build refactor this
/opencode --new start a fresh session for a new task
/opencode --continue
```

The bridge runs:

```bash
opencode run --format json [--model ...] [--agent ...] [--session ...] <prompt>
```

It captures `sessionID` from the JSON events and reuses it for the next
`/opencode` in that chat. `/new opencode` clears the stored id. `--auto`,
`--thinking`, `--title`, `--file`, `--cwd` are passed through. Add permanent
flags with `WS_BRIDGE_OPENCODE_ARGS`.

### Pi

```text
/pi review the diff
/pi --model anthropic/claude-sonnet-4 --thinking medium fix the bug
/pi --new start over
```

The bridge runs:

```bash
pi --mode json [--model ...] [--provider ...] [--session-id ws-...] <prompt>
```

Pi JSON events are folded into text deltas, tool notices and usage. Text is not
duplicated when the authoritative `message_end` arrives. `/new pi` generates a
new session id.

### g4f-go

`/g4f-go` passes its arguments straight to the `g4f-go` binary, without a
shell:

```text
/g4f-go status
/g4f-go client "What is gpt4free?"
/g4f-go api --port 8080
/g4f-go browser install
/g4f-go freeflow --port 9090
/g4f-go sandbox
```

Long-running commands stay alive until `/stop`; `WS_BRIDGE_G4F_GO_TIMEOUT_MS`
defaults to `0` (no timeout).

### Shell

Any **unknown** slash command runs through `/bin/sh -c` (or `cmd.exe /c` on
Windows) in the chat's `/cd` directory:

```text
/cat .env
/ls -la
/git status
/df -h
/sh printf 'hello\n'
```

`/sh`, `/shell` and `/exec` are explicit aliases. Unknown `/commands` and these
aliases run immediately, without waiting for the batch window. The command text
is what you write after the command name; quotes and pipes work because no shell
escaping is added by the bridge. `WS_BRIDGE_SHELL=false` disables this, and
`WS_BRIDGE_SHELL_TIMEOUT_MS` defaults to 5 minutes (`0` disables the timeout).
Long-running shell jobs can be stopped with `/stop shell/*` or `/stop *`.

Because this is a real shell, a message like `/etc/hosts is a file` is treated
as a command (`etc hosts is a file`). Use plain text or `/g4f` for prompts that
start with `/`.

### Image generation (`/gen`)

```text
/gen a red apple on a wooden table, product photo
/gen --n 3 --size 768x768 cyberpunk cat
/gen --model flux neon city at night
```

Images are sent as WhatsApp images with the prompt as caption. Up to 4 images
per command. The default provider is the direct Pollinations endpoint, which is
free but rate-limited (roughly one image per 45 s per IP); the bridge waits and
retries once, or set `WS_BRIDGE_POLLINATIONS_API_KEY` for a higher limit. To use
the g4f.space image API instead:

```env
WS_BRIDGE_IMAGE_PROVIDER=api
WS_BRIDGE_IMAGE_BASE_URL=https://g4f.space/v1
# WS_BRIDGE_IMAGE_API_KEY=...
```

`WS_BRIDGE_IMAGE_PROVIDER=auto` tries the API and falls back to Pollinations.

### YouTube (`/yt`, `/play`, `/open`)

```text
/yt techno                    # mp3 + cover.jpg + info.txt in a zip
/yt https://youtu.be/...      # use a specific video
/play techno                  # send a playable video (720p by default)
/play --audio lofi hip hop    # send an mp3 instead
/open /srv/media/clip.mp4     # send a local media file
/open https://example.com/v.mp4
```

`/yt` searches YouTube with `yt-dlp`, picks the first result under
`WS_BRIDGE_YT_MAX_DURATION` (default 30 min), extracts mp3 with `ffmpeg`,
downloads the cover and sends a zip. `/play` sends the video as a WhatsApp
video (or as a document with `--document`); if it is longer or larger than the
configured limit, it sends the cover image plus the YouTube link instead.
`/open` is an alias and also accepts a local file inside
`WS_BRIDGE_ALLOWED_CWDS`. A non-media web URL passed to `/open` is opened in the
host browser; `/url` does that directly without downloading first.

Relevant settings:

```env
WS_BRIDGE_YOUTUBE=true
WS_BRIDGE_YTDLP_BIN=yt-dlp
WS_BRIDGE_YTDLP_AUTO_INSTALL=true
WS_BRIDGE_FFMPEG_BIN=ffmpeg
WS_BRIDGE_YT_SEARCH_RESULTS=10
WS_BRIDGE_YT_MAX_DURATION=1800
WS_BRIDGE_YT_MAX_FILE_MB=50
WS_BRIDGE_PLAY_HEIGHT=720
WS_BRIDGE_PLAY_MAX_DURATION=600
WS_BRIDGE_PLAY_MAX_FILE_MB=60
# WS_BRIDGE_YTDLP_COOKIES=/path/to/cookies.txt
```

YouTube downloads are temporary files under `/tmp` and are removed after the
job, whether it succeeds or fails.

### Speech to text

Every incoming voice note (`ptt`) and audio file, including audio you send
yourself, is downloaded, converted to 16 kHz mono with ffmpeg and transcribed
locally with Whisper. The reply contains **only the transcript**: the audio is
not forwarded and the transcript is not executed as a command or prompt.
Audio you send from your phone is transcribed even outside control chats when
WhatsApp Web delivers the message event; text and commands sent in those chats
remain ignored. The transcript is posted to the same chat unless a reply chat
is explicitly configured.

```text
Hallo, bitte fasse den Vertrag zusammen.
```

Outgoing audio works the same way: when the bridge would send an audio file
(for example `/play --audio`), it transcribes the file and sends only the
transcript text. Set `WS_BRIDGE_STT_OUTGOING=false` to send audio files
unchanged instead.

German (`de`) is the default transcription language. The first transcription
downloads the model (about 42 MB with the default `q8` dtype) into
`data/models/stt/`; later runs reuse it. No API key is required.

```env
WS_BRIDGE_STT=true
WS_BRIDGE_STT_MODEL=onnx-community/whisper-tiny
WS_BRIDGE_STT_DTYPE=q8
WS_BRIDGE_STT_LANGUAGE=de      # set en/fr/... for another language, auto to detect
WS_BRIDGE_STT_OUTGOING=true    # transcribe outgoing audio instead of sending it
WS_BRIDGE_STT_MAX_SECONDS=300  # longer audio is truncated
WS_BRIDGE_STT_MAX_FILE_MB=30
WS_BRIDGE_STT_NOTIFY=true      # post the transcript
```

For a smaller English-only model use
`WS_BRIDGE_STT_MODEL=onnx-community/whisper-tiny.en`. If the optional
Transformers.js dependency was skipped, install it with:

```bash
npm install @huggingface/transformers
```

If you do not need voice transcription, install with `npm install
--omit=optional` and set `WS_BRIDGE_STT=false`; ffmpeg is still used by
`/yt` and `/play`.

### Opening URLs on the host

```text
/url https://g4f.dev
/browse example.com
/openurl https://github.com/xtekky/gpt4free
```

Only `http://` and `https://` URLs are accepted. The bridge uses the host's
default opener (`xdg-open`, `gio open`, `sensible-browser`, macOS `open`, or
Windows `rundll32`). Set a specific browser with:

```env
WS_BRIDGE_OPEN_URL=true
WS_BRIDGE_OPEN_BIN=firefox
```

This needs a graphical session (`DISPLAY`/Wayland) in a sandbox; in a headless
container the opener may fail and the error is returned in the chat.


## Private channel / reply chat

The default control chat is your own number (`self`). If you want to write
notes in one place and receive output in another, set the reply chat:

```env
WS_BRIDGE_CONTROL_CHATS=self
WS_BRIDGE_REPLY_CHAT=1234567890@newsletter
```

The reply chat is also added to the control set, so the channel owner can send
commands there. Bridge messages posted to that channel are suppressed through
the outbox. Channel sending is experimental and depends on your WhatsApp
account being allowed to post to the channel.

To discover a JID, set `WS_BRIDGE_DEBUG_MESSAGES=true` and look for
`message chat=...` lines in the log. `/id` in the control chat also prints the
current chat and sender JIDs.

## Remote users

By default only messages from your own account in the control chat are
accepted. To let a few other people chat with g4f:

```env
WS_BRIDGE_ALLOWED_USERS=491701234567,491709876543
```

Remote users get g4f chat only. Process agents, `g4f-go`, shell, image, media
and host-action commands are blocked unless you explicitly enable them:

```env
WS_BRIDGE_REMOTE_AGENTS=true
```

That is equivalent to giving those users a shell on the host, so only do it in
a disposable sandbox.

## Running in a sandbox / container

- Use `--no-sandbox` Puppeteer args (the default) when running as root.
- Mount `data/` as a volume so the WhatsApp session survives restarts.
- Set `WS_BRIDGE_ALLOWED_CWDS` to the workspace roots the agents may use.
- Set `WS_BRIDGE_HEALTH_PORT=8787` for a `GET /healthz` liveness endpoint.
- Use a process supervisor (systemd, Docker restart policy, tmux) and keep
  `WS_BRIDGE_EXIT_ON_DISCONNECT=true` so a dead session is restarted.
- The bridge stops all child processes on `SIGINT`/`SIGTERM`.

Example systemd unit:

```ini
[Unit]
Description=ws-bridge
After=network-online.target

[Service]
WorkingDirectory=/srv/ws-bridge
ExecStart=/usr/bin/node src/index.js
Restart=on-failure
RestartSec=5
Environment=NODE_ENV=production

[Install]
WantedBy=multi-user.target
```

## Security

Treat the control chat as **remote code execution** if agents, `g4f-go`, the
shell, media commands or host actions are enabled. The bridge and every child
process run with the same OS user and permissions. `/yt` and `/play` download
remote media; `/url` opens pages in the host browser. Keep URL access and file
size limits in mind.

- Use a dedicated WhatsApp number.
- Keep `WS_BRIDGE_ALLOWED_USERS` empty unless you need remote users.
- Keep `WS_BRIDGE_REMOTE_AGENTS=false`.
- Restrict `WS_BRIDGE_ALLOWED_CWDS` and run the bridge in a container/sandbox.
- Do not expose the health port publicly.
- Unofficial WhatsApp clients can violate WhatsApp's Terms of Service and may
  get the number banned. Use at your own risk.

## Files

```text
src/index.js          wiring, filtering, commands, health, shutdown
src/config.js         .env + environment configuration
src/whatsapp.js       whatsapp-web.js client, QR, send queue, typing
src/outbox.js         echo suppression
src/debounce.js       per-chat batching
src/router.js         command parsing and batch segmentation
src/jobs.js           job lifecycle, streaming, stop patterns, queue
src/process.js        process-group spawn/kill and line splitting
src/format.js         WhatsApp markdown, chunking, durations
src/state.js          atomic JSON state (history, sessions, cwd)
src/youtube.js        yt-dlp search/download, thumbnails, zip packaging
src/tools/ytdlp.js    finds or auto-installs yt-dlp
src/stt.js            ffmpeg + Transformers.js Whisper transcription
src/openurl.js        http(s) validation and host URL opener
src/engines/g4f.js    OpenAI-compatible SSE client
src/engines/image.js  image generation (/gen)
src/engines/youtube.js / play.js  YouTube zip and playable media
src/engines/opencode.js / pi.js / g4f-go.js / shell.js
test/                 node:test suites (no dependencies needed)
```

## Testing

```bash
npm test
```

The tests cover argument parsing, batching, routing, chunking, echo
suppression, OpenCode/Pi event parsers, g4f SSE framing, stop wildcards and
configuration. They do not need WhatsApp, Chromium or any agent installed.

## Troubleshooting

**`authenticated` fires but `ready` never does** – this is a known
`whatsapp-web.js` session-restore bug on newer WhatsApp Web builds. This project
pins `whatsapp-web.js` to the upstream commit with the Socket fix, so run
`npm install` after updating. The log now prints:

```text
browser: /path/to/chrome (exists=true)
WhatsApp Web version (authenticated): 2.3000....
WhatsApp loaded 100%
WhatsApp state: CONNECTED
```

If it still hangs, after `WS_BRIDGE_READY_TIMEOUT_MS` (default 2 minutes) you
get a diagnostic with state, loading percentage, version and current URL.

1. Remove `WS_BRIDGE_CHROME_PATH` and `PUPPETEER_EXECUTABLE_PATH` so Puppeteer
   uses its bundled Chrome. A system Chromium may hang after authentication.
2. Stop the bridge, delete `data/session-ws-bridge`, start it and scan the QR
   again. A fresh pairing usually reaches `ready`; only restored sessions hang.
3. As a last resort, pin an older WhatsApp Web build with
   `WS_BRIDGE_WEB_VERSION` and a local/remote web cache.

Set `WS_BRIDGE_EXIT_ON_READY_TIMEOUT=true` to exit instead of staying in the
half-authenticated state, so a supervisor can restart it.

**QR code not shown** – run with `WS_BRIDGE_QR_TERMINAL=true` and a TTY; check
that Chromium starts. In containers set `WS_BRIDGE_CHROME_PATH=/usr/bin/chromium`
or install Puppeteer's browser.

**Messages are ignored** – the default control chat is your own number. Check
`/id`; if you write in a private channel, set `WS_BRIDGE_CONTROL_CHATS` to its
JID. Enable `WS_BRIDGE_DEBUG_MESSAGES=true` to see every chat id.

**`/status` does not answer** – first check whether the `✅ ws-bridge ...
online` message arrived. If it did, the outbound path works. Then look for a
warning such as:

```text
ignored self command "status" in unknown chat 123...@lid
(from=123...@c.us to=123...@lid)
```

Copy that chat id into `WS_BRIDGE_CONTROL_CHATS` and restart. Note-to-self
messages are also auto-detected when `from` and `to` are the same user, so a
`@c.us` / `@lid` difference no longer breaks the default chat. Control commands
are processed even if `WS_BRIDGE_IGNORE_OLDER_THAN_S` would drop old prompts.

### Pipeline trace

`WS_BRIDGE_TRACE_MESSAGES=true` is the default. With `WS_BRIDGE_LOG_LEVEL=info`
the following lines tell you exactly where a message stops:

```text
[wa:message_create] id=... me=true chat=... from=... to=... body="/status"
[in] source=message_create ... selfNote=true control=true
[in] immediate command /status from ... -> ...
[reply] -> ... text="*Jobs*..."
[send] -> ... chunks=1 text="*Jobs*..."
[send] ok 1/1 chat=... id=...
```

- No `[wa:...]` line when you send: WhatsApp is not delivering the event.
  `WS_BRIDGE_POLL_MS=5000` (default) polls the control chat; look for
  `[poll] ... fetched=... fresh=...`. Set it to `0` to disable polling.
- `[wa:...]` but no `[in]`: the message was deduplicated as a known id.
- `[in]` but no `[in] immediate`: the text did not parse as `/status`; check
  the warning about the control chat or `WS_BRIDGE_ALLOWED_USERS`.
- `[in] immediate` but no `[reply]`: send a bug report with the stack trace.
- `[reply]` but no `[send] ok`: outbound path failed; check the
  `[send] FAILED` / `cannot send` lines.

Add `WS_BRIDGE_HEARTBEAT_MS=30000` to log readiness, messages seen and queue
state every 30 seconds, even when no message arrives.

**The bridge answers itself** – this should not happen; it records outgoing
message ids. If it does, open an issue with the message logs. A restart clears
the outbox.

**OpenCode/Pi not found** – install them and check `node src/index.js --check`.
Use `WS_BRIDGE_OPENCODE_BIN` / `WS_BRIDGE_PI_BIN` for non-PATH binaries.

**Agent output is too chatty** – set `WS_BRIDGE_SHOW_TOOLS=false`,
`WS_BRIDGE_STREAM_MODE=final`, or increase `WS_BRIDGE_STREAM_FLUSH_MS`.

**Long agent runs stop early** – check `WS_BRIDGE_OPENCODE_TIMEOUT_MS` /
`WS_BRIDGE_PI_TIMEOUT_MS` (default 30 min) and `/status`.
