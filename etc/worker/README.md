# g4f API server as a Cloudflare Worker

The Python server, compiled to C by [pyaot](https://github.com/hlohaus/pyaot)
and then to WebAssembly. There is no CPython in it.

```sh
python etc/worker/build.py --pyaot ../pyaot     # about 40 minutes, writes dist/
cd etc/worker
npx wrangler secret put G4F_API_KEY             # clients must send this key
npx wrangler deploy
```

Needs Docker (or Emscripten 7.0.5 in `PATH`) and 6 GB of free memory for the
Python step. The module is about 7 MB compressed: that needs a paid Workers plan.

The module is close to the raw limit of 64 MiB as well (66.4 of 67.1 MB): with
more providers in `server.py`, `build.py` may refuse the result.

Tested in workerd on one machine, not yet deployed to Cloudflare.

## What it serves

`/v1/models`, `/v1/providers`, `/v1/chat/completions` (also streamed) and the
other API routes, with the providers imported in `server.py`: those that only
need HTTP. Not included: providers that need a browser, curl_cffi or local
programs, the web interface's file tools, and the LiteLLM proxy.

- Without `G4F_API_KEY` the Worker answers 503. `G4F_PUBLIC = "true"` in
  `[vars]` opens it to everyone.
- Other text variables and secrets become environment variables of g4f, for
  example provider keys.
- Files are kept in memory only and are gone after a restart.
- One Durable Object runs the server, so all requests share its memory
  (128 MB). Compiled code frees little of it: above 80 MB the server starts
  afresh once the running requests are done; new ones wait up to 20 seconds
  for that. At most 8 requests run at the same time, the others
  wait, and get a 503 after 45 seconds. One that sends nothing for 30 seconds no
  longer counts, and is cut off if memory runs out.

## Files

| File | Purpose |
| --- | --- |
| `server.py` | The program that is compiled, and its list of providers |
| `build.py` | Python → C → WebAssembly → `dist/` |
| `emcc-cc` | Emscripten as the C compiler of pyaot |
| `host.c`, `host.library.js` | Sockets and stack switching for the C code |
| `sockets.mjs` | Those sockets on top of `fetch` |
| `entry.mjs` | The Worker and its Durable Object |
| `smoke.mjs` | Runs `dist/` in workerd against a fake provider |

```sh
npm install --prefix /tmp/mf miniflare
MF_ROOT=/tmp/mf node etc/worker/smoke.mjs       # COUNT=300 for a longer load
```
