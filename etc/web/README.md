# Python for the web

Compiles a Python program to WebAssembly with
[pyaot](https://github.com/hlohaus/pyaot) and Emscripten. The page needs no
Python interpreter: a small script with `asyncio` and `requests` is about 4 MB
(0.5 MB compressed).

```sh
python etc/web/build.py app.py            # -> app-web/
python -m http.server -d app-web          # open http://localhost:8000/?arg=x
```

Needs a pyaot checkout next to this repository (or `--pyaot PATH`), and
`emcc` in `PATH` or Docker. The browser must support JSPI (Chrome 137+).

`python.mjs` runs the program: `start(createProgram, {args, env, print, fetch})`
returns `exited`, a promise of the exit code, and for a program that listens on
a port `serve(Request)`, which answers with its `Response`.

What differs from Python on a computer:

- Only what pyaot supports works; the rest raises `NotImplementedError`.
- Files are kept in memory until the page is closed.
- HTTP requests go through `fetch()`, so other sites must allow them (CORS).
  Pass your own `fetch` to change that, as the browser extension does.
- There is one thread. `threading.Thread(...).start()` runs the function to its
  end; one that waits for the thread that started it never returns.

## g4f in the browser extension

```sh
python etc/web/build.py --extension       # about half an hour, 1-2 GB per job
```

compiles the API server of [`etc/worker`](../worker) into
`projects/browser-extension/engine/`. See the
[extension's README](../../projects/browser-extension/README.md#g4f-in-the-browser).
