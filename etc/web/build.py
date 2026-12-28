#!/usr/bin/env python3
"""Compile a Python program to WebAssembly for the browser, without CPython.

    python etc/web/build.py app.py              # -> app-web/, open index.html
    python etc/web/build.py --extension         # g4f into the browser extension

Python -> C (pyaot) -> WebAssembly (Emscripten, from PATH or its Docker
image, see etc/worker/emcc-cc). What pyaot does not support raises
NotImplementedError when it is used. The result needs JSPI: Chrome 137+.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORKER = REPO / "etc" / "worker"
BUILD = HERE / "build"
EXTENSION = REPO / "projects" / "browser-extension" / "engine"


def compile_program(source: Path, output: Path, pyaot: Path, opt: str) -> None:
    name = re.sub(r"\W", "_", source.stem)
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pyaot", source.name, "--lenient", f"-O{opt}",
         "--no-cache",  # it keeps one file of the two
         "--cc", str(HERE / "web-cc"), "-o", str(output / name)],
        cwd=source.parent, env={**os.environ, "PYTHONPATH": str(pyaot)}, check=True)
    (output / name).unlink()  # a copy of NAME.mjs, only for pyaot
    shutil.copy2(WORKER / "sockets.mjs", output)
    shutil.copy2(HERE / "python.mjs", output)
    page = (HERE / "index.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(page.replace("NAME", name), encoding="utf-8")
    print(f"{output}: serve it over http, e.g. python -m http.server -d {output}")


def build_extension(pyaot: Path, jobs: int, reuse: bool) -> None:
    """Compile the server of etc/worker, with this folder's C compiler."""
    sys.path[:0] = [str(WORKER), str(pyaot)]
    import build as worker  # etc/worker/build.py: this file runs as __main__
    from pyaot.compiler import _build_split_tu

    worker.BUILD = BUILD
    BUILD.mkdir(exist_ok=True)
    source = BUILD / "g4f.c" if reuse else worker.to_c(pyaot)
    code, errors = _build_split_tu(
        source.read_text(encoding="utf-8"), str(BUILD / "g4f"),
        [str(HERE / "web-cc"), "-std=c11", "-Oz", "-w"], [], tu_jobs=jobs)
    if code:
        sys.exit(f"Emscripten failed:\n{errors[-4000:]}")
    for path in (BUILD / "g4f.mjs", BUILD / "g4f.wasm", WORKER / "sockets.mjs", HERE / "python.mjs"):
        shutil.copy2(path, EXTENSION)
    print(f"{EXTENSION}: now (re)load the extension")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("source", type=Path, nargs="?", help="the program, a .py file")
    parser.add_argument("-o", "--output", type=Path, help="folder (default: NAME-web)")
    parser.add_argument("-O", dest="opt", default="s", choices=list("0123s"))
    parser.add_argument("--pyaot", type=Path, default=REPO.parent / "pyaot")
    parser.add_argument("--extension", action="store_true",
                        help="build the g4f server for projects/browser-extension (half an hour)")
    parser.add_argument("--jobs", type=int, default=3,
                        help="with --extension: parallel compilers, 1-2 GB each")
    parser.add_argument("--c", action="store_true",
                        help="with --extension: reuse build/g4f.c of an earlier run")
    args = parser.parse_args()
    if bool(args.source) == args.extension:
        parser.error("name a program, or --extension")
    pyaot = args.pyaot.resolve()
    if not (pyaot / "pyaot" / "compiler.py").is_file():
        sys.exit(f"pyaot not found in {pyaot} (pass --pyaot)")
    if args.extension:
        build_extension(pyaot, args.jobs, args.c)
        return
    source = args.source.resolve()
    output = args.output or Path.cwd() / f"{source.stem}-web"
    compile_program(source, output.resolve(), pyaot, args.opt)


if __name__ == "__main__":
    main()
