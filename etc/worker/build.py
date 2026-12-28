#!/usr/bin/env python3
"""Compile the g4f API server into a Cloudflare Worker, without CPython.

    python etc/worker/build.py --pyaot ../pyaot

Python -> C (pyaot) -> WebAssembly (Emscripten, from PATH or its Docker
image). Writes the deployable folder etc/worker/dist: g4f.wasm, g4f.mjs and
the Worker's own modules. Takes about half an hour; --c reuses the C of an
earlier run (build/g4f.c).
"""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BUILD = HERE / "build"
DIST = HERE / "dist"
# https://developers.cloudflare.com/workers/platform/limits/
LIMIT_RAW, LIMIT_GZIP = 64 * 1024 * 1024, 10 * 1024 * 1024


def to_c(pyaot: Path) -> Path:
    """Compile server.py and the g4f package next to it to one C file."""
    source = BUILD / "src"
    shutil.rmtree(source, ignore_errors=True)
    source.mkdir(parents=True)
    shutil.copy2(HERE / "server.py", source)
    (source / "g4f").symlink_to(REPO / "g4f", target_is_directory=True)
    # pyaot always runs a C compiler; here only the C itself is wanted.
    skip = BUILD / "skip-cc"
    skip.write_text('#!/bin/sh\nfor a; do [ "$p" = -o ] && : > "$a"; p=$a; done\n')
    skip.chmod(0o755)
    output = BUILD / "g4f.c"
    subprocess.run(
        [sys.executable, "-m", "pyaot", "server.py", "--lenient", "--cc", str(skip),
         "--emit-c", str(output), "-o", str(BUILD / "unused")],
        cwd=source, env={**os.environ, "PYTHONPATH": str(pyaot)}, check=True)
    return output


def to_wasm(pyaot: Path, source: Path, jobs: int) -> None:
    sys.path.insert(0, str(pyaot))
    from pyaot.compiler import _build_split_tu

    code, errors = _build_split_tu(
        source.read_text(encoding="utf-8"), str(BUILD / "g4f"),
        [str(HERE / "emcc-cc"), "-std=c11", "-Oz", "-w"], [], tu_jobs=jobs)
    if code:
        sys.exit(f"Emscripten failed:\n{errors[-4000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pyaot", type=Path, default=REPO.parent / "pyaot")
    parser.add_argument("--jobs", type=int, default=3, help="parallel compilers, 1-2 GB each")
    parser.add_argument("--c", action="store_true", help="reuse build/g4f.c")
    args = parser.parse_args()
    pyaot = args.pyaot.resolve()
    if not (pyaot / "pyaot" / "compiler.py").is_file():
        sys.exit(f"pyaot not found in {pyaot} (pass --pyaot)")
    BUILD.mkdir(exist_ok=True)
    source = BUILD / "g4f.c" if args.c else to_c(pyaot)
    to_wasm(pyaot, source, args.jobs)
    DIST.mkdir(exist_ok=True)
    for path in (BUILD / "g4f.mjs", BUILD / "g4f.wasm", HERE / "entry.mjs", HERE / "sockets.mjs"):
        shutil.copy2(path, DIST)
    raw = (DIST / "g4f.wasm").read_bytes()
    packed = len(gzip.compress(raw, 9))
    print(f"g4f.wasm: {len(raw) / 1e6:.1f} MB, {packed / 1e6:.1f} MB compressed")
    if len(raw) > LIMIT_RAW or packed > LIMIT_GZIP:
        sys.exit("too large for a Worker (64 MiB, 10 MiB compressed)")


if __name__ == "__main__":
    main()
