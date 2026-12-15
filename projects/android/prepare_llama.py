#!/usr/bin/env python3
"""Build llama.cpp's llama-server for the Android app.

The app runs small GGUF models on the device (LocalLlm.java): llama-server
listens on a Unix socket in app-private storage, so it opens no TCP port.
Android only executes binaries from the APK's native library directory, so
the server is packaged as app/src/main/jniLibs/<abi>/libllama-server.so.

The pinned source archive is verified by its commit SHA in the URL and its
SHA-256. Builds are cached per commit and ABI under build/llama/, which CI
caches too: a full build takes several minutes per ABI.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ANDROID_ROOT = Path(__file__).resolve().parent
DEFAULT_JNI_LIBS = ANDROID_ROOT / "app/src/main/jniLibs"
DEFAULT_CACHE = ANDROID_ROOT / "build/llama"

LLAMA_TAG = "v1.1.1"
LLAMA_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
SOURCE_SHA256 = "4dbb399c78926173db017bf6305c2293193d6701def327ecb886790ec8016862"
SOURCE_URL = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_COMMIT}.tar.gz"
ABIS = ("arm64-v8a", "armeabi-v7a", "x86_64")
OUTPUT_NAME = "libllama-server.so"
ANDROID_PLATFORM = "android-24"

CMAKE_OPTIONS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_OPENSSL=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=ON",
    "-DGGML_OPENMP=OFF",
    "-DGGML_LLAMAFILE=OFF",
    "-DGGML_NATIVE=OFF",
)


def log(*args) -> None:
    print("[prepare_llama]", *args, flush=True)


def fetch_source(cache: Path) -> Path:
    """Download and unpack the pinned source once; return its directory."""
    source = cache / f"llama.cpp-{LLAMA_COMMIT}"
    if (source / "CMakeLists.txt").is_file():
        return source
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{LLAMA_COMMIT}.tar.gz"
    if not archive.is_file():
        log("downloading", SOURCE_URL)
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        archive.unlink()
        raise SystemExit(f"llama.cpp source checksum mismatch: {digest}")
    log("unpacking", archive.name)
    with tarfile.open(archive) as tar:
        root = tar.getnames()[0].split("/")[0]
        if root != f"llama.cpp-{LLAMA_COMMIT}":
            raise SystemExit(f"unexpected archive root {root!r}")
        tar.extractall(cache, filter="data")
    return source


def build_abi(source: Path, cache: Path, abi: str, ndk: Path, cmake_bin: Path, jobs: int) -> Path:
    """Build (or reuse) the stripped llama-server for one ABI."""
    output = cache / LLAMA_COMMIT / abi / OUTPUT_NAME
    if output.is_file():
        return output
    build_dir = cache / "build" / abi
    cmake = cmake_bin / "cmake"
    ninja = cmake_bin / "ninja"
    log("building llama-server", LLAMA_TAG, "for", abi)
    subprocess.run([
        str(cmake), "-S", str(source), "-B", str(build_dir), "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_TOOLCHAIN_FILE={ndk / 'build/cmake/android.toolchain.cmake'}",
        f"-DANDROID_ABI={abi}",
        f"-DANDROID_PLATFORM={ANDROID_PLATFORM}",
        *CMAKE_OPTIONS,
    ], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(ninja), "-C", str(build_dir), f"-j{jobs}", "llama-server"], check=True)
    strip = next((ndk / "toolchains/llvm/prebuilt").glob("*/bin/llvm-strip"))
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(strip), "-o", str(output), str(build_dir / "bin/llama-server")], check=True)
    shutil.rmtree(build_dir, ignore_errors=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndk", type=Path, required=True, help="Android NDK directory")
    parser.add_argument("--cmake-bin", type=Path, required=True, help="SDK CMake bin directory (cmake, ninja)")
    parser.add_argument("--abi", action="append", choices=ABIS, help="ABI to build (default: all)")
    parser.add_argument("--jni-libs", type=Path, default=DEFAULT_JNI_LIBS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()

    if os.environ.get("G4F_LLAMA", "1") == "0":
        log("G4F_LLAMA=0: skipping llama-server")
        return 0
    source = fetch_source(args.cache)
    for abi in args.abi or ABIS:
        built = build_abi(source, args.cache, abi, args.ndk, args.cmake_bin, args.jobs)
        target = args.jni_libs / abi / OUTPUT_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != built.read_bytes():
            shutil.copyfile(built, target)
            os.chmod(target, 0o755)
        log(abi, f"{target.stat().st_size / 1048576:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
