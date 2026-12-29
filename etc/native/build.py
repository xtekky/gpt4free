#!/usr/bin/env python3
"""Build the native g4f binary with pyaot (https://github.com/hlohaus/pyaot).

One multi-call executable (etc/native/g4f_native.py) provides the g4f CLI,
remote desktop and the console tools.  With --native all (the default),
g4f, tools, remote_desktop and every pure-Python package of the bundle
(requirements-bundle.txt and its dependencies) are compiled to native
code.  A package pyaot cannot compile is dropped automatically (a fast
front-end probe finds it) and runs in the embedded CPython instead;
native-skip.txt lists the known ones so the probe does not rediscover
them on every build.  Native extension modules (.so/.pyd) always load
in the embedded CPython, from the bundle.

Two layouts, chosen with --layout:

  static   One self-contained file: libpython linked statically, standard
           library and packages in the appended bundle (pyaot
           --static-python).  Needs a gcc-built static libpython
           (libpythonX.Y-pic.a, e.g. Debian/Ubuntu libpythonX.Y-dev) and
           libz.a.  Linux.
  runtime  The bundled executable (pyaot --bundle) shipped inside the
           Python runtime it was built with (python-build-standalone
           install_only tree): bin/g4f next to lib/libpythonX.Y on
           Linux/macOS, g4f.exe next to pythonXY.dll on Windows.  Works
           wherever only a shared libpython exists (macOS, Windows).

Run it with the build interpreter: the Python whose libpython the binary
embeds, with this checkout installed (`pip install ".[slim]"
./projects/remote-desktop`, or pass --install).

    python etc/native/build.py --layout static --pyaot ../pyaot
    python etc/native/build.py --layout runtime --pyaot ../pyaot
    python etc/native/build.py --with litellm --pyaot ../pyaot

Output: dist-native/g4f-<version>-<platform>.tar.gz (.zip on Windows),
plus the bare executable in dist-native/.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
IS_WINDOWS = sys.platform.startswith("win")
IS_MACOS = sys.platform == "darwin"

# Runtime-layout pruning: never needed by the binary.
RUNTIME_PRUNE = ("test", "tests", "idlelib", "tkinter", "turtledemo",
                 "ensurepip", "lib2to3", "__phello__", "site-packages")


def log(msg: str) -> None:
    print(f"[native] {msg}", flush=True)


def platform_tag(target: str | None = None) -> str:
    machine = (target.split("-")[0] if target else platform.machine()).lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    system = "windows" if IS_WINDOWS else "macos" if IS_MACOS else "linux"
    return f"{system}-{machine}"


def g4f_version() -> str:
    if os.environ.get("G4F_VERSION"):
        return os.environ["G4F_VERSION"]
    try:
        from importlib.metadata import version
        return version("g4f")
    except Exception:
        return "0.0.0-dev"


def run(cmd: list[str], **kwargs) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


#: Optional parts (--with NAME): bundled in addition to
#: requirements-bundle.txt, from requirements-NAME.txt, and never compiled.
OPTIONAL_PARTS = {"litellm": ["litellm[proxy]"]}


def install_checkout(parts: list[str]) -> None:
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", f"{REPO}[slim]",
         str(REPO / "projects" / "remote-desktop"),
         *(req for part in parts for req in OPTIONAL_PARTS[part])])


def bundle_requirements(parts: list[str], workdir: Path) -> Path:
    """The requirements file to bundle, with the optional parts."""
    base = HERE / "requirements-bundle.txt"
    if not parts:
        return base
    merged = workdir / "requirements-bundle.txt"
    files = [base, *(HERE / f"requirements-{part}.txt" for part in parts)]
    merged.write_text("\n".join(path.read_text() for path in files))
    return merged


FIRST_PARTY = {
    "g4f": REPO / "g4f",
    "tools": REPO / "tools",
    "remote_desktop": REPO / "projects" / "remote-desktop" / "remote_desktop",
}
#: Distributions whose packages are first-party (staged from this checkout).
FIRST_PARTY_DISTS = {"g4f", "g4f-remote-desktop"}


def bundled_packages(pyaot: Path) -> dict[str, Path]:
    """Top-level Python packages (and single-file modules) of the bundled
    third-party distributions: requirements-bundle.txt resolved with
    pyaot's own resolver, so this is exactly what the bundle holds."""
    sys.path.insert(0, str(pyaot))
    try:
        from pyaot import bundle as pyaot_bundle
    finally:
        sys.path.pop(0)
    reqs = pyaot_bundle.parse_requirements_file(HERE / "requirements-bundle.txt")
    dists = pyaot_bundle.resolve_distributions(reqs)
    found: dict[str, Path] = {}
    for key, dist in sorted(dists.items()):
        if key in FIRST_PARTY_DISTS:
            continue
        for f in dist.files or []:
            parts = f.parts
            if not parts or parts[0] in ("..", "bin") or not str(f).endswith(".py") \
                    or parts[0].endswith((".dist-info", ".data", ".egg-info")):
                continue
            if len(parts) == 1:
                name, path = parts[0][:-3], Path(dist.locate_file(f))
            else:
                name, path = parts[0], Path(dist.locate_file(parts[0]))
            if name.isidentifier() and name not in found and name not in FIRST_PARTY:
                found[name] = path
    return found


def native_skip() -> set[str]:
    path = HERE / "native-skip.txt"
    if not path.is_file():
        return set()
    return {line.split("#", 1)[0].strip() for line in path.read_text().splitlines()} - {""}


def stage_one(name: str, src: Path, workdir: Path) -> Path:
    dst = workdir / (src.name if src.is_file() else name)
    if IS_WINDOWS:
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    return dst


def unstage(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def stage(mode: str, native: list[str], workdir: Path, pyaot: Path) -> tuple[Path, dict[str, Path]]:
    """Entry program + the packages compiled natively next to it (pyaot
    compiles local modules; the others stay foreign and come from the
    bundle).  Returns the entry and the staged third-party packages."""
    entry = workdir / "g4f_native.py"
    # Stamp the build version into the entry point: the bundle carries
    # no dist-info metadata and no .git, so at runtime
    # g4f.version.utils.current_version found nothing and the server
    # banner read "[g4f v-None]". G4F_VERSION is the documented
    # runtime override (setup.py/pyproject use it at build time too).
    entry.write_text(
        "import os as _os\n"
        f"_os.environ.setdefault('G4F_VERSION', {g4f_version()!r})\n"
        + (HERE / "g4f_native.py").read_text()
    )
    third_party: dict[str, Path] = {}
    if mode != "compiled":
        return entry, third_party
    names = list(native)
    if "all" in names:
        names = [n for n in names if n != "all"]
        names += [n for n in FIRST_PARTY if n not in names]
        skip = native_skip()
        for name, src in bundled_packages(pyaot).items():
            if name in skip:
                log(f"native: {name} stays Python (native-skip.txt)")
            elif name not in names:
                names.append(name)
                third_party[name] = src
    for name in names:
        if name in FIRST_PARTY:
            stage_one(name, FIRST_PARTY[name], workdir)
        elif name in third_party:
            third_party[name] = stage_one(name, third_party[name], workdir)
        else:
            sys.exit(f"--native: unknown package {name!r}")
    return entry, third_party


def probe(cmd_base: list, entry: Path, staged: dict[str, Path], env: dict, cwd: str) -> list[str]:
    """Front-end-only compiles (no C compiler: seconds, not minutes) until
    the staged set compiles; each failure in a third-party package
    unstages that package so it runs in the embedded CPython instead.
    Returns the dropped package names."""
    import re
    dropped: list[str] = []
    while True:
        result = subprocess.run([str(c) for c in cmd_base] + ["--emit-c", "-"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, env=env, cwd=cwd)
        if result.returncode == 0:
            return dropped
        err = (result.stderr.strip().splitlines() or ["?"])[-1]
        m = re.search(r"pyaot: error: (.+?\.py)(?::|$)", err)
        culprit = None
        if m:
            failing = os.path.realpath(m.group(1))
            for name, path in staged.items():
                root = os.path.realpath(path)
                if failing == root or failing.startswith(root + os.sep):
                    culprit = name
                    break
        if culprit is None:
            if not staged:
                sys.exit(f"pyaot cannot compile the first-party code:\n{result.stderr[-4000:]}")
            # An error in first-party code can come from the types a
            # compiled dependency now exposes: fall back to compiling
            # first-party code only.
            log(f"native: first-party error with dependencies compiled ({err[:200]}); "
                f"dropping all {len(staged)} third-party packages")
            for name in list(staged):
                unstage(staged.pop(name))
                dropped.append(name)
            continue
        log(f"native: {culprit} stays Python: {err[:200]}")
        unstage(staged.pop(culprit))
        dropped.append(culprit)


def build(args: argparse.Namespace, out_exe: Path) -> None:
    pyaot = Path(args.pyaot).resolve()
    if not (pyaot / "pyaot" / "__main__.py").is_file():
        sys.exit(f"pyaot not found in {pyaot} (pass --pyaot)")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(pyaot), env.get("PYTHONPATH")]))
    if args.layout == "runtime" and not IS_WINDOWS:
        # bin/g4f loads lib/libpythonX.Y next to it, like the runtime's
        # own python3 executable.
        origin = "@executable_path" if IS_MACOS else "$ORIGIN"
        env["PYAOT_EXTRA_LDFLAGS"] = (env.get("PYAOT_EXTRA_LDFLAGS", "")
                                      + f" -Wl,-rpath,{origin}/../lib").strip()
    with tempfile.TemporaryDirectory(prefix="g4f-native-") as tmp:
        entry, staged = stage(args.mode, args.native, Path(tmp), pyaot)
        excludes = []
        for module in args.exclude_module:
            excludes += ["--exclude-module", module]
        if staged:
            log(f"native: probing {len(staged)} bundled packages: {', '.join(sorted(staged))}")
            probe_cmd = [sys.executable, "-m", "pyaot", entry, "--ffi", *excludes]
            dropped = probe(probe_cmd, entry, staged, env, tmp)
            log(f"native: compiling {len(staged)} bundled packages natively"
                + (f"; {len(dropped)} stay Python: {', '.join(sorted(dropped))}" if dropped else ""))
        cmd = [sys.executable, "-m", "pyaot", entry, "-o", out_exe, args.opt,
               "--bundle-requirements", bundle_requirements(args.parts, Path(tmp)),
               "--prewarm-file", HERE / "prewarm_rsa.py", *excludes]
        cmd += ["--static-python"] if args.layout == "static" else ["--bundle"]
        if not args.keep_sources:
            # Bytecode only: drops the bundled .py (and the duplicate
            # __pycache__ copy); tracebacks lose their source lines.
            cmd.append("--bundle-sourceless")
        if args.mode == "ffi-only":
            cmd.append("--ffi-only")
        if args.cc:
            cmd += ["--cc", args.cc]
        if args.target:
            cmd += ["--target", args.target]
        if args.sysroot:
            cmd += ["--sysroot", args.sysroot]
        if args.target_python_config:
            cmd += ["--target-python-config", args.target_python_config]
        run(cmd, env=env, cwd=tmp)


def runtime_tree(dest: Path, exe: Path) -> None:
    """Copy the build interpreter's runtime (minus site-packages: the
    packages are in the bundle) and put the executable in it."""
    prefix = Path(sys.base_prefix)
    def ignore(directory: str, names: list[str]) -> list[str]:
        return [n for n in names if n in RUNTIME_PRUNE or n == "__pycache__"
                or n.endswith((".pdb", ".a")) or n.startswith("libtcl") or n.startswith("libtk")]
    shutil.copytree(prefix, dest, ignore=ignore, symlinks=True)
    if IS_WINDOWS:
        target = dest / exe.name
    else:
        target = dest / "bin" / exe.name
        for script in (dest / "bin").iterdir():
            # Drop the interpreter entry points (pip, idle, python3-config, ...)
            if script.name.startswith(("pip", "idle", "pydoc", "2to3")) or script.name.endswith("-config"):
                script.unlink()
    shutil.copy2(exe, target)
    if not IS_WINDOWS:
        # Top-level launcher so the archive is used like the static build.
        launcher = dest / "g4f"
        launcher.write_text('#!/bin/sh\nexec "$(dirname "$0")/bin/g4f" "$@"\n')
        launcher.chmod(0o755)


def archive(src: Path, out: Path) -> Path:
    if IS_WINDOWS:
        out = out.with_name(out.name + ".zip")  # not with_suffix: versions have dots
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for path in sorted(src.rglob("*")):
                zf.write(path, path.relative_to(src.parent))
    else:
        out = out.with_name(out.name + ".tar.gz")  # not with_suffix: versions have dots
        with tarfile.open(out, "w:gz") as tf:
            tf.add(src, arcname=src.name)
    return out


def smoke_test(exe: Path, runner: list[str] | None = None) -> None:
    """The binary must start and every tool must answer --help."""
    env = dict(os.environ)
    env.setdefault("PYAOT_BUNDLE_CACHE", str(exe.parent / ".bundle-cache"))
    for argv in (["--version"], ["remote-desktop", "--help"], ["anondrop", "--help"],
                 ["docs-publish", "--help"], ["api", "--help"]):
        log(f"smoke: {exe.name} {' '.join(argv)}")
        result = subprocess.run([*(runner or []), str(exe), *argv], env=env, capture_output=True,
                                text=True, timeout=300)
        if result.returncode != 0:
            sys.exit(f"smoke test failed: {argv}\n{result.stdout}\n{result.stderr}")
        first = (result.stdout.strip().splitlines() or [""])[0]
        if argv == ["--version"] and ("None" in first or "unknown" in first):
            sys.exit(f"smoke test failed: version not stamped: {first!r}")
        log(f"  ok: {first[:100]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--layout", choices=("static", "runtime"),
                        default="runtime" if IS_WINDOWS or IS_MACOS else "static")
    parser.add_argument("--mode", choices=("compiled", "ffi-only"), default="compiled",
                        help="compiled: g4f compiled to native code; ffi-only: "
                             "every module runs in the embedded CPython (fast build)")
    parser.add_argument("--native", default="all",
                        help="comma-separated packages compiled natively in "
                             "compiled mode: g4f, tools, remote_desktop, or "
                             "all (those three plus every bundled "
                             "pure-Python package that compiles)")
    parser.add_argument("--pyaot", default=os.environ.get("PYAOT_DIR", str(REPO.parent / "pyaot")))
    parser.add_argument("--out", default=str(REPO / "dist-native"))
    parser.add_argument("--opt", default="-O2")
    parser.add_argument("--cc", help="C compiler (default: pyaot's choice)")
    parser.add_argument("--exclude-module", action="append",
                        default=["markitdown", "pandas"],
                        help="modules treated as missing so optional fallbacks run")
    parser.add_argument("--with", dest="parts", action="append", default=[],
                        choices=sorted(OPTIONAL_PARTS),
                        help="also bundle an optional part; litellm: the LiteLLM "
                             "proxy (G4F_LITELLM=1), much larger; experimental, "
                             "the proxy does not start yet")
    parser.add_argument("--install", action="store_true",
                        help="pip install this checkout (+ remote desktop) first")
    parser.add_argument("--no-smoke", action="store_true", help="skip the smoke test")
    parser.add_argument("--keep-sources", action="store_true",
                        help="bundle .py sources too (default: bytecode only, smaller)")
    # Cross builds (see pyaot's "Cross aarch64 recipe"): target-arch
    # wheels must shadow the host ones on PYTHONPATH.
    parser.add_argument("--target", help="cross-compile for this triple, e.g. aarch64-linux-gnu")
    parser.add_argument("--sysroot", help="target sysroot for --target")
    parser.add_argument("--target-python-config",
                        help="the target's python3.X-config, e.g. aarch64-linux-gnu-python3.12-config")
    parser.add_argument("--smoke-runner", default="",
                        help="command prefix for the smoke test, e.g. qemu-aarch64")
    args = parser.parse_args()
    args.native = [n.strip() for n in args.native.split(",") if n.strip()]

    if args.install:
        install_checkout(args.parts)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "-".join(["g4f", *args.parts, g4f_version(), platform_tag(args.target)])
    runner = args.smoke_runner.split()
    exe = out_dir / ("g4f.exe" if IS_WINDOWS else "g4f")
    log(f"building {name} ({args.layout}, {args.mode}) with Python "
        f"{sysconfig.get_python_version()} from {sys.base_prefix}")
    build(args, exe)
    if args.layout == "static":
        if not args.no_smoke:
            smoke_test(exe, runner)
        package = out_dir / name
        package.mkdir(exist_ok=True)
        shutil.copy2(exe, package / exe.name)
        result = archive(package, out_dir / name)
        shutil.rmtree(package)
    else:
        package = out_dir / name
        if package.exists():
            shutil.rmtree(package)
        runtime_tree(package, exe)
        if not args.no_smoke:
            smoke_test(package / exe.name if IS_WINDOWS else package / "bin" / exe.name, runner)
        result = archive(package, out_dir / name)
        shutil.rmtree(package)
    log(f"wrote {result} ({result.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
