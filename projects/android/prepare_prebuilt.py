#!/usr/bin/env python3
"""Build the time-saving Android container prebundle.

The old pinned v2 overlay carried a stale ``/opt/g4f-venv`` and no CA store, so
it could not work with the current g4f-go based container. This script builds a
new v4 overlay from the pinned Debian rootfs in ``catalog.json``:

  * the bundled Mozilla CA bundle and profile exports,
  * the small apt packages used by the interactive container,
  * a complete, verified g4f-go CPython runtime (including the API extras),
  * no ``/opt/g4f-venv`` and no Debian Python packages.

The result is a gzip overlay that only contains files added or changed by the
provisioning pass. It is written to ``build/prebuilt``, copied into the APK
assets, and pinned in ``catalog.json``. The Gradle build runs this before the
assets are merged, so a source checkout never needs a committed binary blob.

With ``--desktop-url`` a second overlay with XFCE, TigerVNC and noVNC is built
on top of the first one and pinned under that URL, where the caller has to
publish it. It replaces the dpkg database, so it only fits the base overlay of
the same run; without the option an older pin is therefore removed.

Requirements: Docker with BuildKit and QEMU/binfmt support for the target ABI.
Use ``docker run --privileged --rm tonistiigi/binfmt --install all`` (or the
multiarch/qemu-user-static image) on Linux if an arm64 build fails with
``exec format error``.

Usage:
    python3 prepare_prebuilt.py --abi arm64-v8a
    python3 prepare_prebuilt.py --abi arm64-v8a \\
        --desktop-url https://github.com/xtekky/gpt4free/releases/download/<tag>/<file>.tgz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

from prepare_proot import download

ANDROID_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ANDROID_ROOT.parent.parent
DEFAULT_CATALOG = ANDROID_ROOT / "app/src/main/assets/container/catalog.json"
DEFAULT_OUTPUT_DIR = ANDROID_ROOT / "build/prebuilt"
DEFAULT_ASSET_DIR = ANDROID_ROOT / "app/src/main/assets/container/prebuilt-tgz"
SCRIPTS = ANDROID_ROOT / "app/src/main/assets/container/scripts"
CA_BUNDLE = ANDROID_ROOT / "app/src/main/assets/container/scripts/ca-certificates.crt"

PLATFORMS = {
    "arm64-v8a": "linux/arm64",
    "x86_64": "linux/amd64",
}
G4F_GO_BINARIES = {
    "arm64-v8a": REPO_ROOT / "g4f-go/dist/linux-arm64/g4f-go",
    "x86_64": REPO_ROOT / "g4f-go/dist/linux-amd64/g4f-go",
}

# Paths that must not be captured from the build container: they are either
# bind-mounted from the APK at runtime, host state, or throwaway caches.
EXCLUDED_PREFIXES = (
    "dev/", "proc/", "sys/", "tmp/",
    "g4f-src/", "g4f-bin/", "g4f-scripts/",
    "etc/resolv.conf", "etc/hosts",
    "var/cache/apt/archives/", "var/log/apt/", "root/.cache/",
    "root/.g4f/cache/pip/",
    # The extracted runtime is enough; keep its downloaded archive out of the
    # overlay instead of shipping CPython twice.
    "root/.g4f/python-embed/.g4f-runtime/runtime-",
)

# The app writes its own branded client there (installNovncAssets).
DESKTOP_EXCLUDED = ("usr/share/novnc/",)
# What the app checks before it calls the desktop installed.
DESKTOP_REQUIRED = ("usr/bin/Xvnc", "usr/bin/Xtigervnc", "usr/bin/startxfce4",
                    "usr/bin/xfce4-terminal",
                    "usr/local/bin/g4f-desktop", "var/lib/dpkg/status")

CA_PROFILE = """export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt
export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], cwd: Path | None = None) -> None:
    print("  $ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def excluded(relative: str) -> bool:
    return any(relative == prefix.rstrip("/") or relative.startswith(prefix)
               for prefix in EXCLUDED_PREFIXES)


def copy_desktop_files(context: Path) -> None:
    """The files provision-desktop.sh finds in /g4f-scripts and /g4f-bin.

    Same trees as copySandboxMenuAssets and copyContainerBinAssets in
    app/build.gradle.
    """
    scripts = context / "g4f-scripts"
    scripts.mkdir()
    for name in ("provision-desktop.sh", "install-sandbox-menu.sh", "g4f-desktop"):
        shutil.copy2(SCRIPTS / name, scripts / name)
    menu = REPO_ROOT / "docker/sandbox-menu"
    target = scripts / "sandbox-menu"
    for folder in ("applications", "desktop-directories", "icons"):
        (target / folder).mkdir(parents=True)
    for file in menu.glob("g4f-sandbox-*.desktop"):
        shutil.copy2(file, target / "applications")
    for file in (menu / "desktop-directories").glob("*.directory"):
        shutil.copy2(file, target / "desktop-directories")
    shutil.copy2(menu / "g4f-sandbox-cli.svg", target / "icons")
    shutil.copy2(REPO_ROOT / "docker/g4f.svg",
                 target / "icons/g4f-sandbox-applications.svg")
    shutil.copy2(REPO_ROOT / "projects/remote-desktop/web/icon.svg",
                 target / "icons/g4f-sandbox-remote-desktop.svg")
    shutil.copy2(REPO_ROOT / "bin/install-desktop.sh", context / "install-desktop.sh")
    os.chmod(context / "install-desktop.sh", 0o755)


def prepare_context(context: Path, abi: str, rootfs_archive: Path,
                    config: dict) -> None:
    if context.exists():
        shutil.rmtree(context)
    context.mkdir(parents=True)

    shutil.copy2(rootfs_archive, context / "rootfs.tar.gz")
    shutil.copy2(CA_BUNDLE, context / "ca-certificates.crt")
    (context / "g4f-ca.sh").write_text(CA_PROFILE, encoding="utf-8")

    go_binary = G4F_GO_BINARIES[abi]
    if not go_binary.is_file():
        raise FileNotFoundError(f"missing g4f-go binary: {go_binary}")
    shutil.copy2(go_binary, context / "g4f-go")
    os.chmod(context / "g4f-go", 0o755)

    source = context / "g4f-src"
    source.mkdir()
    shutil.copytree(REPO_ROOT / "g4f", source / "g4f",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(REPO_ROOT / name, source / name)
    for file in REPO_ROOT.glob("*.txt"):
        shutil.copy2(file, source / file.name)
    copy_desktop_files(context)
    packages = " ".join(config["packages"])
    pip_specs = " ".join(config["pip"])
    (context / "Dockerfile").write_text(
        "FROM scratch AS base\n"
        "ADD rootfs.tar.gz /\n"
        "\n"
        "FROM base AS provisioned\n"
        "ARG DEBIAN_FRONTEND=noninteractive\n"
        "COPY ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n"
        "COPY g4f-ca.sh /etc/profile.d/g4f-ca.sh\n"
        "RUN chmod 644 /etc/ssl/certs/ca-certificates.crt /etc/profile.d/g4f-ca.sh\n"
        f"RUN apt-get update -qq && apt-get install -y --no-install-recommends {packages} "
        "&& apt-get clean && rm -rf /var/lib/apt/lists/*\n"
        "COPY g4f-go /g4f-bin/g4f-go\n"
        "COPY g4f-src /g4f-src\n"
        "ENV HOME=/root "
        "SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt "
        "REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt "
        "CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt "
        "GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt "
        "G4F_CONTAINER=1\n"
        "RUN unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH && "
        "/g4f-bin/g4f-go install -e \"/g4f-src[api]\" " + pip_specs + " && "
        "/g4f-bin/g4f-go status\n"
        "\n"
        "FROM provisioned AS desktop\n"
        "COPY install-desktop.sh /g4f-bin/install-desktop.sh\n"
        "COPY g4f-scripts /g4f-scripts\n"
        "RUN G4F_DESKTOP_REPAIR=0 sh /g4f-scripts/provision-desktop.sh "
        "&& apt-get clean && rm -rf /var/lib/apt/lists/*\n",
        encoding="utf-8",
    )


def extract_rootfs(archive: Path, destination: Path) -> None:
    """Unpack an exported stage, without what the overlay leaves out anyway."""
    with tarfile.open(archive) as tar:
        members = []
        for member in tar:
            if member.isdev() or excluded(member.name.removeprefix("./")):
                continue
            if not member.isdir():
                member.mode &= 0o777  # No setuid programs in the overlay.
            members.append(member)
        # Our own build output: keep absolute links and all other modes.
        if hasattr(tarfile, "fully_trusted_filter"):
            tar.extraction_filter = tarfile.fully_trusted_filter
        tar.extractall(destination, members=members)


def build_stage(context: Path, stage: str, destination: Path, platform: str) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    # Not type=local: it transfers every file on its own, and for the desktop
    # stage that hung forever at "copying files" on GitHub's ARM runners.
    archive = destination.with_name(destination.name + ".tar")
    try:
        run([
            "docker", "buildx", "build",
            "--platform", platform,
            "--target", stage,
            "--output", "type=tar,dest=" + str(archive),
            str(context),
        ])
        extract_rootfs(archive, destination)
    finally:
        archive.unlink(missing_ok=True)


def snapshot(root: Path) -> dict[str, tuple[str, object, int]]:
    """Map relative path -> (kind, content/target, mode) for a rootfs tree."""
    result: dict[str, tuple[str, object, int]] = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if excluded(relative):
            continue
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        if path.is_symlink():
            result[relative] = ("link", os.readlink(path), mode)
        elif path.is_dir():
            result[relative] = ("dir", None, mode)
        elif path.is_file():
            result[relative] = ("file", sha256_file(path), mode)
        # Sockets/devices are host artifacts from the export and cannot be
        # represented in an overlay; skip them.
    return result


def stage_overlay(base: Path, provisioned: Path, staging: Path,
                  skip: tuple[str, ...] = ()) -> None:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    original = snapshot(base)
    changed = snapshot(provisioned)
    count = 0
    for relative, meta in sorted(changed.items()):
        if original.get(relative) == meta or relative.startswith(skip):
            continue
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source = provisioned / relative
        kind, value, mode = meta
        if kind == "link":
            os.symlink(str(value), target)
        elif kind == "dir":
            target.mkdir(exist_ok=True)
            os.chmod(target, mode)
        else:
            shutil.copy2(source, target)
            os.chmod(target, mode)
        count += 1
    if count == 0:
        raise ValueError("provisioning produced no overlay files")
    print(f"  overlay contains {count} added/changed paths", flush=True)


def write_archive(staging: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", compresslevel=9) as archive:
        for path in sorted(staging.rglob("*")):
            relative = path.relative_to(staging).as_posix()
            info = archive.gettarinfo(str(path), arcname=relative)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if path.is_symlink():
                info.type = tarfile.SYMTYPE
                info.linkname = os.readlink(path)
                info.size = 0
                archive.addfile(info)
            elif path.is_dir():
                info.type = tarfile.DIRTYPE
                info.size = 0
                archive.addfile(info)
            elif path.is_file():
                with path.open("rb") as handle:
                    archive.addfile(info, handle)


def pin_catalog(catalog_path: Path, config: dict, asset: dict, abi: str,
                desktop: dict | None = None) -> None:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog["g4f"]["prebuilt"] = {
        "url": config["url"],
        "version": config["version"],
        "sha256": asset["sha256"],
        "bytes": asset["bytes"],
    }
    catalog["g4f"]["prebuilt_abi"] = abi
    catalog["g4f"]["desktop_prebuilt"] = desktop
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(abi: str, catalog_path: Path, output_dir: Path, asset_dir: Path,
            update_catalog: bool, copy_assets: bool, desktop_url: str = "") -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    config = catalog["g4f"]["prebuilt_build"]
    rootfs = catalog["distribution"]["rootfs"][abi]
    filename = config["url"].rsplit("/", 1)[-1]
    output = output_dir / f"{filename}.{abi}"

    rootfs_archive = output_dir / "cache" / filename
    data = download(rootfs["url"], rootfs_archive, rootfs["sha256"])
    if len(data) != rootfs["bytes"]:
        raise ValueError(f"rootfs size mismatch: expected {rootfs['bytes']}, got {len(data)}")

    work = output_dir / "work" / abi
    prepare_context(work / "context", abi, rootfs_archive, config)
    platform = PLATFORMS[abi]
    print(f"Building base and provisioned rootfs for {abi} ({platform})", flush=True)
    build_stage(work / "context", "base", work / "base", platform)
    build_stage(work / "context", "provisioned", work / "provisioned", platform)
    stage_overlay(work / "base", work / "provisioned", work / "overlay")
    write_archive(work / "overlay", output)

    asset = {"sha256": sha256_file(output), "bytes": output.stat().st_size}
    print(f"prepared {output} ({asset['bytes']} bytes, sha256 {asset['sha256']})", flush=True)

    desktop = None
    if desktop_url:
        build_stage(work / "context", "desktop", work / "desktop", platform)
        stage_overlay(work / "provisioned", work / "desktop",
                      work / "desktop-overlay", DESKTOP_EXCLUDED)
        missing = [name for name in DESKTOP_REQUIRED
                   if not os.path.lexists(work / "desktop-overlay" / name)]
        if missing:
            raise ValueError(f"desktop overlay incomplete: {', '.join(missing)}")
        desktop_output = output_dir / desktop_url.rsplit("/", 1)[-1]
        write_archive(work / "desktop-overlay", desktop_output)
        desktop = {"url": desktop_url, "sha256": sha256_file(desktop_output),
                   "bytes": desktop_output.stat().st_size}
        print(f"prepared {desktop_output} ({desktop['bytes']} bytes, "
              f"sha256 {desktop['sha256']})", flush=True)

    if copy_assets:
        asset_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, asset_dir / filename)
        print(f"copied overlay to {asset_dir / filename}", flush=True)
    if update_catalog:
        pin_catalog(catalog_path, config, asset, abi, desktop)
        print(f"pinned {config['url']} ({abi}) in {catalog_path}", flush=True)
    return asset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abi", choices=sorted(PLATFORMS), default="arm64-v8a")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSET_DIR)
    parser.add_argument("--desktop-url", default="",
                        help="also build the desktop overlay, to be published at this URL")
    parser.add_argument("--no-update-catalog", action="store_true")
    parser.add_argument("--no-copy-assets", action="store_true")
    args = parser.parse_args()

    if not CA_BUNDLE.is_file():
        raise FileNotFoundError(f"missing CA bundle: {CA_BUNDLE} (run prepare_ca_bundle.py)")
    prepare(args.abi, args.catalog, args.output_dir, args.assets,
            not args.no_update_catalog, not args.no_copy_assets, args.desktop_url)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError,
            subprocess.CalledProcessError, tarfile.TarError) as error:
        print(f"prepare_prebuilt.py: {error}", file=sys.stderr)
        raise SystemExit(1)
