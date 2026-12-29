#!/usr/bin/env python3
"""Build the optional Debian trixie desktop overlay for the Android container.

``g4f.desktop_prebuilt`` in ``catalog.json`` has been null since the
bookworm -> trixie container upgrade: the old
``g4f-bookworm-desktop-v2.tar.gz`` release asset must not extract over a
Debian 13 rootfs, so Desktop falls back to apt provisioning on the phone
(276 extra packages, every maintainer script under PRoot -- including the
novnc postinst whose groupadd/useradd account locks fail there).

This script is the desktop counterpart of ``prepare_prebuilt.py``. It
builds three Docker stages from the pinned trixie rootfs in
``catalog.json``:

  * ``rootfs``  -- the pinned rootfs, untouched,
  * ``base``    -- rootfs + ``g4f.base_packages`` (what the bundled v4
    base overlay already installed on the phone),
  * ``desktop`` -- base + ``g4f.desktop_packages`` (xfce4,
    tigervnc-standalone-server, novnc, dbus-x11, procps).

The overlay is the file-level diff of ``desktop`` against ``base``, i.e.
exactly what extraction over rootfs + base overlay must add or replace:
the desktop binaries/libraries, the dpkg database recording base *and*
desktop packages as installed, /etc/passwd + /etc/group with the ``nova``
user/group the novnc postinst created here (real root, no PRoot lock
emulation), the ld.so cache, icon/mime/font caches and alternatives
links. Apt lists/archives, account locks and the dbus machine-id are
stripped so nothing stale or per-build-identical ships to phones.

Unlike the base overlay this archive is NOT bundled in the APK: Desktop
is opt-in, so it stays a pinned GitHub release asset that
``ContainerManager`` downloads (SHA-256 + size verified) only when the
user checks Desktop, exactly like the bookworm desktop overlay was.
Publishing is therefore a separate, manual step:

    # 1. build (native arm64 runner, or x86 with QEMU/binfmt):
    python3 prepare_desktop_prebuilt.py --abi arm64-v8a
    # 2. upload build/prebuilt/g4f-trixie-desktop-v1.tar.gz to a release
    #    (needs a human-approved `gh release upload <tag> ...`),
    # 3. pin the published asset in catalog.json:
    python3 prepare_desktop_prebuilt.py --abi arm64-v8a \\
        --pin-release-tag <tag>

Step 3 only rewrites ``g4f.desktop_prebuilt`` /
``g4f.desktop_prebuilt_abi`` from the already-built archive; it does not
rebuild. The ABI pin matters: ``ContainerCatalog`` must not extract an
arm64 desktop overlay on an x86_64 device (the base overlay has had this
guard via ``prebuilt_abi``; the desktop overlay previously had none).

Requirements: Docker with BuildKit and QEMU/binfmt support for the target
ABI, same as ``prepare_prebuilt.py``. The arm64 build belongs on a native
arm64 runner (android.yml's prebundle job already is one); under QEMU the
xfce maintainer scripts are slow but work.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from prepare_prebuilt import (
    ANDROID_ROOT,
    CA_BUNDLE,
    DEFAULT_CATALOG,
    DEFAULT_OUTPUT_DIR,
    PLATFORMS,
    build_stage,
    sha256_file,
    stage_overlay,
    write_archive,
)
from prepare_proot import download

DESKTOP_FILENAME = "g4f-trixie-desktop-v1.tar.gz"
RELEASE_URL = ("https://github.com/xtekky/gpt4free/releases/download/"
               "{tag}/" + DESKTOP_FILENAME)

# Verification run inside the desktop stage before it is diffed: the
# overlay must never ship a dpkg database claiming packages whose
# binaries are missing (the "Desktop setup failed (exit 0)" class), a
# bookworm userland, or a novnc install without its nova user/group.
VERIFY = (
    "set -eu; "
    ". /etc/os-release; [ \"$VERSION_ID\" = 13 ]; "
    "test -x /usr/bin/Xvnc; test -x /usr/bin/startxfce4; "
    "getent passwd nova >/dev/null; getent group nova >/dev/null; "
    "for p in {packages}; do "
    "  [ \"$(dpkg-query -W -f='${{Status}}' \"$p\")\" = "
    "'install ok installed' ] || {{ echo \"not installed: $p\"; exit 1; }}; "
    "done"
)

# Strip build-host state that must not ship: stale apt lists expire and
# break the phone's first apt-get update, account locks wedge groupadd,
# and every phone must not share one dbus machine-id.
CLEANUP = (
    "apt-get clean; "
    "rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb "
    "/var/log/apt/* /var/log/dpkg.log; "
    "rm -f /etc/.pwd.lock /etc/passwd.lock /etc/group.lock "
    "/etc/shadow.lock /etc/gshadow.lock /etc/subuid.lock "
    "/etc/subgid.lock /etc/passwd.[0-9]* /etc/group.[0-9]* "
    "/etc/shadow.[0-9]* /etc/gshadow.[0-9]*; "
    ": > /etc/machine-id; rm -f /var/lib/dbus/machine-id"
)


def prepare_context(context: Path, rootfs_archive: Path,
                    base_packages: list[str],
                    desktop_packages: list[str]) -> None:
    if context.exists():
        shutil.rmtree(context)
    context.mkdir(parents=True)
    shutil.copy2(rootfs_archive, context / "rootfs.tar.gz")
    shutil.copy2(CA_BUNDLE, context / "ca-certificates.crt")
    base = " ".join(base_packages)
    desktop = " ".join(desktop_packages)
    (context / "Dockerfile").write_text(
        "FROM scratch AS rootfs\n"
        "ADD rootfs.tar.gz /\n"
        "\n"
        "FROM rootfs AS base\n"
        "ARG DEBIAN_FRONTEND=noninteractive\n"
        "COPY ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n"
        "RUN chmod 644 /etc/ssl/certs/ca-certificates.crt\n"
        f"RUN apt-get update -qq && apt-get install -y "
        f"--no-install-recommends {base} "
        "&& apt-get clean && rm -rf /var/lib/apt/lists/*\n"
        "\n"
        "FROM base AS desktop\n"
        "ARG DEBIAN_FRONTEND=noninteractive\n"
        f"RUN apt-get update -qq && apt-get install -y "
        f"--no-install-recommends {desktop}\n"
        f"RUN {VERIFY.format(packages=desktop)}\n"
        f"RUN {CLEANUP}\n",
        encoding="utf-8",
    )


def pin_catalog(catalog_path: Path, asset: dict, abi: str, tag: str) -> None:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog["g4f"]["desktop_prebuilt"] = {
        "url": RELEASE_URL.format(tag=tag),
        "sha256": asset["sha256"],
        "bytes": asset["bytes"],
    }
    catalog["g4f"]["desktop_prebuilt_abi"] = abi
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")


def prepare(abi: str, catalog_path: Path, output_dir: Path) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    rootfs = catalog["distribution"]["rootfs"][abi]
    output = output_dir / f"{DESKTOP_FILENAME}.{abi}"

    rootfs_archive = output_dir / "cache" / f"rootfs-{abi}.tar.gz"
    data = download(rootfs["url"], rootfs_archive, rootfs["sha256"])
    if len(data) != rootfs["bytes"]:
        raise ValueError(
            f"rootfs size mismatch: expected {rootfs['bytes']}, got {len(data)}")

    work = output_dir / "work" / f"desktop-{abi}"
    prepare_context(work / "context", rootfs_archive,
                    catalog["g4f"]["base_packages"],
                    catalog["g4f"]["desktop_packages"])
    platform = PLATFORMS[abi]
    print(f"Building base and desktop rootfs for {abi} ({platform})",
          flush=True)
    build_stage(work / "context", "base", work / "base", platform)
    build_stage(work / "context", "desktop", work / "desktop", platform)
    stage_overlay(work / "base", work / "desktop", work / "overlay")
    write_archive(work / "overlay", output)
    # The release asset name carries no ABI suffix; the catalog pin does.
    shutil.copy2(output, output_dir / DESKTOP_FILENAME)

    asset = {"sha256": sha256_file(output), "bytes": output.stat().st_size}
    print(f"prepared {output_dir / DESKTOP_FILENAME} "
          f"({asset['bytes']} bytes, sha256 {asset['sha256']})", flush=True)
    return asset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abi", choices=sorted(PLATFORMS),
                        default="arm64-v8a")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pin-release-tag",
                        help="pin the already-built archive in catalog.json "
                             "as this release tag's asset (no rebuild)")
    args = parser.parse_args()

    if args.pin_release_tag:
        archive = args.output_dir / f"{DESKTOP_FILENAME}.{args.abi}"
        if not archive.is_file():
            raise FileNotFoundError(
                f"missing built overlay: {archive} (build it first)")
        asset = {"sha256": sha256_file(archive),
                 "bytes": archive.stat().st_size}
        pin_catalog(args.catalog, asset, args.abi, args.pin_release_tag)
        print(f"pinned {RELEASE_URL.format(tag=args.pin_release_tag)} "
              f"({args.abi}) in {args.catalog}", flush=True)
        return 0

    if not CA_BUNDLE.is_file():
        raise FileNotFoundError(
            f"missing CA bundle: {CA_BUNDLE} (run prepare_ca_bundle.py)")
    prepare(args.abi, args.catalog, args.output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError,
            subprocess.CalledProcessError, tarfile.TarError) as error:
        print(f"prepare_desktop_prebuilt.py: {error}", file=sys.stderr)
        raise SystemExit(1)
