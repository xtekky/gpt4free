#!/usr/bin/env python3
"""Refresh the CA bundle shipped inside the Android container APK.

The pinned Debian rootfs has no /etc/ssl/certs store, and the old prebuilt
overlay only carried a Python venv. Without a bundled trust store, g4f-go's
first HTTPS download (CPython), pip and requests all fail before apt can
install ca-certificates. This script copies certifi's Mozilla root bundle into
the APK assets so ContainerManager can install it into every container.

Usage:
    python3 prepare_ca_bundle.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ANDROID_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ANDROID_ROOT / "app/src/main/assets/container/scripts/ca-certificates.crt"
FALLBACK_BUNDLES = (
    Path("/etc/ssl/certs/ca-certificates.crt"),
    Path("/etc/pki/tls/certs/ca-bundle.crt"),
)


def source_bundle() -> Path:
    """Locate a Mozilla CA bundle on the build host."""
    candidates = []
    try:
        import certifi
    except ImportError:
        pass
    else:
        candidates.append(Path(certifi.where()))
    candidates.extend(FALLBACK_BUNDLES)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("no CA bundle found (install certifi or ca-certificates)")


def write_bundle(source: Path, output: Path) -> None:
    data = source.read_bytes()
    if data.count(b"-----BEGIN CERTIFICATE-----") < 20:
        raise ValueError(f"{source} is not a CA bundle")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)


def main() -> int:
    source = source_bundle()
    write_bundle(source, DEFAULT_OUTPUT)
    print(f"prepared CA bundle from {source} -> {DEFAULT_OUTPUT}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"prepare_ca_bundle.py: {error}", file=sys.stderr)
        raise SystemExit(1)
