#!/usr/bin/env bash
# Cross-compile the g4f-rs CLI for every release target (cargo-zigbuild).
#
# Used by the release build (build-packages.yml) and by the cache warm-up on
# main (release-cache.yml): both must build exactly the same things, or the
# cache the warm-up saves would not match what the release build needs.
#
# Needs: cargo-zigbuild, zig, the Rust targets, and a macOS SDK for the
# darwin targets (installed into /opt/macos-sdk unless SDKROOT is set).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ -z "${SDKROOT:-}" ]; then
  export SDKROOT=/opt/macos-sdk/MacOSX11.3.sdk
  if [ ! -d "$SDKROOT" ]; then
    sudo mkdir -p /opt/macos-sdk
    curl -sSL "https://github.com/phracker/MacOSX-SDKs/releases/download/11.3/MacOSX11.3.sdk.tar.xz" \
      | sudo tar -xJ -C /opt/macos-sdk
  fi
fi
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
# Zig treats mimalloc's __DATE__/__TIME__ use as an error on Windows.
export CFLAGS_x86_64_pc_windows_gnu="${CFLAGS_x86_64_pc_windows_gnu:--Wno-error=date-time}"

for target in \
  x86_64-unknown-linux-gnu \
  aarch64-unknown-linux-gnu \
  x86_64-apple-darwin \
  aarch64-apple-darwin \
  x86_64-pc-windows-gnu; do
  cargo zigbuild --release --target "$target" -p g4f-cli
done
