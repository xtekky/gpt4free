#!/usr/bin/env bash
# Build the Tauri app's Android APK (unsigned) for aarch64, armv7 and x86_64.
#
# Used by the release build (build-packages.yml) and by the cache warm-up on
# main (release-cache.yml), so both compile the same crates with the same
# settings and the warm-up's cache matches what the release build needs.
#
# Needs: cargo-tauri, the Android SDK/NDK (NDK_HOME), Java 17 and the
# Android Rust targets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../apps/g4f-app/src-tauri"

cargo tauri android init --ci
# Generate the launcher icons after `android init` so Tauri writes them into
# gen/android; the desktop bundle icons come from the same g4f.svg.
cargo tauri icon icons/g4f-icon.json
cargo tauri android build --apk --target aarch64 armv7 x86_64
