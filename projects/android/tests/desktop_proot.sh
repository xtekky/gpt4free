#!/usr/bin/env bash
# Install and start the app's desktop without a phone.
#
# Runs the scripts the app runs after "Desktop" + "Install", in the pinned
# Debian rootfs for this machine (x86_64 or arm64), with the app's PRoot arguments, as a normal user in a
# Docker container. Not covered: the Android UI and kernel limits, and the
# libg4f_linkfix shim (see desktop_device.py for a real device or Waydroid).
#
#   projects/android/tests/desktop_proot.sh [output-dir [base.tgz desktop.tgz]]
#
# With the two overlays of prepare_prebuilt.py --desktop-url it unpacks those,
# like the app of a release, instead of running the setup scripts.
#
# Needs Docker, python3 (certifi) and g4f-go/dist/linux-<arch>/g4f-go.
# Logs and a screenshot of the desktop end up in the output directory.
set -euo pipefail

android="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$android/../.." && pwd)"
assets="$android/app/src/main/assets/container"
out="$(mkdir -p "${1:-$android/build/desktop-test}" && cd "${1:-$android/build/desktop-test}" && pwd)"
overlays=()
if [ $# -gt 1 ]; then
    overlays=(-v "$(realpath "$2"):/overlays/base.tgz" -v "$(realpath "$3"):/overlays/desktop.tgz")
fi
case "$(uname -m)" in
    x86_64) abi=x86_64 go=linux-amd64 ;;
    aarch64|arm64) abi=arm64-v8a go=linux-arm64 ;;
    *) echo "unsupported machine: $(uname -m)" >&2; exit 1 ;;
esac
stage="$(mktemp -d)"
name="g4f-desktop-test-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$stage"' EXIT

echo "== preparing the files the app would copy"
( cd "$android"
  [ -s "$assets/scripts/ca-certificates.crt" ] || python3 prepare_ca_bundle.py
  python3 prepare_novnc.py
  python3 prepare_curl.py --abi "$abi" )
mkdir -p "$stage/scripts/sandbox-menu/icons" "$stage/bin" "$stage/src"
# Same trees as copyContainerBinAssets, copyNovncAssets, copySandboxMenuAssets
# and copyG4fAssets in app/build.gradle.
cp "$assets"/scripts/*.sh "$assets"/scripts/g4f-desktop "$assets"/scripts/ca-certificates.crt "$stage/scripts/"
cp -r "$android/build/novnc-client" "$stage/scripts/novnc"
menu="$repo/docker/sandbox-menu"
mkdir -p "$stage/scripts/sandbox-menu/applications" "$stage/scripts/sandbox-menu/desktop-directories"
cp "$menu"/g4f-sandbox-*.desktop "$stage/scripts/sandbox-menu/applications/"
cp "$menu"/desktop-directories/*.directory "$stage/scripts/sandbox-menu/desktop-directories/"
cp "$menu/g4f-sandbox-cli.svg" "$stage/scripts/sandbox-menu/icons/"
cp "$repo/docker/g4f.svg" "$stage/scripts/sandbox-menu/icons/g4f-sandbox-applications.svg"
find "$repo/bin" -maxdepth 1 -type f -exec cp {} "$stage/bin/" \;
cp "$repo/g4f-go/dist/$go/g4f-go" "$stage/bin/g4f-go"
cp "$android/build/curl-bin/$abi/curl" "$stage/bin/curl"
chmod 755 "$stage"/bin/*
( cd "$repo" && tar -c --exclude=__pycache__ g4f pyproject.toml README.md requirements.txt ) | tar -x -C "$stage/src"
python3 - "$assets/catalog.json" "$abi" > "$stage/rootfs.env" <<'PY'
import json, sys
rootfs = json.load(open(sys.argv[1]))["distribution"]["rootfs"][sys.argv[2]]
print(f"url={rootfs['url']}\nsha256={rootfs['sha256']}")
PY
cp "$android/tests/desktop_proot_inner.sh" "$android/tests/rfb_screenshot.py" "$stage/"
chmod -R a+rX "$stage"

echo "== installing the desktop in PRoot"
# The app ships Termux' PRoot fork. Debian's own package is much older and
# crashes at random in package scripts ("double free", exit 134), so build the
# fork's sources in the version catalog.json pins.
proot="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"]["proot"]["version"])' "$assets/catalog.json")"
docker build -q -t g4f-desktop-test --build-arg "PROOT=$proot" - >/dev/null <<'EOF'
FROM debian:trixie-slim AS proot
ARG PROOT
RUN apt-get update -qq && apt-get install -qq -y --no-install-recommends gcc make libc6-dev libtalloc-dev pkg-config binutils curl ca-certificates >/dev/null
RUN mkdir /proot && curl -fsSL --retry 3 "https://github.com/termux/proot/archive/refs/tags/v$PROOT.tar.gz" | tar -xz --strip-components=1 -C /proot
RUN make -C /proot/src CPPFLAGS="-D_FILE_OFFSET_BITS=64 -D_GNU_SOURCE -I. -I/proot/src -DARG_MAX=131072 -DVERSION='\"$PROOT\"'" proot
FROM debian:trixie-slim
RUN apt-get update -qq && apt-get install -qq -y --no-install-recommends libtalloc2 curl ca-certificates python3 procps >/dev/null && useradd -m app
COPY --from=proot /proot/src/proot /usr/bin/proot
EOF
status=0
docker run --name "$name" --memory "${TEST_MEMORY:-2g}" -v "$stage:/stage" ${overlays[@]+"${overlays[@]}"} \
    -u app g4f-desktop-test bash /stage/desktop_proot_inner.sh || status=$?
docker cp "$name:/home/app/out/." "$out/" || echo "could not copy the logs"
echo "== logs and screenshot: $out"
exit "$status"
