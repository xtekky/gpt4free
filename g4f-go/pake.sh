#!/usr/bin/env bash
# pake.sh
#
# Package the G4F web UI as a lightweight desktop app with Pake
# (https://github.com/tw93/Pake). Pake wraps a URL or a local web build in a
# Tauri shell. By default this script snapshots the g4f.dev site that the g4f
# server serves at "/" (its root page is home.html) into a standalone local
# web build and packages that, so the result runs without a live server.
#
# Pake is always invoked with --json: stdout carries exactly one JSON object
# {ok, name, platform, arch, outputs:[{path,sizeBytes,format}], warnings,
#  error:{code,message,hint}|null} and every log goes to stderr. The result is
# parsed once and the installers are copied into --out.
#
# Usage:
#   ./pake.sh [URL|DIR] [options] [-- <extra pake flags>]
#
# Options:
#   --name NAME        application name (default: G4F)
#   --identifier ID    bundle identifier (default: com.gpt4free.g4f)
#   --url URL          package a URL instead of the local web build
#   --dist DIR         package a prebuilt local web directory
#   --web-dir DIR      g4f.dev checkout to snapshot (default: auto-detect)
#   --out DIR          directory for the produced installers
#                      (default: g4f-go/dist/pake)
#   --icon PATH        application icon
#   --targets LIST     comma-separated Pake targets (default: Pake's host
#                      default, e.g. deb,appimage on Linux)
#   --no-install       fail instead of running `npm i -g pake-cli`
#   --install-deps     install Pake's Linux build dependencies (GTK3/WebKitGTK)
#                      with the host package manager, then exit
#   -h, --help         show this help
#
# Environment: PAKE_NAME, PAKE_IDENTIFIER, PAKE_OUT, G4F_WEB_DIR override the
# matching defaults.
#
# Exit codes follow Pake: 0 success, 2 invalid input, 3 build failure,
# 4 missing environment/dependency.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

NAME="${PAKE_NAME:-G4F}"
IDENTIFIER="${PAKE_IDENTIFIER:-com.gpt4free.g4f}"
OUT="${PAKE_OUT:-$HERE/dist/pake}"
STAGE="${PAKE_STAGE:-$HERE/dist/pake-web}"
WEB_SRC="${G4F_WEB_DIR:-}"
SOURCE=""
ICON=""
TARGETS=""
NO_INSTALL=0
INSTALL_DEPS=0
EXTRA=()

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$HERE/pake.sh"
}

# install_deps installs the build libraries Pake/Tauri needs. Only Linux needs
# anything: macOS uses the system WKWebView and Windows uses WebView2.
install_deps() {
  if [ "$(uname -s)" != "Linux" ]; then
    echo "pake: no extra build dependencies are needed on $(uname -s)" >&2
    return 0
  fi
  local sudo=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && sudo="sudo"
  # shellcheck disable=SC2086
  if command -v apt-get >/dev/null 2>&1; then
    $sudo apt-get update
    $sudo apt-get install -y --no-install-recommends \
      libglib2.0-dev libgtk-3-dev libwebkit2gtk-4.1-dev librsvg2-dev \
      patchelf libayatana-appindicator3-dev build-essential curl wget \
      file libssl-dev libxdo-dev
  elif command -v dnf >/dev/null 2>&1; then
    $sudo dnf install -y glib2-devel gtk3-devel webkit2gtk4.1-devel \
      librsvg2-devel patchelf libappindicator-gtk3-devel openssl-devel \
      libxdo-devel
  elif command -v pacman >/dev/null 2>&1; then
    $sudo pacman -S --needed --noconfirm glib2 gtk3 webkit2gtk-4.1 \
      librsvg patchelf libappindicator-gtk3 openssl libxdo
  else
    echo "pake: no supported package manager found; install the GTK3 +" >&2
    echo "      WebKit2GTK 4.1 development packages manually" >&2
    return 4
  fi
}

# check_build_deps fails early on Linux when those libraries are missing, so a
# clear hint wins over several minutes of cargo failing to link.
check_build_deps() {
  [ "$(uname -s)" = "Linux" ] || return 0
  if ! command -v pkg-config >/dev/null 2>&1; then
    echo "pake: pkg-config is missing; install the build dependencies with:" >&2
    echo "      $HERE/pake.sh --install-deps" >&2
    return 1
  fi
  local missing=() p
  for p in gobject-2.0 gio-2.0 gtk+-3.0 webkit2gtk-4.1; do
    pkg-config --exists "$p" 2>/dev/null || missing+=("$p")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    echo "pake: missing build libraries: ${missing[*]}" >&2
    echo "pake: install them with: $HERE/pake.sh --install-deps" >&2
    return 1
  fi
  return 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --name) NAME="$2"; shift 2 ;;
    --name=*) NAME="${1#*=}"; shift ;;
    --identifier) IDENTIFIER="$2"; shift 2 ;;
    --identifier=*) IDENTIFIER="${1#*=}"; shift ;;
    --url) SOURCE="$2"; shift 2 ;;
    --url=*) SOURCE="${1#*=}"; shift ;;
    --dist) SOURCE="$2"; shift 2 ;;
    --dist=*) SOURCE="${1#*=}"; shift ;;
    --web-dir) WEB_SRC="$2"; shift 2 ;;
    --web-dir=*) WEB_SRC="${1#*=}"; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --out=*) OUT="${1#*=}"; shift ;;
    --icon) ICON="$2"; shift 2 ;;
    --icon=*) ICON="${1#*=}"; shift ;;
    --targets) TARGETS="$2"; shift 2 ;;
    --targets=*) TARGETS="${1#*=}"; shift ;;
    --no-install) NO_INSTALL=1; shift ;;
    --install-deps) INSTALL_DEPS=1; shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    -*) EXTRA+=("$1"); shift ;;
    *)
      # A bare argument is the source only if it is a URL or an existing
      # path; anything else is forwarded to pake after `--`.
      if [ -z "$SOURCE" ] && { [[ "$1" == *://* ]] || [ -e "$1" ]; }; then
        SOURCE="$1"
      else
        EXTRA+=("$1")
      fi
      shift ;;
  esac
done

if [ "$INSTALL_DEPS" -eq 1 ]; then
  install_deps
  exit 0
fi

# find_web_src echoes the g4f.dev checkout that holds the web UI.
find_web_src() {
  local cand
  for cand in "$WEB_SRC" "${G4F_WEB_DIR:-}" "$HERE/../g4f.dev" "$HERE/g4f.dev" \
              "$PWD/g4f.dev" "$PWD/../g4f.dev" "$REPO/g4f.dev"; do
    [ -n "$cand" ] || continue
    if [ -f "$cand/home.html" ]; then
      (cd "$cand" && pwd)
      return 0
    fi
  done
  return 1
}

# stage_web copies the static subset the g4f server serves for the GUI into
# a standalone tree whose entry point is index.html (from home.html).
stage_web() {
  local src="$1" dst="$2" item f base
  rm -rf "$dst"
  mkdir -p "$dst"

  for item in dist apps chat docs; do
    [ -e "$src/$item" ] && cp -R "$src/$item" "$dst/"
  done
  cp "$src"/*.html "$dst/" 2>/dev/null || true
  [ -f "$src/index.mjs" ] && cp "$src/index.mjs" "$dst/"
  [ -f "$src/robots.txt" ] && cp "$src/robots.txt" "$dst/"
  [ -f "$src/manifest.webmanifest" ] && cp "$src/manifest.webmanifest" "$dst/" 2>/dev/null || true

  # "/" maps to home.html, exactly like the running g4f server (see
  # g4f/gui/server/versioned.py request_candidates).
  cp "$src/home.html" "$dst/index.html"

  # Extensionless routes such as /browser or /agent are served by the running
  # server but are plain .html files on disk; alias each one so in-app
  # navigation keeps working when the app is offline.
  for f in "$dst"/*.html; do
    base="$(basename "$f" .html)"
    case "$base" in index|home) continue ;; esac
    if [ ! -e "$dst/$base" ]; then
      mkdir -p "$dst/$base"
      cp "$f" "$dst/$base/index.html"
    fi
  done
}

if [ -z "$SOURCE" ]; then
  if [ -z "$WEB_SRC" ] || [ ! -f "$WEB_SRC/home.html" ]; then
    WEB_SRC="$(find_web_src)" || {
      echo "pake: no g4f.dev web build found; pass --url, --dist DIR or --web-dir DIR" >&2
      exit 2
    }
  fi
  SOURCE="$STAGE"
  echo "==> Staging standalone web build from $WEB_SRC" >&2
  stage_web "$WEB_SRC" "$SOURCE"
fi

# Make a local source absolute: Pake runs with its working directory set to
# --out (see below), so a relative path would no longer resolve.
if [ -e "$SOURCE" ]; then
  SOURCE="$(cd "$(dirname "$SOURCE")" && pwd)/$(basename "$SOURCE")"
fi
if [ -n "$ICON" ] && [ -e "$ICON" ]; then
  ICON="$(cd "$(dirname "$ICON")" && pwd)/$(basename "$ICON")"
fi

if ! check_build_deps; then
  exit 4
fi

if ! command -v pake >/dev/null 2>&1; then
  if [ "$NO_INSTALL" -eq 1 ]; then
    echo "pake: pake-cli is not installed (run: npm i -g pake-cli)" >&2
    exit 4
  fi
  echo "==> Installing pake-cli" >&2
  npm install -g pake-cli
fi

mkdir -p "$OUT"
RESULT="$(mktemp)"
ERRLOG="$(mktemp)"
trap 'rm -f "$RESULT" "$ERRLOG"' EXIT

ARGS=("$SOURCE" --name "$NAME" --json)
[ -n "$IDENTIFIER" ] && ARGS+=(--identifier "$IDENTIFIER")
[ -n "$ICON" ] && ARGS+=(--icon "$ICON")
[ -n "$TARGETS" ] && ARGS+=(--targets "$TARGETS")
if [ ${#EXTRA[@]} -gt 0 ]; then ARGS+=("${EXTRA[@]}"); fi

echo "==> pake ${ARGS[*]}" >&2
# Run Pake from --out: it writes its convenience copies of the installers to
# the working directory, so this keeps build and output in one place.
set +e
( cd "$OUT" && pake "${ARGS[@]}" ) >"$RESULT" 2>"$ERRLOG"
status=$?
set -e
cat "$ERRLOG" >&2 || true

# Parse Pake's single JSON result object exactly once, report it, and copy the
# produced installers into $OUT. The program comes from a quoted heredoc, so
# there is no shell quoting to get wrong.
set +e
PAKE_RESULT="$RESULT" PAKE_OUT_DIR="$OUT" node - <<'NODE'
const fs = require("fs");
const path = require("path");
const resultPath = process.env.PAKE_RESULT;
const outDir = process.env.PAKE_OUT_DIR;
let data;
try {
  data = JSON.parse(fs.readFileSync(resultPath, "utf8"));
} catch (e) {
  console.error("pake: could not parse the JSON result: " + e.message);
  process.exit(1);
}
for (const w of data.warnings || []) console.error("pake: warning: " + w);
if (data.error) {
  console.error("pake: " + data.error.code + ": " + data.error.message);
  if (data.error.hint) console.error("pake: hint: " + data.error.hint);
}
if (!data.ok) {
  const code = data.error && data.error.code;
  process.exit(code === "INVALID_INPUT" ? 2 : code === "BUILD_FAILED" ? 3 : code === "ENV_MISSING" ? 4 : 1);
}
fs.mkdirSync(outDir, { recursive: true });
console.log("App: " + data.name + " (" + data.platform + "/" + data.arch + ")");
const outputs = data.outputs || [];
if (outputs.length === 0) {
  console.error("pake: ok, but no installers were produced (see warnings)");
}
for (const o of outputs) {
  const dest = path.join(outDir, path.basename(o.path));
  let finalPath = dest;
  try {
    if (path.resolve(o.path) !== path.resolve(dest)) {
      if (fs.statSync(o.path).isDirectory()) {
        fs.rmSync(dest, { recursive: true, force: true });
        fs.cpSync(o.path, dest, { recursive: true });
      } else {
        fs.copyFileSync(o.path, dest);
      }
    }
  } catch (e) {
    finalPath = o.path;
    console.error("pake: could not copy " + o.path + ": " + e.message);
  }
  console.log("  " + o.format + "  " + finalPath + "  (" + o.sizeBytes + " bytes)");
}
process.exit(0);
NODE
parsed=$?
set -e

if [ "$parsed" -ne 0 ]; then
  exit "$parsed"
fi
exit "$status"
