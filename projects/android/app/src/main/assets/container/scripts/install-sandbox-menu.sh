#!/bin/sh
# Install the sandbox CLI menu (docker/sandbox-menu) into the XFCE desktop.
#
# The .desktop entries, category .directory files and shared icons ship in
# the APK under /g4f-scripts/sandbox-menu (Gradle copySandboxMenuAssets);
# sandbox-cli itself already ships in /g4f-bin with every other bin/ script.
# The entries Exec /usr/local/bin/sandbox-cli (same as the sandbox-desktop
# Docker image), so the helpers are symlinked there. Idempotent: called by
# provision-desktop.sh and by g4f-desktop on every start, so existing
# desktops pick up menu changes after an app update.
set -eu
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

SRC="${SANDBOX_MENU_SRC:-/g4f-scripts/sandbox-menu}"
# DEST prefixes the install roots (tests); empty in the container.
DEST="${SANDBOX_MENU_DEST:-}"
log() { echo "[g4f-desktop] $*"; }

if [ ! -d "$SRC/applications" ]; then
    log "sandbox menu assets missing in $SRC; skipping menu install"
    exit 0
fi

log "installing sandbox CLI menu"
mkdir -p $DEST/usr/share/applications $DEST/usr/share/desktop-directories \
    $DEST/usr/share/icons/hicolor/scalable/apps
cp "$SRC"/applications/g4f-sandbox-*.desktop $DEST/usr/share/applications/
cp "$SRC"/desktop-directories/*.directory $DEST/usr/share/desktop-directories/
cp "$SRC"/icons/*.svg $DEST/usr/share/icons/hicolor/scalable/apps/
chmod 644 $DEST/usr/share/applications/g4f-sandbox-*.desktop \
    $DEST/usr/share/desktop-directories/g4f-sandbox-*.directory \
    $DEST/usr/share/icons/hicolor/scalable/apps/g4f-sandbox-*.svg

# The APK ships only the shared icons; g4f-desktop downloads the per-tool
# vendor icons (bin/fetch-icons.py) in the background. Until then, and for
# tools without one, the shared glyph stands in under each entry's icon name.
icons="$DEST/usr/share/icons/hicolor"
for name in $(sed -n 's/^Icon=\(g4f-sandbox-[a-z0-9-]*\)$/\1/p' \
        "$DEST"/usr/share/applications/g4f-sandbox-*.desktop | sort -u); do
    if [ ! -e "$icons/scalable/apps/$name.svg" ] \
            && [ ! -e "$icons/128x128/apps/$name.png" ]; then
        cp "$icons/scalable/apps/g4f-sandbox-cli.svg" \
            "$icons/scalable/apps/$name.svg"
    fi
done

# The menu entries and sandbox-cli itself address helpers as
# /usr/local/bin/<name>; in the container they live in /g4f-bin.
for helper in /g4f-bin/sandbox-* /g4f-bin/patch-xfce-menu.py \
        /g4f-bin/start-browser /g4f-bin/install-desktop.sh \
        /g4f-bin/fetch-icons.py /g4f-bin/g4f-livewall /g4f-bin/g4f-go; do
    if [ -e "$helper" ]; then
        mkdir -p "$DEST/usr/local/bin"
        ln -sf "$helper" "$DEST/usr/local/bin/$(basename "$helper")"
    fi
done

# Insert the X-G4F-* category menus into the stock XFCE menu (a merged menu
# file does not work with garcon; see bin/patch-xfce-menu.py).
if [ -z "$DEST" ] && [ -f /etc/xdg/menus/xfce-applications.menu ] \
        && command -v python3 >/dev/null 2>&1; then
    python3 "$DEST/usr/local/bin/patch-xfce-menu.py" || \
        log "patch-xfce-menu.py failed; menu entries stay uncategorized"
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q $DEST/usr/share/icons/hicolor 2>/dev/null || true
fi
log "sandbox CLI menu installed"
