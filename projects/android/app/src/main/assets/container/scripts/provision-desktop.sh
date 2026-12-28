#!/bin/sh
# Optional XFCE desktop installation. Only executed when the user opts in.
set -eu
export DEBIAN_FRONTEND=noninteractive
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

log() { echo "[g4f-desktop] $*"; }

log "installing XFCE, TigerVNC and noVNC"
# One installer is shared with the Polli sandbox bootstrap. The Android run
# needs dpkg/apt repair and resolver rewrites (prepare_prebuilt.py turns them
# off: Docker owns /etc/resolv.conf there), then overlays the branded noVNC
# UI that ships with the app. xfce4 only recommends xfce4-terminal, but every
# sandbox menu entry runs in it and XFCE hides entries it cannot execute.
# librsvg2-common (also just a recommendation) lets GTK load the SVG icons;
# adwaita-icon-theme-legacy has the stock Settings/Accessories/System icons.
G4F_DESKTOP_REPAIR="${G4F_DESKTOP_REPAIR:-1}" \
G4F_DESKTOP_PACKAGES='xfce4 xfce4-terminal librsvg2-common adwaita-icon-theme-legacy tigervnc-standalone-server novnc dbus-x11 procps' \
G4F_DESKTOP_NOVNC_ASSETS=/g4f-scripts/novnc \
G4F_DESKTOP_BINARIES='Xvnc startxfce4 xfce4-terminal' \
    /g4f-bin/install-desktop.sh

log "writing desktop launcher"
# One launcher is shipped as an app asset and copied by writeLaunchers() too.
# It owns Xvnc and XFCE, and gives XFCE a D-Bus session bus; the g4f API serves
# noVNC at /desktop/, so no second HTTP server is needed.
cp /g4f-scripts/g4f-desktop /usr/local/bin/g4f-desktop
chmod 755 /usr/local/bin/g4f-desktop

# Sandbox CLI menu: the same XFCE entries as the sandbox-desktop image,
# backed by /g4f-bin/sandbox-cli (installs tools on first click).
sh /g4f-scripts/install-sandbox-menu.sh

# Never write the marker (and exit 0) without the binaries the app
# checks for; that combination read as "Desktop setup failed (exit 0)".
for binary in Xvnc startxfce4 xfce4-terminal; do
    if ! command -v "$binary" >/dev/null 2>&1; then
        log "desktop provisioning incomplete: $binary missing"
        exit 1
    fi
done

cat > /g4f-scripts/.provisioned-desktop <<'EOF'
desktop provisioning complete
EOF
log "desktop provisioning complete"
