#!/usr/bin/env bash
# Runs inside the container of desktop_proot.sh, as a normal user.
set -euo pipefail
app="$HOME/files" # the app's filesDir
out="$HOME/out"
mkdir -p "$app/rootfs" "$app/tmp" "$out"
cp -r /stage/scripts /stage/bin /stage/src "$app/"
fail() { echo "FAIL: $*"; exit 1; }
collect() { cp "$app"/scripts/*.log "$out/" 2>/dev/null || true; }
trap collect EXIT

. /stage/rootfs.env
curl -fsSL --retry 3 "$url" -o "$app/rootfs.tar.gz"
echo "$sha256  $app/rootfs.tar.gz" | sha256sum -c --quiet
tar -xzf "$app/rootfs.tar.gz" -C "$app/rootfs" --exclude='dev/*' --no-same-owner
rm "$app/rootfs.tar.gz"
printf 'nameserver 1.1.1.1\nnameserver 8.8.8.8\noptions timeout:5 attempts:3\n' > "$app/resolv.conf"
mkdir -p "$app/rootfs/etc/ssl/certs"
cp /stage/scripts/ca-certificates.crt "$app/rootfs/etc/ssl/certs/"

# ContainerManager.prootArgv() and prootEnv()
in_app() {
    env -i HOME=/root TERM=xterm-256color LANG=C.UTF-8 TMPDIR=/tmp G4F_CONTAINER=1 G4F_NO_VERSION_CHECK=1 \
        PATH=/g4f-bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        PROOT_TMP_DIR="$app/tmp" \
        SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
        /usr/bin/proot --kill-on-exit -0 -r "$app/rootfs" -b /dev -b /proc -b /sys \
        -b "$app/src:/g4f-src" -b "$app/scripts:/g4f-scripts" -b "$app/bin:/g4f-bin" \
        -b "$app/resolv.conf:/etc/resolv.conf" -w /root \
        /bin/bash -lc "export PATH=/g4f-bin:\$PATH; $1"
}
# ContainerService.loggedScript()
logged() { echo "bash -o pipefail -c 'bash /g4f-scripts/$1.sh 2>&1 | tee -a /g4f-scripts/$1.log'"; }

SECONDS=0
if [ -f /overlays/desktop.tgz ]; then
    # ContainerManager.install() with catalog.prebuilt and desktopPrebuilt
    for overlay in base desktop; do
        tar -xzf "/overlays/$overlay.tgz" -C "$app/rootfs" --keep-directory-symlink --no-same-owner
    done
    rm -rf "$app/rootfs/usr/share/novnc"
    cp -r /stage/scripts/novnc "$app/rootfs/usr/share/novnc"
    cp /stage/scripts/g4f-desktop "$app/rootfs/usr/local/bin/g4f-desktop"
    # writeApiLauncher(), without the parts for the phone
    printf '#!/bin/sh\nexec sh /g4f-scripts/start-api.sh\n' > "$app/rootfs/usr/local/bin/g4f-api"
    chmod 755 "$app/rootfs/usr/local/bin/g4f-desktop" "$app/rootfs/usr/local/bin/g4f-api"
    touch "$app/scripts/.provisioned-base" "$app/scripts/.provisioned-desktop"
else
    in_app "$(logged provision-base)" || fail "provision-base.sh exited with $?"
    [ -f "$app/scripts/.provisioned-base" ] || fail "no base marker"
    echo "== base ready after ${SECONDS}s"
    in_app "$(logged provision-desktop)" || fail "provision-desktop.sh exited with $?"
fi
# ContainerManager.desktopInstallProblem()
[ -f "$app/scripts/.provisioned-desktop" ] || fail "no desktop marker"
for binary in Xvnc startxfce4; do
    in_app "command -v $binary" >/dev/null || fail "$binary missing"
done
broken="$(in_app 'dpkg --audit')"
[ -z "$broken" ] || fail "unconfigured packages: $broken"
echo "== desktop installed after ${SECONDS}s"

# Exactly like the app: one session for the API, one for the desktop.
in_app 'g4f-api' > "$out/api.log" 2>&1 &
in_app "bash -o pipefail -c 'bash /g4f-scripts/start-desktop.sh 2>&1 | tee /g4f-scripts/desktop.log'" > /dev/null 2>&1 &
desktop=$!
for _ in $(seq 90); do
    page="$(curl -s -o "$out/desktop.html" -w '%{http_code}' http://127.0.0.1:1337/desktop/ || true)"
    [ "$page" = 200 ] && break
    sleep 2
done
[ "$page" = 200 ] || fail "/desktop/ answered $page"
grep -qi novnc "$out/desktop.html" || fail "/desktop/ is not the noVNC page"
echo "ok   /desktop/ serves noVNC"

# Through the API's WebSocket relay, like the Desktop tab.
python3 /stage/rfb_screenshot.py ws://127.0.0.1:1337/desktop/websockify "$out/desktop.png" 90 || fail "no desktop picture"
kill -0 "$desktop" || fail "the desktop session ended"
pgrep -f xfce4-session >/dev/null || fail "XFCE is not running"
echo "PASS: desktop installed, started and drawn (${SECONDS}s)"
