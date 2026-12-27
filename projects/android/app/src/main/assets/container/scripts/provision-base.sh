#!/bin/sh
# Provision the Debian rootfs with the g4f-go runtime for gpt4free.
# Runs inside PRoot as fake root. The app binds the bundled g4f source at
# /g4f-src and these scripts at /g4f-scripts.
set -eu
export DEBIAN_FRONTEND=noninteractive
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

log() { echo "[g4f-provision] $*"; }

# Serialize with install-desktop.sh (same flock): base and desktop
# provisioning must never run apt/dpkg concurrently, or postinst
# groupadd/useradd races on the account locks (novnc's nova group).
if command -v flock >/dev/null 2>&1; then
    mkdir -p /var/lock 2>/dev/null || true
    if ( >>/var/lock/g4f-provision.lock ) 2>/dev/null; then
        exec 9>/var/lock/g4f-provision.lock
        flock -w 900 9 || { log "another provisioning run is still active"; exit 1; }
    fi
fi

# dpkg's base-files conffile can restore the image's resolver while packages
# are being configured. Write it again before every network step so a brief
# network/DNS interruption does not turn into a fatal apt error (exit 100).
write_resolv() {
    rm -f /etc/resolv.conf
    cat > /etc/resolv.conf <<'EOF'
nameserver 1.1.1.1
nameserver 8.8.8.8
options timeout:5 attempts:3
EOF
}

# A previous session may have been killed while dpkg was running. Android can
# suspend or kill long-running child processes even with a foreground service,
# so always clear stale lock files and repair both dpkg and apt state before
# installing anything. The app prevents two provisioning sessions at once.
clear_apt_locks() {
    rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/cache/apt/archives/lock
}

# shadow-utils (groupadd/useradd in package postinsts) locks the account
# databases by hardlinking them to /etc/group.<pid> etc. A killed run
# leaves that file behind and PRoot pid reuse makes the next groupadd
# fail with "lock file already used" (novnc's nova group), leaving the
# package unconfigured. One provisioning session at a time, so these are
# stale by construction. Backup files (passwd-, group-, ...) stay.
clear_account_locks() {
    rm -f /etc/.pwd.lock /etc/passwd.lock /etc/group.lock \
        /etc/shadow.lock /etc/gshadow.lock \
        /etc/subuid.lock /etc/subgid.lock
    for lock in /etc/passwd.* /etc/group.* /etc/shadow.* /etc/gshadow.* \
        /etc/subuid.* /etc/subgid.*; do
        case ${lock##*.} in
            ''|*[!0-9]*) continue ;;
        esac
        rm -f "$lock"
    done
}

# The overlays ship apt lists from their build date; trixie-security's
# InRelease expires a week later, after which apt rejects the stale lists
# ("Release file ... is expired") before update can replace them. Drop the
# snapshot so the update below fetches fresh lists from the live suites.
clear_stale_apt_lists() {
    find /var/lib/apt/lists -mindepth 1 -maxdepth 1 \
        ! -name auxfiles ! -name lock -exec rm -rf {} + 2>/dev/null || true
}

log "repairing dpkg state"
clear_apt_locks
clear_account_locks
clear_stale_apt_lists
write_resolv
dpkg --configure -a || true
write_resolv
apt-get -f install -y || true
write_resolv

log "updating apt indexes"
updated=0
for attempt in 1 2 3; do
    write_resolv
    if apt-get update -qq; then
        updated=1
        break
    fi
    log "apt update failed (attempt $attempt/3), retrying"
    sleep 5
done
if [ "$updated" != 1 ]; then
    log "apt update failed after 3 attempts; check the phone's connection"
    exit 1
fi

log "installing CA certificate bundle"
# The pinned rootfs has no trust store. ContainerManager installs the Mozilla
# bundle shipped in the APK at /g4f-scripts/ca-certificates.crt, so TLS works
# before apt runs; keep the fallback here for a manually started setup.
mkdir -p /etc/ssl/certs /etc/profile.d
if [ ! -s /etc/ssl/certs/ca-certificates.crt ] \
    && [ -s /g4f-scripts/ca-certificates.crt ]; then
    cp /g4f-scripts/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
    chmod 644 /etc/ssl/certs/ca-certificates.crt
fi
# Refresh from Debian when apt is reachable, but never fail setup over it:
# the bundled bundle already covers g4f-go, pip, requests, curl and git.
if apt-get install -y --no-install-recommends ca-certificates \
    && update-ca-certificates; then
    log "system CA bundle refreshed from Debian"
else
    log "apt CA refresh unavailable; keeping the bundled CA bundle"
fi
clear_account_locks
dpkg --configure -a || true
write_resolv
if [ ! -s /etc/ssl/certs/ca-certificates.crt ]; then
    log "no CA bundle available; HTTPS downloads will fail"
    exit 1
fi

# Sessions start with `bash -lc`, so this profile makes the bundle explicit
# for Python/requests, curl, git and Node without touching their config.
cat > /etc/profile.d/g4f-ca.sh <<'EOF'
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt
export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt
EOF
chmod 644 /etc/profile.d/g4f-ca.sh

log "installing base packages"
# No python3/python3-pip/python3-venv: g4f-go supplies CPython and pip. This
# list must stay in sync with g4f.base_packages / g4f.prebuilt_build.packages.
installed=0
for attempt in 1 2; do
    write_resolv
    if apt-get install -y --no-install-recommends \
        sudo git procps nano; then
        installed=1
        break
    fi
    log "package install failed (attempt $attempt/2), repairing and retrying"
    clear_account_locks
    dpkg --configure -a || true
    write_resolv
    apt-get update -qq || true
    sleep 5
done
if [ "$installed" != 1 ]; then
    log "base package installation failed after 2 attempts"
    exit 1
fi
write_resolv

log "installing gpt4free from bundled source"
# g4f-go owns the CPython runtime: no Debian venv is needed. The editable
# install keeps the APK's source authoritative and marks it builtin, so later
# runs never replace it with PyPI's release. Only the API extras plus the
# small Flask GUI dependencies are installed; the full "all" extra pulls
# desktop/printing packages that do not work under PRoot.
installed_g4f=0
for attempt in 1 2; do
    if /g4f-bin/g4f-go install -e "/g4f-src[api]" \
        flask werkzeug asgiref pillow; then
        installed_g4f=1
        break
    fi
    log "g4f install failed (attempt $attempt/2), retrying"
    write_resolv
    sleep 5
done
if [ "$installed_g4f" != 1 ]; then
    log "gpt4free installation failed after 2 attempts"
    exit 1
fi

log "writing launchers"
mkdir -p /root/.g4f /usr/local/bin
cat > /usr/local/bin/g4f-api <<'EOF'
#!/bin/sh
# A stale PYTHONHOME or G4F_PYTHON would bypass g4f-go's managed runtime.
unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH
export G4F_VNC_PORT=5901
export G4F_NOVNC_DIR=/usr/share/novnc
exec /g4f-bin/g4f-go api --bind 127.0.0.1:1337 --debug --no-reload
EOF
chmod 755 /usr/local/bin/g4f-api

cat > /g4f-scripts/.provisioned-base <<'EOF'
base provisioning complete
EOF
log "base provisioning complete"
