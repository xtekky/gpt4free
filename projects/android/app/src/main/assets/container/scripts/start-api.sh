#!/bin/sh
set -eu
# g4f-go owns the CPython runtime and the editable install of /g4f-src; no
# Debian venv or PYTHONPATH override is needed.
# Register the g4f API's /desktop/ VNC relay for Xvnc :1 (port 5901).
export G4F_VNC_PORT=5901
export G4F_NOVNC_DIR=/usr/share/novnc
unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH
# The launcher is rewritten during install with --bind host:port (the CLI
# expects a single "host:port" value, not separate --bind/--port arguments).
exec /g4f-bin/g4f-go api --bind 127.0.0.1:1337 --debug --no-reload
