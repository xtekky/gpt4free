#!/bin/sh
set -eu
# g4f-go and the repo bin/ commands use the interpreter in g4f-go's runtime;
# a stale host interpreter or PYTHONHOME would bypass it.
unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH
if [ ! -x /usr/local/bin/g4f-desktop ]; then
    echo "Desktop is not installed. Enable 'Install desktop' during setup." >&2
    exit 1
fi
exec /usr/local/bin/g4f-desktop
