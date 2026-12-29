# Multi-call entry for the native g4f binary (built with pyaot, see
# etc/native/build.py).  g4f-go runs the same file with its CPython runtime
# (copied by g4f-go/sync-bundle.sh).  It provides every console tool:
#
#   g4f [api|gui|client|mcp|tray|...]   the g4f CLI (g4f.cli)
#   g4f remote-desktop [...]            remote_desktop (projects/remote-desktop)
#   g4f anondrop [...]                  tools.anondrop
#   g4f docs-publish [...]              tools.docs_publish
#
# Copies or links of the binary named after a tool run that tool
# directly (busybox style): g4f-remote-desktop, remote-desktop,
# anondrop, docs-publish, g4f-mcp, g4f-tray.
#
# The g4f CLI path also registers the prewarm install callback: the
# 4096-bit RSA session key generated in the background thread (see
# prewarm_rsa.py, --prewarm-file) is installed as crypto.SESSION_KEY
# whenever it is ready, without the main thread waiting for it.
import os
import sys

_SKIP = ("--version", "-v", "--help", "-h", "version")
_TOOLS = ("remote-desktop", "anondrop", "docs-publish")


def register_prewarm_install() -> None:
    if any(a in sys.argv for a in _SKIP):
        return
    # Only serving modes use the session key.
    for a in sys.argv[1:]:
        if not a.startswith("-"):
            if a not in ("api", "gui"):
                return
            break
    pw = sys.modules.get("_pyaot_prewarm")
    if pw is None:
        return

    def install(key):
        # Imported here, in the prewarm thread: importing crypto at
        # registration time serializes the main thread on the
        # cryptography import lock.
        from g4f.gui.server import crypto

        if crypto.SESSION_KEY is None:
            crypto.SESSION_KEY = key

    pw.install = install


def tool_name() -> str:
    """Tool selected by the program name, else by the first argument."""
    prog = os.path.basename(sys.argv[0]).lower()
    if prog.endswith(".exe"):
        prog = prog[:-4]
    if prog.startswith("g4f-") and prog[4:] in _TOOLS:
        return prog[4:]
    if prog in _TOOLS:
        return prog
    if prog in ("g4f-mcp", "g4f-tray"):
        # g4f-mcp / g4f-tray console scripts == g4f mcp / g4f tray
        sys.argv.insert(1, prog[4:])
        return "g4f"
    if len(sys.argv) > 1 and sys.argv[1] in _TOOLS:
        name = sys.argv.pop(1)
        sys.argv[0] = name  # argparse usage/prog shows the tool name
        return name
    return "g4f"


def run_remote_desktop() -> int:
    from remote_desktop.__main__ import main as remote_desktop_main

    return remote_desktop_main(sys.argv[1:])


def run_anondrop() -> int:
    from tools.anondrop import main as anondrop_main

    return anondrop_main(sys.argv[1:])


def run_docs_publish() -> int:
    from tools.docs_publish import main as docs_publish_main

    return docs_publish_main(sys.argv[1:])


def run_g4f() -> None:
    from g4f.cli import main as g4f_main

    if sys.argv[0].endswith(".py"):
        sys.argv[0] = "g4f"  # run as a script (g4f-go): usage shows g4f
    register_prewarm_install()
    g4f_main()


if __name__ == "__main__":
    name = tool_name()
    if name == "remote-desktop":
        raise SystemExit(run_remote_desktop())
    elif name == "anondrop":
        raise SystemExit(run_anondrop())
    elif name == "docs-publish":
        raise SystemExit(run_docs_publish())
    else:
        run_g4f()
