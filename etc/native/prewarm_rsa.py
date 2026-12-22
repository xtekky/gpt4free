# --prewarm-file snippet for the compiled g4f API/CLI entries.
#
# create_app() -> register_authorization() -> get_session_key()
# generates a 4096-bit RSA key synchronously on every startup
# (g4f/gui/server/crypto.py).  Prime search is the single most
# variable startup cost (measured 0.27s typical, >3s outliers)
# and OpenSSL releases the GIL for it, so generating the key in
# the prewarm thread hides it behind native module init, the
# foreign imports (fastapi/aiohttp/...) and route registration
# on the main thread.
#
# The entry does NOT wait for this thread (waiting exposed the
# keygen tail and measured slower on a core-quota machine).
# Instead the entry registers prewarm.install (a native callback
# setting crypto.SESSION_KEY if still None) and proceeds; this
# snippet calls it when the key is ready.  If create_app()
# reaches get_session_key() first, g4f generates its own key
# inline exactly as without prewarm and the late install is a
# no-op, so behaviour is identical either way.
#
# Only leaf/native imports here: concurrent imports of the same
# package from both threads can hit circular-import partial-init
# errors (observed with flask/werkzeug), so do not add broad
# package pre-imports to this snippet.
import sys
import time

if not any(a in sys.argv for a in ("--version", "-v", "--help", "-h",
                                   "version")):
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537,
                                   key_size=4096)
    result["session_key"] = key
    # The entry registers install shortly after startup; poll
    # briefly for it (non-serving modes never register, and this
    # daemon thread is killed at process exit).
    for _ in range(6000):
        install = getattr(prewarm, "install", None)
        if install is not None:
            install(key)
            break
        time.sleep(0.01)
