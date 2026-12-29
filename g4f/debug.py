import logging as _logging
import os
import sys
from typing import Callable, List, Optional, Any

logging: bool = False
version_check: bool = True
version: Optional[str] = None
log_handler: Callable[..., None] = print
logs: List[str] = []
MAX_LOGS = 1000
# The provider and model of the most recent request (set by client.service).
last_provider: Any = None
last_model: Optional[str] = None


def enable_logging(handler: Callable[..., None] = print) -> None:
    """Enable debug logging with optional handler."""
    global logging, log_handler
    logging = True
    log_handler = handler


def disable_logging() -> None:
    """Disable debug logging."""
    global logging
    logging = False


def log(*text: Any, file: Optional[Any] = None) -> None:
    """Log a message if logging is enabled."""
    if logging:
        message = " ".join(map(str, text))
        logs.append(message)
        # Read by the GUI only: without it they would be kept forever.
        del logs[:-MAX_LOGS]
        log_handler(*text, file=file, flush=True)


def info(*text: Any, file: Optional[Any] = None) -> None:
    """Log an informational message if logging is enabled."""
    if logging:
        log_handler(*text, file=file, flush=True)


def error(*error_args: Any, name: Optional[str] = None) -> None:
    """Log an error message to stderr."""
    formatted_errors = [
        e if isinstance(e, str) else f"{name or type(e).__name__}: {e}"
        for e in error_args
    ]
    log(*formatted_errors, file=sys.stderr)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_use_colors(use_colors: Optional[bool]) -> bool:
    """Decide colored log output.

    Explicit flag wins; then NO_COLOR / FORCE_COLOR (the native binary's
    stdout is a TTY on the user's terminal, but pyaot's isatty check
    reported otherwise, so colors vanished); then TTY detection on
    stderr (uvicorn logs there) or stdout.
    """
    if use_colors is not None:
        return use_colors
    if os.environ.get("NO_COLOR") is not None:
        return False
    if env_flag("FORCE_COLOR") or env_flag("CLICOLOR_FORCE"):
        return True
    for stream in (sys.stderr, sys.stdout):
        try:
            if stream is not None and stream.isatty():
                return True
        except Exception:
            pass
    return False


class _ColoredFormatter(_logging.Formatter):
    _COLORS = {
        "DEBUG": "\x1b[36m",
        "INFO": "\x1b[32m",
        "WARNING": "\x1b[33m",
        "ERROR": "\x1b[31m",
        "CRITICAL": "\x1b[31;1m",
    }

    def format(self, record: _logging.LogRecord) -> str:
        message = super().format(record)
        color = self._COLORS.get(record.levelname)
        if color:
            message = message.replace(
                record.levelname, f"{color}{record.levelname}\x1b[0m", 1
            )
        return message


def configure_logging(debug: bool, use_colors: bool) -> None:
    """Make g4f's own loggers visible (uvicorn only configures its own).

    Without this, ``--debug``/``G4F_DEBUG=1`` produced no debug logging
    from g4f modules in the native binary and no colors at all.
    """
    handler = _logging.StreamHandler(sys.stderr)
    formatter: _logging.Formatter = (
        _ColoredFormatter("%(levelname)s:%(name)s:%(message)s")
        if use_colors
        else _logging.Formatter("%(levelname)s:%(name)s:%(message)s")
    )
    handler.setFormatter(formatter)
    root_logger = _logging.getLogger("g4f")
    root_logger.handlers = [handler]
    root_logger.setLevel(_logging.DEBUG if debug else _logging.INFO)
    root_logger.propagate = False


