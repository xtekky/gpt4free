"""PA Provider - .pa.py file parser and executor for custom providers

This module provides:

1. Safe Python code execution with whitelisted modules and restricted built-ins.
2. ``.pa.py`` file loading — parse and execute provider-adapter files that define
   custom gpt4free providers.
3. Workspace management at ``~/.g4f/workspace`` (overridable with the
   ``G4F_DIR`` environment variable).

A ``.pa.py`` file is a plain Python file that is executed inside a sandbox.
Inside that sandbox the code may only import from the *whitelisted* module set
and may only access the file-system through a workspace-scoped ``open()``.

Security model
--------------
The sandbox mitigates the following vectors:

* **Arbitrary module imports** — only modules in :data:`SAFE_MODULES` may be
  imported.  The built-in ``__import__`` is replaced with a wrapper that raises
  ``ImportError`` for any top-level name not in the allowlist.  Relative imports
  are unconditionally blocked.
* **Filesystem escape** — ``open()`` is replaced with a workspace-scoped version
  that resolves symlinks and checks that the canonical path starts with the
  workspace root.  Direct ``os``/``pathlib`` access is blocked because those
  modules are not in the allowlist.
* **Code injection** — ``exec``, ``eval``, ``compile``, and ``input`` are removed
  from the sandbox built-ins so code in the sandbox cannot spawn secondary
  execution contexts.
* **Execution timeout** — code runs in a dedicated thread; if it does not
  complete within :data:`MAX_EXEC_TIMEOUT` seconds the result is returned with
  an error and the thread is abandoned.
* **Runaway recursion** — the call depth of the sandbox thread is capped at
  :data:`MAX_RECURSION_DEPTH` by a per-thread profile hook (not
  ``sys.setrecursionlimit``, which would cap every thread of the process).
* **Output flooding** — stdout and stderr are each capped at
  :data:`MAX_OUTPUT_BYTES`; excess output is silently truncated.

Typical layout of a ``.pa.py`` file::

    from aiohttp import ClientSession
    from g4f.Provider.base_provider import AsyncGeneratorProvider, ProviderModelMixin
    from g4f.Provider.helper import format_prompt
    from g4f.typing import AsyncResult, Messages

    class Provider(AsyncGeneratorProvider, ProviderModelMixin):
        label = "MyCustomProvider"
        url   = "https://example.com"
        working = True
        default_model = "gpt-4"
        models = ["gpt-4", "gpt-3.5-turbo"]

        @classmethod
        async def create_async_generator(cls, model, messages, **kwargs):
            ...
            yield chunk
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os as _os
import sys
import json
import re
import base64
import hashlib
import hmac
import secrets as _secrets
import threading
import time as _time_module
import traceback
import types
import builtins as _builtins
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Tuple, Type, cast
from .. import debug
from ..files import secure_filename
from ..config import CONFIG_DIR

# ---------------------------------------------------------------------------
# Workspace directory
# ---------------------------------------------------------------------------

#: Private directory for secret data (outside the shared workspace).
SECRET_DIR: Path = CONFIG_DIR / "secret"


def get_workspace_dir() -> Path:
    """Return the workspace directory, creating it if needed.

    The location defaults to ``~/.g4f/workspace`` and can be overridden with
    the ``G4F_DIR`` environment variable.
    """
    env_dir = _os.environ.get("G4F_DIR", "").strip()
    if env_dir:
        workspace = Path(env_dir).expanduser()
    else:
        workspace = Path.home() / ".g4f" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _storage_key(*parts: str) -> str:
    """Collision-free, domain-separated SHA-256 storage key.

    Length-prefixing each part keeps e.g. ``("ab", "c")`` and ``("a", "bc")``
    distinct, and hashing the whole identity means user ids that differ only
    in punctuation (``alice@example.com`` vs ``alice_example_com``) no longer
    share a directory the way the old regex sanitisation made them.
    """
    digest = hashlib.sha256()
    digest.update(b"g4f-secret-storage-v1")
    for part in parts:
        data = str(part).encode("utf-8")
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b":")
        digest.update(data)
    return digest.hexdigest()


def _legacy_safe_id(user_id: str) -> str:
    """Pre-#3653 directory name for *user_id* (regex-sanitised, colliding)."""
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", user_id).strip("_") or "anonymous"


def _move_dir_contents(source: Path, target: Path, user_id: str = "") -> None:
    """Merge *source* into *target* without overwriting existing files."""
    target.mkdir(parents=True, exist_ok=True)
    for item in list(source.iterdir()):
        if item.name == "secret_requests" and user_id and item.is_dir():
            # Pending requests live in their own namespace now.
            _move_dir_contents(item, _get_secret_requests_dir(user_id))
            continue
        destination = target / item.name
        if item.is_dir() and destination.is_dir():
            _move_dir_contents(item, destination, user_id)
        elif not destination.exists():
            item.rename(destination)
    try:
        source.rmdir()
    except OSError:
        pass  # Not empty (name clashes kept) — leave the remainder in place.


def get_user_workspace_dir(user_id: str) -> Path:
    """Return a per-user workspace subdirectory ``<workspace>/users/<hash>``.

    The directory name is the SHA-256 of the user id (see
    :func:`_storage_key`), so distinct ids never collide.  A legacy
    regex-sanitised directory, if present, is merged into it.
    """
    if not user_id:
        return get_workspace_dir()
    users_dir = get_workspace_dir() / "users"
    user_workspace = users_dir / _storage_key("user", user_id)
    user_workspace.mkdir(parents=True, exist_ok=True)
    legacy = users_dir / _legacy_safe_id(user_id)
    if legacy != user_workspace and legacy.is_dir():
        _move_dir_contents(legacy, user_workspace)
    return user_workspace


def _secret_namespace_dir(
    user_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> Path:
    """Directory for a secret workspace, derived from proof, not a bare id.

    Knowing ``x-user-id`` alone must not select another user's data (#3653),
    so the namespace is keyed by what the caller proved:

    * *workspace_secret* present: ``hash(user_id, workspace_secret)`` — a
      wrong or missing secret lands in a different, empty namespace, which
      also protects list/delete/raw-blob, not just decryption.
    * else *authenticated_user* (a Basic-auth username the server validated
      against the configured API key): ``hash(authenticated_user)``; the
      claimed ``user_id`` is ignored.
    * else: ``hash(user_id)`` — the legacy plaintext/local mode.  This is
      **not** access control: anyone who can reach the server and knows the
      user id can read it.  It exists so single-user local installs without
      a workspace secret keep working; multi-user deployments must use a
      workspace secret (or Basic auth) per user.
    """
    if workspace_secret:
        key = _storage_key("secret", user_id, workspace_secret)
    elif authenticated_user:
        key = _storage_key("basic", authenticated_user)
    else:
        key = _storage_key("plain", user_id)
    return SECRET_DIR / key


def _legacy_has_protected_conversations(legacy: Path) -> bool:
    """True if a legacy dir holds encrypted/opaque conversation files."""
    conv_dir = legacy / "conversations"
    if not conv_dir.is_dir():
        return False
    for conv_file in conv_dir.glob("*.json"):
        if conv_file.name == "index.json":
            continue
        try:
            data = conv_file.read_bytes()
        except OSError:
            return True
        if _is_encrypted_blob(data):
            return True
        try:
            json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return True  # End-to-end client blob: opaque to the server.
    return False


def _legacy_can_migrate(
    legacy: Path,
    user_id: str,
    workspace_secret: Optional[str],
    authenticated_user: Optional[str],
) -> bool:
    """Whether legacy data may move into the caller's namespace.

    Legacy directories were selected by bare user id, so moving them into a
    proof-keyed namespace on an unverified claim would hand the data to
    whoever asks first.  Migration therefore requires proof matching the
    data: the workspace secret must decrypt a stored conversation, or the
    authenticated username must be the claimed user id.  Plaintext-only
    legacy data migrates into the plaintext namespace (same trust level as
    before); protected legacy data is left untouched until its owner shows
    up with the secret, so a bare-id request cannot claim it first.
    """
    if workspace_secret:
        conv_dir = legacy / "conversations"
        if not conv_dir.is_dir():
            return False
        for conv_file in conv_dir.glob("*.json"):
            if conv_file.name == "index.json":
                continue
            try:
                data = conv_file.read_bytes()
            except OSError:
                continue
            if _is_encrypted_blob(data) and _decrypt_json_file(data, workspace_secret) is not None:
                return True
        return False
    if authenticated_user:
        return authenticated_user == user_id
    return not _legacy_has_protected_conversations(legacy)


def get_secret_workspace_dir(
    user_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> Path:
    """Return the secret directory for the identity the caller proved.

    See :func:`_secret_namespace_dir` for how the namespace is derived.
    Secrets are stored outside the shared workspace (under
    ``~/.g4f/secret/``) so they are never synced or exposed alongside
    workspace files — similar to how cookies live under ``~/.g4f/cookies/``.

    Legacy regex-sanitised directories (``~/.g4f/secret/<sanitized_id>``
    and the older ``<workspace>/secret/<sanitized_id>``) are migrated when
    the caller proves ownership; see :func:`_legacy_can_migrate`.
    """
    if not user_id and not authenticated_user:
        return get_workspace_dir()
    effective_user_id = user_id or str(authenticated_user)
    secret_workspace = _secret_namespace_dir(
        effective_user_id, workspace_secret, authenticated_user
    )
    secret_workspace.mkdir(parents=True, exist_ok=True)
    safe_id = _legacy_safe_id(effective_user_id)
    for legacy in (
        SECRET_DIR / safe_id,
        get_workspace_dir() / "secret" / safe_id,
    ):
        if legacy == secret_workspace or not legacy.is_dir():
            continue
        if _legacy_can_migrate(
            legacy, effective_user_id, workspace_secret, authenticated_user
        ):
            _move_dir_contents(legacy, secret_workspace, effective_user_id)
    return secret_workspace


def resolve_workspace_path(
    rel_path: str,
    user_id: Optional[str] = None,
    workspace_secret: Optional[str] = None,
    for_write: bool = False,
) -> Tuple[Path, Path]:
    """Resolve a relative path to an actual filesystem path with fallback.

    When *workspace_secret* and *user_id* are provided, writes go to the
    user's secret workspace and reads first check the secret workspace, then
    fall back to the root workspace.

    Returns a tuple ``(target, workspace_root)`` where *target* is the
    resolved path to use and *workspace_root* is the workspace root that
    contains it (used for containment checks).
    """
    def _resolve_in_workspace(workspace_root: Path, candidate_rel_path: str) -> Path:
        candidate_str = _os.path.realpath(workspace_root / candidate_rel_path)
        root_str = str(workspace_root)
        candidate_key = _os.path.normcase(candidate_str)
        root_key = _os.path.normcase(root_str)
        if not (candidate_key == root_key or candidate_key.startswith(_os.path.join(root_key, ""))):
            raise ValueError("Path traversal is not allowed")
        candidate = Path(candidate_str)
        try:
            candidate.relative_to(workspace_root)
        except ValueError as exc:
            raise ValueError("Path traversal is not allowed") from exc
        return candidate

    root = get_workspace_dir().resolve()
    if workspace_secret and user_id:
        user_ws = Path(_os.path.realpath(get_secret_workspace_dir(user_id, workspace_secret)))
        target = _resolve_in_workspace(user_ws, rel_path)
        if for_write:
            return target, user_ws
        # Read: check secret workspace first, fall back to root
        if target.exists():
            return target, user_ws
        # Fall back to root workspace
        target = _resolve_in_workspace(root, rel_path)
        return target, root
    target = _resolve_in_workspace(root, rel_path)
    return target, root


def is_hidden_file(path: str) -> bool:
    """Return True if *path* is a hidden file (starts with a dot)."""
    return any(part.startswith(".") or part == "__pycache__" for part in str(path).replace("\\", "/").split("/"))


# ---------------------------------------------------------------------------
# Secret conversation storage
# ---------------------------------------------------------------------------

def _derive_key(workspace_secret: str) -> bytes:
    """Derive a 32-byte AES key from the workspace secret via SHA-256."""
    return hashlib.sha256(workspace_secret.encode("utf-8")).digest()


def _encrypt_data(data: bytes, workspace_secret: str) -> bytes:
    """Encrypt *data* with AES-256-GCM using *workspace_secret*.

    Returns a binary blob: ``nonce (12) || ciphertext || tag (16)``.
    The nonce is randomly generated for each encryption.
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import os

    key = _derive_key(workspace_secret)
    nonce = os.urandom(12)
    aesgcm = AESGCM(key)
    ciphertext: bytes = aesgcm.encrypt(nonce, data, None)
    return nonce + ciphertext


def _decrypt_data(blob: bytes, workspace_secret: str) -> Optional[bytes]:
    """Decrypt a blob produced by :func:`_encrypt_data`.

    Returns ``None`` if decryption fails (wrong key / corrupted data).
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(blob) < 28:  # 12-byte nonce + 16-byte GCM tag minimum
        return None
    key = _derive_key(workspace_secret)
    nonce = blob[:12]
    ciphertext = blob[12:]
    aesgcm = AESGCM(key)
    try:
        decrypted: bytes = aesgcm.decrypt(nonce, ciphertext, None)
        return decrypted
    except Exception:
        return None


def _encrypt_json(obj: dict[str, Any], workspace_secret: str) -> bytes:
    """Serialise *obj* to JSON and encrypt with AES-256-GCM."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _encrypt_data(raw, workspace_secret)


def _decrypt_json(blob: bytes, workspace_secret: str) -> Optional[dict[str, Any]]:
    """Decrypt a blob and parse the plaintext as JSON."""
    raw = _decrypt_data(blob, workspace_secret)
    if raw is None:
        return None
    try:
        return cast(dict[str, Any], json.loads(raw.decode("utf-8")))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def _is_encrypted_blob(data: bytes) -> bool:
    """Heuristic: check if *data* looks like an encrypted binary blob.

    Encrypted files start with the magic prefix ``G4FENC`` followed by
    a version byte.  Plaintext JSON files start with ``{``.
    """
    return data[:6] == b"G4FENC"


def _encrypt_json_file(obj: dict[str, Any], workspace_secret: str) -> bytes:
    """Encrypt *obj* as JSON with a magic header for easy identification.

    Format: ``G4FENC (6) || version (1) || nonce (12) || ciphertext || tag``
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import os

    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    key = _derive_key(workspace_secret)
    nonce = os.urandom(12)
    aesgcm = AESGCM(key)
    ciphertext: bytes = aesgcm.encrypt(nonce, raw, None)
    return b"G4FENC" + b"\x01" + nonce + ciphertext


def _decrypt_json_file(data: bytes, workspace_secret: str) -> Optional[dict[str, Any]]:
    """Decrypt and parse a file produced by :func:`_encrypt_json_file`.

    Falls back to plaintext JSON parsing if the data is not encrypted
    (for backward compatibility with previously stored plaintext files).
    """
    if not _is_encrypted_blob(data):
        # Plaintext fallback — old files stored before encryption
        try:
            return cast(dict[str, Any], json.loads(data.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    version = data[6]
    if version != 1:
        return None
    nonce = data[7:19]
    ciphertext = data[19:]
    key = _derive_key(workspace_secret)
    aesgcm = AESGCM(key)
    try:
        raw: bytes = aesgcm.decrypt(nonce, ciphertext, None)
        return cast(dict[str, Any], json.loads(raw.decode("utf-8")))
    except Exception:
        return None


def get_secret_conversation_dir(
    user_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> Path:
    """Return the conversation directory for the identity the caller proved.

    Conversations are saved as individual JSON files under
    ``~/.g4f/secret/<namespace>/conversations/`` (see
    :func:`_secret_namespace_dir`).  An index file ``index.json`` lists all
    stored conversation IDs.
    """
    secret_ws = get_secret_workspace_dir(user_id, workspace_secret, authenticated_user)
    conv_dir = secret_ws / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    return conv_dir


def save_secret_conversation(user_id: str, conversation: dict[str, Any], workspace_secret: Optional[str] = None, authenticated_user: Optional[str] = None) -> dict[str, Any]:
    """Save a single conversation to the user's secret workspace.

    *conversation* must contain an ``id`` field.  The conversation is
    written as ``<id>.json`` (encrypted with AES-256-GCM when
    *workspace_secret* is provided) and the index file is updated.

    End-to-end clients encrypt in the browser and send the finished
    ciphertext as a base64 ``blob`` field; that blob is stored verbatim so
    the server never sees the plaintext.
    """
    conv_id = conversation.get("id") if isinstance(conversation, dict) else None
    if not conv_id:
        return {"error": "Conversation must have an 'id' field"}
    safe_id = secure_filename(str(conv_id))
    if safe_id in ("", "index"):  # "index.json" is the list of all of them.
        return {"error": f"Invalid conversation id: {conv_id}"}
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    conv_file = conv_dir / f"{safe_id}.json"
    client_blob = _decode_client_blob(conversation.get("blob"))
    if client_blob is not None:
        conv_file.write_bytes(client_blob)
    elif workspace_secret:
        blob = _encrypt_json_file(conversation, workspace_secret)
        conv_file.write_bytes(blob)
    else:
        conv_file.write_text(json.dumps(conversation, ensure_ascii=False, indent=2), encoding="utf-8")
    if workspace_secret:
        _record_workspace_secret_verifier(user_id, workspace_secret)
    _update_secret_conversation_index(user_id, conversation, workspace_secret, authenticated_user)
    return {"saved": True, "id": conv_id, "path": str(conv_file.name), "encrypted": bool(workspace_secret or client_blob)}


def _decode_client_blob(blob: Any) -> Optional[bytes]:
    """Decode a base64 ciphertext blob uploaded by an end-to-end client.

    Returns ``None`` when *blob* is absent or not valid base64, so callers
    fall back to server-side encryption.
    """
    if not isinstance(blob, str) or not blob:
        return None
    try:
        data = base64.b64decode(blob, validate=True)
    except Exception:
        return None
    return data or None


def _update_secret_conversation_index(user_id: str, conversation: dict[str, Any], workspace_secret: Optional[str] = None, authenticated_user: Optional[str] = None) -> None:
    """Update the index file with a summary of *conversation*."""
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    index_file = conv_dir / "index.json"
    index: list[Any] = []
    if index_file.exists():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            index = []
    conv_id = conversation.get("id")
    # Remove existing entry for this conversation
    index = [e for e in index if e.get("id") != conv_id]
    # Add fresh entry. End-to-end uploads carry items_count because their
    # items stay encrypted client-side and are not visible here.
    items_count = conversation.get("items_count")
    if not isinstance(items_count, int):
        items_count = len(conversation.get("items") or [])
    entry = {
        "id": conv_id,
        "title": conversation.get("title") or conversation.get("new_title") or "",
        "updated": conversation.get("updated"),
        "added": conversation.get("added"),
        "items_count": items_count,
    }
    index.append(entry)
    # Sort by updated descending
    index.sort(key=lambda e: e.get("updated") or e.get("added") or 0, reverse=True)
    index_file.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def list_secret_conversations(
    user_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> list[Any]:
    """Return the conversation index for the identity the caller proved.

    Without the workspace secret (or Basic auth) this lists only the
    plaintext namespace, never a secret-protected user's metadata.
    """
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    index_file = conv_dir / "index.json"
    if index_file.exists():
        try:
            return cast(list[Any], json.loads(index_file.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            return []
    return []


def get_secret_conversation(user_id: str, conv_id: str, workspace_secret: Optional[str] = None, authenticated_user: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Retrieve a single secret conversation by ID.

    If *workspace_secret* is provided, encrypted files are decrypted.
    Plaintext files (stored before encryption was enabled) are read as-is.
    """
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    safe_id = secure_filename(str(conv_id))
    conv_file = conv_dir / f"{safe_id}.json"
    if not conv_file.exists():
        return None
    try:
        raw = conv_file.read_bytes()
    except OSError:
        return None
    return _decrypt_json_file(raw, workspace_secret or "")


def get_secret_conversation_blob(
    user_id: str,
    conv_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> Optional[bytes]:
    """Return the stored ciphertext of a conversation without decrypting it.

    Used by end-to-end clients that decrypt locally, so the plaintext never
    reaches the server. Returns ``None`` when the conversation is missing.
    """
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    safe_id = secure_filename(str(conv_id))
    conv_file = conv_dir / f"{safe_id}.json"
    if not conv_file.exists():
        return None
    try:
        return conv_file.read_bytes()
    except OSError:
        return None


def delete_secret_conversation(
    user_id: str,
    conv_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> bool:
    """Delete a secret conversation and update the index.

    Deletion is namespace-scoped like reads: without the workspace secret
    (or Basic auth) a secret-protected conversation cannot be deleted.
    """
    conv_dir = get_secret_conversation_dir(user_id, workspace_secret, authenticated_user)
    safe_id = secure_filename(str(conv_id))
    conv_file = conv_dir / f"{safe_id}.json"
    deleted = False
    if conv_file.exists():
        conv_file.unlink()
        deleted = True
    # Update index
    index_file = conv_dir / "index.json"
    if index_file.exists():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
            index = [e for e in index if e.get("id") != conv_id]
            index_file.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        except (json.JSONDecodeError, OSError):
            pass
    return deleted

# ---------------------------------------------------------------------------
# Cross-device workspace secret sharing
# ---------------------------------------------------------------------------

def _secret_requests_namespace_dir(user_id: str) -> Path:
    return SECRET_DIR / _storage_key("requests", user_id)


def _get_secret_requests_dir(user_id: str) -> Path:
    """Return the directory for pending secret-sharing requests.

    Requests are keyed by user id alone because the requesting device does
    not know the workspace secret yet; each request is instead protected by
    a per-request creator token (see :func:`create_secret_request`), and
    listing/confirming requires proof of the workspace secret.
    """
    req_dir = _secret_requests_namespace_dir(user_id) / "secret_requests"
    req_dir.mkdir(parents=True, exist_ok=True)
    return req_dir


def _workspace_secret_verifier(user_id: str, workspace_secret: str) -> str:
    return _storage_key("verifier", user_id, workspace_secret)


def _record_workspace_secret_verifier(user_id: str, workspace_secret: str) -> None:
    """Remember which workspace secret owns *user_id*'s secret namespace.

    Recorded on first use only (first claim wins): later saves under a
    different secret land in a different namespace and must not silently
    rebind the account, or anyone could claim a user id by saving under it.
    Rotating a workspace secret therefore also requires removing
    ``verifier.json`` from the requests namespace on the server.
    """
    if not workspace_secret:
        return
    verifier_file = _secret_requests_namespace_dir(user_id) / "verifier.json"
    if verifier_file.exists():
        return
    verifier_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(verifier_file, "x", encoding="utf-8") as handle:
            json.dump(
                {"verifier": _workspace_secret_verifier(user_id, workspace_secret)},
                handle,
            )
    except FileExistsError:
        pass


def _stored_workspace_secret_verifier(user_id: str) -> Optional[str]:
    verifier_file = _secret_requests_namespace_dir(user_id) / "verifier.json"
    try:
        data = json.loads(verifier_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    verifier = data.get("verifier") if isinstance(data, dict) else None
    return verifier if isinstance(verifier, str) and verifier else None


def _check_workspace_secret_proof(
    user_id: str,
    workspace_secret: Optional[str],
    authenticated_user: Optional[str],
) -> None:
    """Raise ``PermissionError`` unless the caller proved ownership.

    Proof is a validated Basic-auth username equal to *user_id*, or the
    workspace secret.  When a verifier is on record the secret must match
    it; before any secret has been recorded (first pairing) any non-empty
    secret is accepted, which only exposes request metadata — polling a
    request still requires its creator token.
    """
    if authenticated_user:
        if authenticated_user == user_id:
            return
        raise PermissionError("Authenticated user does not match x-user-id")
    if not workspace_secret:
        raise PermissionError(
            "Workspace secret is required (provide x-workspace-secret header)"
        )
    verifier = _stored_workspace_secret_verifier(user_id)
    if verifier is not None and not hmac.compare_digest(
        verifier, _workspace_secret_verifier(user_id, workspace_secret)
    ):
        raise PermissionError("Workspace secret does not match this user")


def create_secret_request(user_id: str, device_name: str = "") -> dict[str, Any]:
    """Create a pending secret-sharing request from a new device.

    Returns ``request_id``, ``status`` and a one-time ``request_token``.
    Only the token's hash is stored; polling or cancelling the request
    requires presenting the token, so knowing the user id and request id
    is not enough to collect the confirmed workspace secret (#3653).
    """
    import uuid

    request_id = uuid.uuid4().hex
    request_token = _secrets.token_urlsafe(32)
    req_dir = _get_secret_requests_dir(user_id)
    req_file = req_dir / f"{request_id}.json"
    now = _time_module.time()
    request_data = {
        "id": request_id,
        "user_id": user_id,
        "device_name": device_name or "unknown",
        "status": "pending",  # pending -> confirmed -> completed
        "created": now,
        "expires": now + 300,  # 5-minute expiry
        "secret": None,  # filled in by the confirming device
        "token_hash": _storage_key("request-token", request_token),
    }
    req_file.write_text(json.dumps(request_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"request_id": request_id, "status": "pending", "request_token": request_token}


def list_secret_requests(
    user_id: str,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> list[Any]:
    """List pending secret-sharing requests for the online device.

    Requires proof of ownership (see :func:`_check_workspace_secret_proof`);
    raises ``PermissionError`` without it.  Expired requests (older than
    5 minutes) are automatically removed.  Neither the confirmed secret
    nor the creator-token hash is exposed.
    """
    _check_workspace_secret_proof(user_id, workspace_secret, authenticated_user)
    req_dir = _get_secret_requests_dir(user_id)
    now = _time_module.time()
    requests = []
    for req_file in req_dir.glob("*.json"):
        try:
            data = json.loads(req_file.read_text(encoding="utf-8"))
            if data.get("expires", 0) < now and data.get("status") != "completed":
                req_file.unlink(missing_ok=True)
                continue
            safe = {
                k: v for k, v in data.items() if k not in ("secret", "token_hash")
            }
            requests.append(safe)
        except (json.JSONDecodeError, OSError):
            continue
    requests.sort(key=lambda r: r.get("created", 0), reverse=True)
    return requests


def confirm_secret_request(
    user_id: str,
    request_id: str,
    workspace_secret: str,
    authenticated_user: Optional[str] = None,
) -> dict[str, Any]:
    """Confirm a pending secret request by providing the workspace secret.

    Called by the online device that already has the secret.  If a verifier
    is on record, the secret must match it — otherwise anyone who knows a
    user id could confirm a victim's pending request with an attacker-chosen
    secret and have the new device sync under it.  Raises
    ``PermissionError`` on a mismatch.
    """
    verifier = _stored_workspace_secret_verifier(user_id)
    if verifier is not None and not hmac.compare_digest(
        verifier, _workspace_secret_verifier(user_id, workspace_secret)
    ):
        raise PermissionError("Workspace secret does not match this user")
    if authenticated_user and authenticated_user != user_id:
        raise PermissionError("Authenticated user does not match x-user-id")
    req_dir = _get_secret_requests_dir(user_id)
    safe_id = secure_filename(str(request_id))
    req_file = req_dir / f"{safe_id}.json"
    if not req_file.exists():
        return {"error": "Request not found"}
    try:
        data = json.loads(req_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"error": "Invalid request file"}
    if data.get("status") != "pending":
        return {"error": f"Request is not pending (status={data.get('status')})"}
    if data.get("expires", 0) < _time_module.time():
        # The new device only gets "expired" for it.
        req_file.unlink(missing_ok=True)
        return {"error": "Request has expired"}
    data["status"] = "confirmed"
    data["secret"] = workspace_secret
    data["confirmed_at"] = _time_module.time()
    req_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    _record_workspace_secret_verifier(user_id, workspace_secret)
    return {"confirmed": True, "request_id": request_id}


def _request_token_matches(data: dict[str, Any], request_token: Optional[str]) -> bool:
    token_hash = data.get("token_hash")
    if not request_token or not isinstance(token_hash, str) or not token_hash:
        return False
    return hmac.compare_digest(
        token_hash, _storage_key("request-token", request_token)
    )


def poll_secret_request(
    user_id: str, request_id: str, request_token: Optional[str] = None
) -> dict[str, Any]:
    """Poll a secret request to check if it has been confirmed.

    The creator token issued by :func:`create_secret_request` is required;
    without it the result is ``{"status": "forbidden"}`` and the request is
    left untouched, so a stranger who knows the user id and request id
    cannot collect (or burn) the confirmed workspace secret.  On success
    the secret is returned exactly once and the request is deleted.
    """
    req_dir = _get_secret_requests_dir(user_id)
    safe_id = secure_filename(str(request_id))
    req_file = req_dir / f"{safe_id}.json"
    if not req_file.exists():
        return {"status": "not_found"}
    try:
        data = json.loads(req_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"status": "error", "error": "Invalid request file"}
    if not _request_token_matches(data, request_token):
        return {"status": "forbidden", "request_id": request_id}
    now = _time_module.time()
    if data.get("expires", 0) < now and data.get("status") != "completed":
        req_file.unlink(missing_ok=True)
        return {"status": "expired"}
    if data.get("status") == "confirmed":
        req_file.unlink(missing_ok=True)
        return {
            "status": "confirmed",
            "secret": data.get("secret"),
            "request_id": request_id,
        }
    return {"status": data.get("status", "pending"), "request_id": request_id}


def delete_secret_request(
    user_id: str,
    request_id: str,
    request_token: Optional[str] = None,
    workspace_secret: Optional[str] = None,
    authenticated_user: Optional[str] = None,
) -> bool:
    """Cancel a secret-sharing request.

    The creating device cancels with its creator token; the online device
    cancels with proof of the workspace secret (or Basic auth).  Raises
    ``PermissionError`` when neither is presented for an existing request.
    """
    req_dir = _get_secret_requests_dir(user_id)
    safe_id = secure_filename(str(request_id))
    req_file = req_dir / f"{safe_id}.json"
    if not req_file.exists():
        return False
    try:
        data = json.loads(req_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        data = {}
    if not _request_token_matches(data, request_token):
        _check_workspace_secret_proof(user_id, workspace_secret, authenticated_user)
    req_file.unlink()
    return True


# ---------------------------------------------------------------------------
# Whitelisted modules
# ---------------------------------------------------------------------------

#: Modules that are allowed inside the safe execution sandbox.
SAFE_MODULES: FrozenSet[str] = frozenset(
    {
        "__future__",
        "concurrent",
        "warnings",
        "urllib3",
        "urllib3.exceptions",
        "uuid",
        "secrets",
        # Math / numeric
        "math",
        "cmath",
        "decimal",
        "fractions",
        "statistics",
        "random",
        "numbers",
        # String / text
        "string",
        "re",
        "textwrap",
        "unicodedata",
        "difflib",
        "fnmatch",
        # Data structures
        "json",
        "csv",
        "collections",
        "heapq",
        "bisect",
        "array",
        "queue",
        # Functional
        "itertools",
        "functools",
        "operator",
        # Type system
        "typing",
        "types",
        "abc",
        "dataclasses",
        "enum",
        # Time / date
        "datetime",
        "time",
        "calendar",
        # I/O
        "io",
        # Async
        "asyncio",
        # Encoding / hashing
        "base64",
        "hashlib",
        "hmac",
        "binascii",
        "codecs",
        "struct",
        # URL / HTTP
        "urllib",
        "urllib.parse",
        "http",
        "http.client",
        # Compression
        "gzip",
        "zlib",
        # Misc safe stdlib
        "copy",
        "pprint",
        "reprlib",
        "contextlib",
        # Third-party HTTP (used by providers)
        "aiohttp",
        "requests",
        # gpt4free itself
        "g4f",
        # wasmtime
        "wasmtime",
        # Restricted os shim (only urandom and safe read-only attrs exposed)
        "os",
    }
)


# ---------------------------------------------------------------------------
# Security limits
# ---------------------------------------------------------------------------

#: Wall-clock seconds allowed for a single :func:`execute_safe_code` call.
MAX_EXEC_TIMEOUT: float = 30.0

#: Maximum Python call depth inside the sandbox (enforced per thread by
#: :func:`_limited_depth`).  The default CPython limit is 1 000; using a
#: lower value catches infinite-recursion attacks early.
MAX_RECURSION_DEPTH: int = 500

#: Maximum number of UTF-8 bytes captured from *each* of stdout and stderr.
#: Writes beyond this limit are silently dropped and a truncation notice is
#: appended to stderr.
MAX_OUTPUT_BYTES: int = 65_536  # 64 KiB


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------


class _LimitedStringIO(io.StringIO):
    """StringIO that stops accepting writes once *max_bytes* of UTF-8 content
    have been accumulated.  Additional writes are silently discarded and
    ``truncated`` is set to ``True``."""

    def __init__(self, max_bytes: int = MAX_OUTPUT_BYTES) -> None:
        super().__init__()
        self._max_bytes = max_bytes
        self._bytes_written = 0
        self.truncated = False

    def write(self, s: str) -> int:
        if self._bytes_written >= self._max_bytes:
            self.truncated = True
            return 0
        encoded = s.encode("utf-8", errors="replace")
        remaining = self._max_bytes - self._bytes_written
        if len(encoded) > remaining:
            s = encoded[:remaining].decode("utf-8", errors="replace")
            self.truncated = True
        n = super().write(s)
        self._bytes_written += len(s.encode("utf-8", errors="replace"))
        return n


@contextlib.contextmanager
def _limited_depth(max_depth: int) -> Iterator[None]:
    """Bound the Python call depth of the *current thread* to *max_depth*.

    A profile hook counts calls in this thread only. ``sys.setrecursionlimit``
    would be process-wide: while sandboxed code ran, every other thread (the
    event loop, other requests) would hit ``RecursionError`` once its own
    stack was deeper than *max_depth*. If the thread already has a hook (an
    enclosing sandbox call, a profiler), it is left in place.
    """
    if sys.getprofile() is not None:
        yield
        return
    depth = 0

    def hook(frame: types.FrameType, event: str, arg: Any) -> None:
        nonlocal depth
        if event == "call":
            depth += 1
            if depth > max_depth:
                depth -= 1  # the frame never starts, so no "return" follows
                raise RecursionError(
                    f"maximum recursion depth exceeded (sandbox limit {max_depth})"
                )
        elif event == "return":
            depth -= 1

    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(None)


class _SandboxTimeout(BaseException):
    """Raised inside a sandbox thread whose execution timed out.

    A BaseException so sandboxed ``except Exception`` handlers don't catch it.
    """


def _stop_thread(thread: threading.Thread, attempts: int = 5, wait: float = 0.2) -> bool:
    """Raise :class:`_SandboxTimeout` inside *thread* until it exits.

    Python threads cannot be killed, and an abandoned ``while True: pass``
    would otherwise spin forever, hold the GIL and slow down the whole
    process (and keep the lowered recursion limit in place). A pure-Python
    loop sees the async exception within a few bytecodes; code blocked in a
    C call only once that call returns. Returns whether the thread stopped.
    """
    try:
        import ctypes
        set_async_exc = ctypes.pythonapi.PyThreadState_SetAsyncExc
    except (ImportError, AttributeError):  # not CPython
        return False
    for _ in range(attempts):
        if not thread.is_alive() or thread.ident is None:
            break
        set_async_exc(ctypes.c_ulong(thread.ident), ctypes.py_object(_SandboxTimeout))
        thread.join(wait)
    return not thread.is_alive()


def _exec_in_thread(
    compiled: Any,
    safe_globals: Dict[str, Any],
    local_vars: Dict[str, Any],
    max_depth: int,
    exc_box: List[Any],
) -> None:
    """Run *compiled* code with a bounded recursion depth.

    The depth is bounded per thread by :func:`_limited_depth`.
    stdout / stderr capture is handled by
    the custom ``print`` injected into the sandbox builtins — no global
    ``sys.stdout`` redirection is performed so an abandoned timeout thread
    cannot corrupt the caller's output streams.

    Any exception is stored in *exc_box* (a one-element list) so the caller
    can inspect it without needing to join the thread.

    This function is designed to run in a *daemon* thread so that it is
    automatically discarded when the process exits, even if the sandboxed
    code is stuck in an infinite loop.
    """
    try:
        # Use safe_globals as both globals and locals so that top-level
        # imports (e.g. ``from aiohttp import ClientSession``) are stored in
        # the same namespace that class method ``__globals__`` points to.
        # Otherwise imports land only in the locals dict and are invisible
        # to class methods (NameError at call time).
        with _limited_depth(max_depth):
            exec(compiled, safe_globals, safe_globals)  # noqa: S102
    except _SandboxTimeout:
        pass  # stopped by execute_safe_code after the timeout
    except Exception:  # noqa: BLE001
        exc_box.append(traceback.format_exc())


#: Cache of workspace modules loaded by :func:`_load_workspace_module`.
#: Kept separate from :data:`sys.modules` so sandboxed imports can never
#: resolve to a module the host process already imported.
#: path of the file -> (its mtime and size, the module). By path: two folders
#: can both have a "utils.py".
_WORKSPACE_MODULE_CACHE: Dict[str, Tuple[Tuple[int, int], types.ModuleType]] = {}


def _load_workspace_module(
    name: str,
    workspace: Path,
    globals_dict: Optional[Dict[str, Any]],
    fromlist: tuple[Any, ...] = (),
    level: int = 0,
) -> Optional[types.ModuleType]:
    """Try to load *name* as a ``.py`` file from the workspace.

    Searches recursively for ``<name>.py`` (or ``<name>/__init__.py`` for
    packages) anywhere under *workspace*.  If found, executes it inside the
    sandbox and returns the resulting module object.  Returns ``None`` if no
    matching file exists.

    The directory of ``__file__`` in *globals_dict* (if set) is searched
    first so sibling modules are found quickly, then the entire workspace is
    searched recursively as a fallback.

    The loaded module is cached in :data:`_WORKSPACE_MODULE_CACHE` so
    subsequent imports return the same object.  The real :data:`sys.modules`
    is deliberately *not* used: it holds every module the host process has
    already imported, and returning one of those would hand sandboxed code a
    module that is not in :data:`SAFE_MODULES` (e.g. ``subprocess``).

    Args:
        name: Top-level module name (e.g. ``"freegpt_wasm_signer"``).
        workspace: Workspace root directory to search.
        globals_dict: Globals dict of the calling frame (used to find
            ``__file__`` for sibling-first lookup).
        fromlist: ``fromlist`` argument from the import statement.
        level: Relative import level (always 0 for absolute imports).
    """
    # Only handle simple top-level names (no dots).
    if "." in name:
        return None

    # Never resolve a name that the interpreter can already import: the
    # recursive search below would otherwise find stdlib / site-packages
    # sources inside the workspace (e.g. ``.venv/lib/python3.14/subprocess.py``)
    # and load them, bypassing the SAFE_MODULES allowlist.
    try:
        if importlib.util.find_spec(name) is not None:
            return None
    except (ImportError, AttributeError, ValueError):
        pass

    # Build search directories: __file__ dir first, then workspace root
    search_dirs: List[Path] = []
    if globals_dict:
        cur_file = globals_dict.get("__file__")
        if cur_file:
            search_dirs.append(Path(cur_file).parent)
    search_dirs.append(workspace)

    source_path: Optional[Path] = None
    for d in search_dirs:
        py_file = d / f"{name}.py"
        pkg_init = d / name / "__init__.py"
        if py_file.is_file():
            source_path = py_file
            break
        elif pkg_init.is_file():
            source_path = pkg_init
            break
    else:
        # Recursive fallback: search entire workspace
        for candidate in workspace.rglob(f"{name}.py"):
            # Skip .pa.py files — those are providers, not importable modules
            if not candidate.name.endswith(".pa.py"):
                source_path = candidate
                break
        if source_path is None:
            for candidate in workspace.rglob(f"{name}/__init__.py"):
                source_path = candidate
                break

    if source_path is None:
        return None

    # Return cached module if already loaded and not edited since
    source_path = source_path.resolve()
    stat = source_path.stat()
    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _WORKSPACE_MODULE_CACHE.get(str(source_path))
    if cached is not None and cached[0] == signature:
        return cached[1]

    # Read and execute the module source in a sandbox
    code = source_path.read_text(encoding="utf-8")
    module = types.ModuleType(name)
    module.__file__ = str(source_path)
    module.__name__ = name
    if source_path.name == "__init__.py":
        module.__path__ = [str(source_path.parent)]
        module.__package__ = name
    else:
        module.__package__ = ""

    # Build sandbox globals for the module
    # file_path: relative open() in a module resolves next to the module
    # (e.g. a .wasm shipped beside it), not in the workspace root.
    module_globals = _make_safe_globals(SAFE_MODULES, file_path=source_path)
    module_globals["__file__"] = str(source_path)
    module_globals["__name__"] = name
    module_globals["__package__"] = module.__package__
    module.__dict__.update(module_globals)

    try:
        compiled = compile(code, str(source_path), "exec")
    except SyntaxError:
        raise ImportError(
            f"Syntax error in workspace module '{name}' "
            f"({source_path}):\n{traceback.format_exc()}"
        )

    # Execute in the current thread (no timeout — module loading is expected
    # to be fast and we need the module object synchronously).
    try:
        with _limited_depth(MAX_RECURSION_DEPTH):
            exec(compiled, module.__dict__, module.__dict__)  # noqa: S102
    except Exception:
        raise ImportError(
            f"Failed to load workspace module '{name}' "
            f"({source_path}):\n{traceback.format_exc()}"
        )

    _WORKSPACE_MODULE_CACHE[str(source_path)] = (signature, module)
    return module


# ---------------------------------------------------------------------------
# Restricted os shim
# ---------------------------------------------------------------------------


def _make_restricted_os() -> types.ModuleType:
    """Return a restricted ``os`` module that only exposes safe, read-only
    attributes (``urandom``, ``name``, ``sep``, ``linesep``, ``altsep``,
    ``pathsep``).  All filesystem, process, and environment operations are
    absent.
    """
    _SAFE_OS_ATTRS = frozenset(
        {
            "urandom",
            "name",
            "sep",
            "linesep",
            "altsep",
            "pathsep",
        }
    )
    shim = types.ModuleType("os")
    for attr in _SAFE_OS_ATTRS:
        if hasattr(_os, attr):
            setattr(shim, attr, getattr(_os, attr))
    shim.__name__ = "os"
    return shim


def _make_restricted_import(allowed: FrozenSet[str]) -> Callable[..., Any]:
    """Return a ``__import__`` replacement that only allows *allowed* modules."""
    original = _builtins.__import__

    # Sensitive g4f submodules that must never be accessible inside a sandbox,
    # regardless of the top-level module being in *allowed*.
    _BLOCKED_SUBMODULES: FrozenSet[str] = frozenset(
        {
            # API-key / credential management
            "g4f.tools.auth",
            "g4f.tools.run_tools",
            # App config (holds g4f_api_key, disable_custom_api_key, …)
            "g4f.config",
            # Cookie / session storage
            "g4f.cookies",
            # Internals that expose auth helpers transitively
            "g4f.providers.retry_provider",
            "g4f.providers.config_provider",
            # Block the entire Provider package; only specific safe submodules are
            # explicitly permitted via _ALLOWED_G4F_SUBPATHS below.
            "g4f.Provider",
        }
    )

    # Explicit allowlist for g4f sub-paths that would otherwise be blocked.
    # Checked *before* the blocklist so these entries take priority.
    _ALLOWED_G4F_SUBPATHS: FrozenSet[str] = frozenset(
        {
            "g4f.Provider.helper",
            "g4f.Provider.base_provider",
            "g4f.Provider.template",
            "g4f.typing",
        }
    )

    def _restricted_import(name: str, globals: Optional[Dict[str, Any]] = None, locals: Optional[Dict[str, Any]] = None, fromlist: Any = (), level: int = 0) -> Any:
        if level > 0:
            raise ImportError(
                "Relative imports are not allowed inside a .pa.py sandbox."
            )
        base = name.split(".")[0]
        # Return the restricted os shim instead of the real os module.
        if base == "os":
            _os_shim = _make_restricted_os()
            if name == "os":
                return _os_shim
            # Handle "os.submodule" — try to resolve from the shim
            shim_obj: Any = _os_shim
            for part in name.split(".")[1:]:
                shim_obj = getattr(shim_obj, part, None)
                if shim_obj is None:
                    raise ImportError(
                        f"'{name}' is not available in the restricted os shim."
                    )
            return shim_obj
        if base not in allowed:
            # Before rejecting, check if it's a workspace module (sibling .py file).
            workspace = get_workspace_dir()
            ws_module = _load_workspace_module(
                base, workspace, globals, fromlist, level
            )
            if ws_module is not None:
                # Handle submodule imports (e.g. "pkg.sub")
                if name != base:
                    # Try to resolve the full dotted path from the loaded module
                    sub_obj: Any = ws_module
                    for part in name.split(".")[1:]:
                        sub_obj = getattr(sub_obj, part, None)
                        if sub_obj is None:
                            raise ImportError(
                                f"Cannot find submodule '{name}' in workspace module '{base}'."
                            )
                    return sub_obj
                return ws_module
            raise ImportError(
                f"Import of '{name}' is not allowed in safe execution mode.\n"
                f"Allowed top-level modules: {', '.join(sorted(allowed))}"
            )
        # Explicit allowlist takes priority over the blocklist below.
        # This permits e.g. "g4f.Provider.helper" even though "g4f.Provider"
        # is blocked.
        for allowed_sub in _ALLOWED_G4F_SUBPATHS:
            if name == allowed_sub or name.startswith(allowed_sub + "."):
                return original(name, globals, locals, fromlist, level)
        # Block sensitive g4f submodules even though g4f itself is allowed.
        if name in _BLOCKED_SUBMODULES:
            raise ImportError(
                f"Import of '{name}' is not allowed inside a .pa.py sandbox "
                f"for security reasons."
            )
        # Also block when a blocked submodule is the parent of a deeper import
        # (e.g. "g4f.tools.auth.something", "g4f.Provider.OpenAI").
        for blocked in _BLOCKED_SUBMODULES:
            if name.startswith(blocked + "."):
                raise ImportError(
                    f"Import of '{name}' is not allowed inside a .pa.py sandbox "
                    f"for security reasons."
                )
        return original(name, globals, locals, fromlist, level)

    return _restricted_import


def _make_safe_globals(
    allowed: FrozenSet[str] = SAFE_MODULES,
    stdout_buf: Optional[io.StringIO] = None,
    stderr_buf: Optional[io.StringIO] = None,
    file_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return a ``globals`` dict suitable for sandboxed ``exec``."""
    workspace = get_workspace_dir()

    # Build a reduced copy of the real built-ins
    _blocked = frozenset(
        {"exec", "eval", "compile", "input", "breakpoint", "__import__"}
    )
    safe_builtins: Dict[str, Any] = {
        k: getattr(_builtins, k) for k in dir(_builtins) if k not in _blocked
    }

    # Provide a workspace-scoped open()
    def _safe_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        """open() restricted to the workspace directory."""
        path = Path(file)
        if not path.is_absolute():
            if file_path is None:
                path = workspace / path
            else:
                # Relative to the calling file, keeping subdirectories. A read
                # that misses there falls back to the workspace root, where
                # relative paths used to resolve for workspace modules.
                local = file_path.parent / path
                if local.exists() or any(c in mode for c in "wax+"):
                    path = local
                else:
                    path = workspace / path
        try:
            resolved = path.resolve()
            ws_resolved = workspace.resolve()
            # is_relative_to, not a string prefix: "/ws2" starts with "/ws".
            if not resolved.is_relative_to(ws_resolved):
                raise PermissionError(
                    f"File access outside workspace is denied: '{file}'. "
                    f"Workspace: {workspace}"
                )
        except (ValueError, OSError) as exc:
            raise PermissionError(f"Invalid file path: '{file}'") from exc
        return open(resolved, mode, *args, **kwargs)

    safe_builtins["open"] = _safe_open
    safe_builtins["__import__"] = _make_restricted_import(allowed)

    # Override print / input so stdout/stderr stay local to this sandbox
    # execution and are never written to the real sys.stdout/stderr.  This
    # avoids the global-state side-effect that contextlib.redirect_stdout
    # would cause when the thread is abandoned after a timeout.
    if stdout_buf is not None:
        _real_print = _builtins.print

        def _safe_print(*args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("file", stdout_buf)
            _real_print(*args, **kwargs)

        safe_builtins["print"] = _safe_print

    return {
        "__builtins__": safe_builtins,
        "__name__": "__pa_provider__",
    }


# ---------------------------------------------------------------------------
# Execution result
# ---------------------------------------------------------------------------


class SafeExecutionResult:
    """Holds the outcome of a sandboxed code execution."""

    def __init__(
        self,
        success: bool,
        stdout: str = "",
        stderr: str = "",
        result: Any = None,
        error: Optional[str] = None,
        locals: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.success = success
        self.stdout = stdout
        self.stderr = stderr
        self.result = result
        self.error = error
        self.locals: Dict[str, Any] = locals or {}

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "success": self.success,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }
        if self.error:
            data["error"] = self.error
        if self.result is not None:
            try:
                json.dumps(self.result)
                data["result"] = self.result
            except (TypeError, ValueError):
                data["result"] = repr(self.result)
        return data


# ---------------------------------------------------------------------------
# Safe executor
# ---------------------------------------------------------------------------


def execute_safe_code(
    code: str,
    extra_globals: Optional[Dict[str, Any]] = None,
    allowed_modules: FrozenSet[str] = SAFE_MODULES,
    timeout: Optional[float] = MAX_EXEC_TIMEOUT,
    max_depth: int = MAX_RECURSION_DEPTH,
    file_path: "Optional[str | Path]" = None,
    allow_network: bool = True,
) -> SafeExecutionResult:
    """Execute *code* inside a safe sandbox with whitelisted module imports.

    The execution runs in a dedicated thread so that a wall-clock *timeout*
    can be enforced without blocking the caller's event loop.  A per-thread
    call-depth limit guards against stack-overflow attacks.  Both
    stdout and stderr are capped at :data:`MAX_OUTPUT_BYTES`.

    Args:
        code: Python source code to execute.
        extra_globals: Additional names injected into the execution globals.
        allowed_modules: Frozenset of top-level module names that may be imported.
        timeout: Wall-clock seconds before the execution is abandoned.  Pass
            ``None`` to disable.  Defaults to :data:`MAX_EXEC_TIMEOUT`.
        max_depth: Maximum recursion depth inside the sandbox.  Defaults to
            :data:`MAX_RECURSION_DEPTH`.
        file_path: When provided, sets ``__file__`` in the sandbox globals so
            the executed code can reference its own location (e.g. to load
            sibling files relative to the ``.pa.py`` file).

    Returns:
        :class:`SafeExecutionResult` containing captured stdout/stderr, any
        ``result`` variable assigned in the code, or error information.
    """
    if len(code) > 262_144:
        return SafeExecutionResult(success=False, error="Code exceeds 256 KiB sandbox limit")
    if not allow_network:
        from .sandbox import NETWORK_MODULES
        allowed_modules = frozenset(m for m in allowed_modules
                                    if m.split(".")[0] not in NETWORK_MODULES)
    stdout_buf = _LimitedStringIO(MAX_OUTPUT_BYTES)
    stderr_buf = _LimitedStringIO(MAX_OUTPUT_BYTES)

    safe_globals = _make_safe_globals(
        allowed_modules, stdout_buf=stdout_buf, stderr_buf=stderr_buf, file_path=None if file_path is None else Path(file_path)
    )
    if file_path is not None:
        safe_globals["__file__"] = str(Path(file_path).resolve())
    if extra_globals:
        safe_globals.update(extra_globals)

    # Compile outside the thread so SyntaxErrors surface immediately.
    try:
        compiled = compile(code, "<pa_provider>", "exec")
    except SyntaxError:
        return SafeExecutionResult(
            success=False,
            stdout="",
            stderr="",
            error=traceback.format_exc(),
        )

    # Run in a daemon thread with timeout and recursion-depth enforcement.
    # We use a raw daemon Thread (not ThreadPoolExecutor) so that if the
    # sandboxed code runs forever the thread is discarded when the process
    # exits rather than blocking interpreter shutdown.
    exc_box: List[Any] = []
    thread = threading.Thread(
        target=_exec_in_thread,
        args=(compiled, safe_globals, safe_globals, max_depth, exc_box),
        daemon=True,
        name="g4f-sandbox",
    )
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        # Timeout hit: stop the thread. If it is stuck in a C call it stays
        # behind as a daemon thread, reaped when the process exits.
        stopped = _stop_thread(thread)
        stdout = stdout_buf.getvalue()
        stderr = stderr_buf.getvalue()
        if stdout_buf.truncated or stderr_buf.truncated:
            stderr += "\n[Output truncated: size limit reached]"
        return SafeExecutionResult(
            success=False,
            stdout=stdout,
            stderr=stderr,
            error=(
                f"Execution timed out after {timeout:.1f} s. "
                + ("The execution was stopped." if stopped else "The thread has been abandoned.")
            ),
        )

    if exc_box:
        return SafeExecutionResult(
            success=False,
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            error=exc_box[0],
        )

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()
    if stdout_buf.truncated or stderr_buf.truncated:
        stderr += "\n[Output truncated: size limit reached]"

    return SafeExecutionResult(
        success=True,
        stdout=stdout,
        stderr=stderr,
        result=safe_globals.get("result"),
        locals=safe_globals,
    )


# ---------------------------------------------------------------------------
# .pa.py provider loader
# ---------------------------------------------------------------------------


def load_pa_provider(file_path: "str | Path") -> Optional[Type[Any]]:
    """Load a ``.pa.py`` file and return the provider class it defines.

    The file is executed inside the safe sandbox.  The module is expected to
    define a class named ``Provider``; if that name is absent the first class
    with a ``create_completion`` or ``create_async_generator`` attribute is
    returned instead.

    Args:
        file_path: Path to the ``.pa.py`` file.

    Returns:
        The provider class, or ``None`` if none could be found.

    Raises:
        FileNotFoundError: If *file_path* does not exist.
        ValueError: If *file_path* does not end with ``.pa.py``.
        RuntimeError: If the file fails to execute.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PA provider file not found: {file_path}")
    if not file_path.name.endswith(".pa.py"):
        raise ValueError(f"File must have .pa.py extension: {file_path}")

    code = file_path.read_text(encoding="utf-8")
    result = execute_safe_code(code, file_path=file_path, timeout=1, max_depth=100)

    if not result.success:
        raise RuntimeError(
            f"Failed to load PA provider from {file_path}:\n{result.error}"
        )

    # Prefer an explicit 'Provider' name
    provider_class = result.locals.get("Provider")
    if provider_class is not None:
        return cast(Type[Any], provider_class)

    # Fall back to any class that looks like a provider
    for obj in result.locals.values():
        if isinstance(obj, type) and (
            hasattr(obj, "create_completion") or hasattr(obj, "create_async_generator")
        ):
            return obj

    return None


def list_pa_providers(directory: "Optional[str | Path]" = None) -> Tuple[Path, List[Path]]:
    """Return all ``.pa.py`` files found (recursively) in *directory*.

    Args:
        directory: Directory to search.  Defaults to the workspace.

    Returns:
        Sorted list of :class:`pathlib.Path` objects.
    """
    if directory is None:
        directory = get_workspace_dir()
    directory = Path(directory)
    if not directory.exists():
        return directory, []
    return directory, sorted(directory.rglob("*.pa.py"))


# ---------------------------------------------------------------------------
# PA Provider Registry
# ---------------------------------------------------------------------------


class PaProviderRegistry:
    """Singleton registry for PA providers loaded from the workspace.

    Each provider is assigned a **stable opaque ID** derived from the SHA-256
    hash of its canonical file path (truncated to 8 hex chars).  The filename
    is never exposed in any public-facing method.

    The registry is automatically refreshed when the cache is older than
    :attr:`TTL` seconds so hot-reloaded PA files are picked up without a
    restart.
    """

    #: How long (in seconds) the cached entries remain valid.
    #: A short TTL (5 s) is intentional: PA provider files are typically edited
    #: interactively during development, so near-instant pick-up of changes is
    #: more important than avoiding the cheap filesystem scan.  Production
    #: deployments that want to reduce I/O can increase this value.
    TTL: float = 5.0

    def __init__(self) -> None:
        # Each entry: (id, label, models, working, url, cls, relative_path)
        self._entries: List[tuple[Any, ...]] = []
        self._entries_by_id: Dict[str, tuple[Any, ...]] = {}
        # id -> (absolute path, (mtime_ns, size)) for incremental refreshes.
        self._file_stats: Dict[str, tuple[Any, ...]] = {}
        # id -> ((absolute path, mtime_ns, size), class) of the executed files.
        self._classes: Dict[str, Tuple[tuple[Any, ...], Optional[Type[Any]]]] = {}
        self._paths: Dict[str, Path] = {}
        self._indexed_at: float = -self.TTL
        self._lock = threading.RLock()
        # Force a refresh on the first access.
        self._loaded_at: float = -self.TTL

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_id(path: Path) -> str:
        """Return a stable 8-char hex ID for *path* (no path info exposed)."""
        return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]

    def _ensure_fresh(self) -> None:
        if _time_module.monotonic() - self._loaded_at >= self.TTL:
            self.refresh()

    def _load_class(self, pa_path: Path, provider_id: str) -> Optional[Type[Any]]:
        """Return the class of *pa_path*. The file only runs again after a
        change, so a provider keeps its state (a login) between requests."""
        stat = pa_path.stat()
        signature = (pa_path, stat.st_mtime_ns, stat.st_size)
        cached = self._classes.get(provider_id)
        if cached is not None and cached[0] == signature:
            return cached[1]
        cls = load_pa_provider(pa_path)
        if cls is not None:
            cls.__name__ = f"pa:{provider_id}"
        self._classes[provider_id] = (signature, cls)
        return cls

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index(self) -> None:
        """Re-scan the workspace and index all ``.pa.py`` providers.

        Only metadata is collected here; provider code is executed lazily by
        :meth:`get_provider_class` or by a later :meth:`refresh`.  This keeps
        listing cheap when a caller only needs the provider IDs.
        """
        with self._lock:
            entries: List[tuple[Any, ...]] = []
            paths: Dict[str, Path] = {}
            directory, pa_paths = list_pa_providers()
            for pa_path in pa_paths:
                try:
                    relative_path = pa_path.relative_to(directory).as_posix()
                    provider_id = self._make_id(pa_path)
                    entries.append(
                        (
                            provider_id,
                            None,
                            None,
                            True,
                            None,
                            None,
                            relative_path,
                        )
                    )
                    paths[provider_id] = pa_path
                except Exception as e:
                    debug.error(f"Failed to index PA provider from {pa_path}:", e)
            self._entries = entries
            self._entries_by_id = {entry[0]: entry for entry in entries}
            self._paths = paths
            self._indexed_at = _time_module.monotonic()

    def _build_entry(
        self, pa_path: Path, directory: Path, provider_id: str
    ) -> Optional[tuple[Any, ...]]:
        """Load one ``.pa.py`` file and return its registry entry."""
        cls = self._load_class(pa_path, provider_id)
        if cls is None:
            return None
        models_list: List[str] = []
        try:
            if hasattr(cls, "get_models"):
                raw = cls.get_models()
                models_list = list(raw) if raw else []
            elif hasattr(cls, "models"):
                models_list = list(getattr(cls, "models") or [])
        except Exception:
            pass
        relative_path: Optional[str] = pa_path.relative_to(directory).as_posix()
        debug.log(f"Loaded PA provider: {provider_id} ({relative_path})")
        if relative_path is not None and is_hidden_file(relative_path):
            relative_path = None
        return (
            provider_id,
            getattr(cls, "label", cls.__name__),
            models_list,
            bool(getattr(cls, "working", True)),
            getattr(cls, "url", None),
            cls,
            relative_path,
        )

    def refresh(self) -> None:
        """Re-scan the workspace and reload changed ``.pa.py`` providers.

        Files are sandboxed, so executing every provider on each refresh is
        expensive.  The stat signature (mtime + size) is cached per provider
        and unchanged files are reused as-is; only new or edited files are
        executed again.
        """
        with self._lock:
            entries: List[tuple[Any, ...]] = []
            entries_by_id: Dict[str, tuple[Any, ...]] = {}
            file_stats: Dict[str, tuple[Any, ...]] = {}
            paths: Dict[str, Path] = {}
            directory, pa_paths = list_pa_providers()
            for pa_path in pa_paths:
                try:
                    stat = pa_path.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                    provider_id = self._make_id(pa_path)
                    cached = self._entries_by_id.get(provider_id)
                    cached_file = self._file_stats.get(provider_id)
                    entry: Optional[tuple[Any, ...]]
                    if (
                        cached is not None
                        and cached[5] is not None
                        and cached_file == (pa_path, signature)
                    ):
                        entry = cached
                    else:
                        entry = self._build_entry(pa_path, directory, provider_id)
                        if entry is None:
                            continue
                    entries.append(entry)
                    entries_by_id[provider_id] = entry
                    file_stats[provider_id] = (pa_path, signature)
                    paths[provider_id] = pa_path
                except Exception as e:
                    debug.error(f"Failed to load PA provider from {pa_path}:", e)
            self._entries = entries
            self._entries_by_id = entries_by_id
            self._file_stats = file_stats
            self._classes = {
                provider_id: loaded
                for provider_id, loaded in self._classes.items()
                if provider_id in paths
            }
            self._paths = paths
            self._loaded_at = self._indexed_at = _time_module.monotonic()

    @staticmethod
    def _entry_info(entry: tuple[Any, ...]) -> Dict[str, Any]:
        return {
            "id": entry[0],
            "object": "pa_provider",
            "label": entry[1],
            "models": entry[2],
            "working": entry[3],
            "url": entry[4],
            "path": entry[6],
        }

    def list_providers(self) -> List[Dict[str, Any]]:
        """Return a list of provider info dicts (no filesystem paths)."""
        self._ensure_fresh()
        with self._lock:
            return [self._entry_info(entry) for entry in self._entries]

    def get_provider_class(self, provider_id: str) -> Optional[Type[Any]]:
        """Return the provider class for *provider_id*, or ``None``."""
        with self._lock:
            if (
                provider_id not in self._paths
                and _time_module.monotonic() - self._indexed_at >= self.TTL
            ):
                self.index()  # Perhaps a new file.
            path = self._paths.get(provider_id)
            if path is None or not path.is_file():
                return None
            return self._load_class(path, provider_id)

    def get_provider_info(self, provider_id: str) -> Optional[Dict[str, Any]]:
        """Return the info dict for *provider_id*, or ``None``."""
        self._ensure_fresh()
        with self._lock:
            entry = self._entries_by_id.get(provider_id)
            return self._entry_info(entry) if entry is not None else None


#: Module-level singleton.
_pa_registry: Optional[PaProviderRegistry] = None


def get_pa_registry() -> PaProviderRegistry:
    """Return the singleton :class:`PaProviderRegistry`, creating it if needed."""
    global _pa_registry
    if _pa_registry is None:
        _pa_registry = PaProviderRegistry()
    return _pa_registry
