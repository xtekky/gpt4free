"""Hörspiel mode: multi-voice audio drama from a plain-text script.

A script names its cast (roles/speakers), stage directions and dialogue;
this module parses it, assigns a distinct free TTS voice per role, renders
one audio segment per spoken line through the existing free TTS providers
(EdgeTTS, gTTS, PollinationsAudio -- paid/auth providers such as
ElevenLabs are deliberately not used) and writes a ``manifest.json``
describing every segment in playback order.

Script format (text)::

    # Title: Die alte Mühle
    @lang de-DE
    @role ANNA voice=de-DE-TanjaNeural
    @role BEN  voice=de-DE-ChristophNeural rate=+5%
    @role ERZÄHLER

    [Regie: Wind. Eine Tür knarrt.]
    ERZÄHLER: Es war einmal ...
    ANNA (flüsternd): Hörst du das auch?
    BEN: Nur der Wind.
      (continuation lines belong to the previous speaker)
    [Pause 2s]

Rules:

- ``# Title: ...`` (or ``@title ...``) sets the title; other ``#`` lines
  are comments.
- ``@lang <locale>`` sets the default language for all roles.
- ``@role NAME key=value ...`` declares a role. Keys: ``voice``,
  ``lang``/``language``, ``provider``, ``rate``, ``pitch``, ``volume``.
  Roles without a voice get one from the free voice pool for their
  language, rotating so speakers sound different.
- ``[ ... ]`` on its own line is a stage direction. ``[Pause 2s]`` /
  ``[pause: 1.5]`` records a pause instead of a direction.
- ``NAME: text`` is dialogue; ``NAME (direction): text`` attaches a
  delivery direction to the line. Speaker names are case-insensitive
  and unknown speakers are auto-declared as roles.
- Indented lines (or plain lines after dialogue started) continue the
  previous speaker. Plain text before any dialogue is narration and is
  spoken by the ``ERZÄHLER``/``NARRATOR`` role (auto-created).

The same script can be passed as a dict (JSON)::

    {"title": "...", "language": "de-DE",
     "roles": {"ANNA": {"voice": "de-DE-TanjaNeural"}},
     "lines": [{"speaker": "ANNA", "text": "...", "direction": "..."},
               {"direction": "Tür knarrt"}, {"pause": 2.0}]}

Usage::

    from g4f.tools.hoerspiel import parse_script, generate_hoerspiel_sync

    manifest = generate_hoerspiel_sync(parse_script(text), "out/")
    # manifest["status"]: "ok" | "partial" | "no_tts_provider" | "dry_run"

When no free TTS provider is usable (e.g. ``edge-tts``/``gTTS`` not
installed and PollinationsAudio unreachable at resolve time), generation
degrades gracefully: the manifest is still written with
``status="no_tts_provider"`` and every segment marked ``pending``,
instead of raising. Pass ``strict=True`` to raise
:class:`NoTTSProviderError` instead. A custom ``synthesize`` callable
(``async (text, role, line) -> bytes``) can be injected, which is how
the tests run without any network or provider.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union, cast

__all__ = [
    "FREE_TTS_PROVIDERS",
    "HoerspielError",
    "NoTTSProviderError",
    "Role",
    "ScriptLine",
    "Script",
    "parse_script",
    "parse_script_data",
    "assign_voices",
    "resolve_tts_provider",
    "generate_hoerspiel",
    "generate_hoerspiel_sync",
]

# Free TTS providers only, in preference order. ElevenLabs (needs_auth)
# and OpenAIFM are intentionally absent: Hörspiel mode must not silently
# spend quota or require an account.
FREE_TTS_PROVIDERS = ("EdgeTTS", "gTTS", "PollinationsAudio")

NARRATOR_NAMES = ("ERZÄHLER", "ERZAEHLER", "NARRATOR")

# Rotating default voices per language (Edge TTS voice names; other
# providers receive the language and pick their own voice, see
# _synthesize_with_provider). Only names from the current voice list
# (`edge-tts --list-voices`): the service still accepts retired ones like
# de-DE-KatjaNeural and de-DE-AmalaNeural, but both now speak with the voice
# of de-DE-TanjaNeural, so roles would sound the same.
VOICE_POOLS: dict[str, list[str]] = {
    "ar": ["ar-EG-SalmaNeural", "ar-EG-ShakirNeural"],
    "cs": ["cs-CZ-VlastaNeural", "cs-CZ-AntoninNeural"],
    "de": [
        "de-DE-TanjaNeural",
        "de-DE-ChristophNeural",
        "de-AT-IngridNeural",
        "de-AT-JonasNeural",
        "de-CH-LeniNeural",
        "de-CH-JanNeural",
    ],
    "en": [
        "en-US-AriaNeural",
        "en-US-GuyNeural",
        "en-US-JennyNeural",
        "en-US-ChristopherNeural",
        "en-GB-HollieNeural",
        "en-GB-OliverNeural",
    ],
    "es": [
        "es-ES-ElviraNeural",
        "es-ES-AlvaroNeural",
        "es-MX-DaliaNeural",
        "es-MX-JorgeNeural",
    ],
    "fr": [
        "fr-FR-YvetteNeural",
        "fr-FR-YvesNeural",
        "fr-CH-ArianeNeural",
        "fr-CH-FabriceNeural",
        "fr-BE-CharlineNeural",
        "fr-BE-GerardNeural",
    ],
    "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
    "it": ["it-IT-IsabellaNeural", "it-IT-DiegoNeural"],
    "ja": ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"],
    "ko": ["ko-KR-SunHiNeural", "ko-KR-InJoonNeural"],
    "nl": [
        "nl-NL-ColetteNeural",
        "nl-NL-MaartenNeural",
        "nl-NL-FennaNeural",
        "nl-BE-ArnaudNeural",
    ],
    "pl": ["pl-PL-ZofiaNeural", "pl-PL-MarekNeural"],
    "pt": [
        "pt-BR-FranciscaNeural",
        "pt-BR-AntonioNeural",
        "pt-PT-RaquelNeural",
        "pt-PT-DuarteNeural",
    ],
    "ru": ["ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"],
    "sv": ["sv-SE-SofieNeural", "sv-SE-MattiasNeural"],
    "tr": ["tr-TR-EmelNeural", "tr-TR-AhmetNeural"],
    "uk": ["uk-UA-PolinaNeural", "uk-UA-OstapNeural"],
    "zh": [
        "zh-CN-XiaoxiaoNeural",
        "zh-CN-YunxiNeural",
        "zh-CN-XiaoyiNeural",
        "zh-CN-YunjianNeural",
    ],
}

_ROLE_KEYS = {"voice", "lang", "language", "provider", "rate", "pitch", "volume"}


class HoerspielError(Exception):
    """Invalid script or unusable Hörspiel configuration."""


class NoTTSProviderError(HoerspielError):
    """No free TTS provider is available to render the script."""


@dataclass
class Role:
    name: str
    voice: Optional[str] = None
    language: Optional[str] = None
    provider: Optional[str] = None
    rate: Optional[str] = None
    pitch: Optional[str] = None
    volume: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "name": self.name,
                "voice": self.voice,
                "language": self.language,
                "provider": self.provider,
                "rate": self.rate,
                "pitch": self.pitch,
                "volume": self.volume,
            }.items()
            if v is not None
        }


@dataclass
class ScriptLine:
    # type: "dialogue" | "direction" | "pause"
    type: str
    speaker: Optional[str] = None
    text: str = ""
    direction: Optional[str] = None
    pause: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type}
        if self.speaker:
            data["speaker"] = self.speaker
        if self.text:
            data["text"] = self.text
        if self.direction:
            data["direction"] = self.direction
        if self.pause:
            data["pause"] = self.pause
        return data


@dataclass
class Script:
    title: str = "Hörspiel"
    language: Optional[str] = None
    roles: dict[str, Role] = field(default_factory=dict)
    lines: list[ScriptLine] = field(default_factory=list)

    def role(self, name: str) -> Role:
        """Return the role for ``name`` (case-insensitive), creating it."""
        key = _role_key(name)
        for existing in self.roles.values():
            if _role_key(existing.name) == key:
                return existing
        role = Role(name=name.strip(), language=self.language)
        self.roles[role.name] = role
        return role

    def narrator(self) -> Role:
        for name in NARRATOR_NAMES:
            for existing in self.roles.values():
                if _role_key(existing.name) == _role_key(name):
                    return existing
        return self.role("ERZÄHLER" if (self.language or "").startswith("de") else "NARRATOR")

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "language": self.language,
            "roles": {name: role.to_dict() for name, role in self.roles.items()},
            "lines": [line.to_dict() for line in self.lines],
        }


def _role_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).strip().upper()


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

_TITLE_RE = re.compile(r"^(?:#\s*(?:title|titel)\s*:|@title)\s*(.+)$", re.IGNORECASE)
_LANG_RE = re.compile(r"^@(?:lang|language|sprache)\s+(\S+)\s*$", re.IGNORECASE)
_ROLE_RE = re.compile(r"^@(?:role|rolle|speaker|sprecher)\s+(.+)$", re.IGNORECASE)
_DIRECTION_RE = re.compile(r"^\[(.+)\]\s*$")
_PAUSE_RE = re.compile(
    r"^(?:pause|stille|silence)\s*:?\s*([0-9]+(?:[.,][0-9]+)?)\s*s?$", re.IGNORECASE
)
# A speaker name: letters of any script, digits, space, - ' .
_SPEAKER_RE = re.compile(r"[^\W\d_][\w .'\-]{0,40}")


def _split_dialogue(line: str) -> Optional[tuple[str, str, str]]:
    """Split ``NAME: text`` or ``NAME (direction): text``.

    Returns the name, the direction and the text, or ``None`` when *line* has
    another form.
    """
    end = next((i for i, char in enumerate(line) if char in ":("), None)
    if end is None:
        return None
    name, rest, direction = line[:end].strip(), line[end:], ""
    if rest[0] == "(":
        direction, closed, rest = rest[1:].partition(")")
        if not closed:
            return None
        rest = rest.lstrip()
    text = rest[1:].strip()
    if rest[:1] != ":" or not rest[1:2].isspace() or not text:
        return None
    if not _SPEAKER_RE.fullmatch(name):
        return None
    return name, direction.strip(), text


def _parse_role_decl(script: Script, rest: str) -> None:
    parts = rest.split()
    if not parts:
        raise HoerspielError("@role without a name")
    name_parts: list[str] = []
    options: dict[str, str] = {}
    for part in parts:
        if "=" in part and part.split("=", 1)[0].lower() in _ROLE_KEYS:
            key, value = part.split("=", 1)
            options[key.lower()] = value.strip("\"'")
        elif options:
            raise HoerspielError(f"Unexpected token in @role declaration: {part!r}")
        else:
            name_parts.append(part)
    if not name_parts:
        raise HoerspielError("@role without a name")
    role = script.role(" ".join(name_parts))
    if "voice" in options:
        role.voice = options["voice"]
    language = options.get("lang") or options.get("language")
    if language:
        role.language = language
    for key in ("provider", "rate", "pitch", "volume"):
        if key in options:
            setattr(role, key, options[key])
    _check_provider(role.provider)


def _check_provider(provider: Optional[str]) -> None:
    if provider is None:
        return
    if _canonical_provider(provider) is None:
        raise HoerspielError(
            f"Provider {provider!r} is not a free TTS provider. "
            f"Hörspiel mode only uses: {', '.join(FREE_TTS_PROVIDERS)}."
        )


def _canonical_provider(name: str) -> Optional[str]:
    for provider in FREE_TTS_PROVIDERS:
        if provider.lower() == name.strip().lower():
            return provider
    return None


def parse_script(text: str) -> Script:
    """Parse the plain-text Hörspiel script format (see module docstring)."""
    script = Script()
    _parse_lines(script, text)
    return _finish_script(script)


def _finish_script(script: Script) -> Script:
    if not any(line.type == "dialogue" and line.text for line in script.lines):
        raise HoerspielError("Script contains no dialogue lines.")
    for role in script.roles.values():
        if role.language is None:
            role.language = script.language
    return script


def _parse_lines(script: Script, text: str) -> None:
    """Add the lines and roles of *text* to *script*."""
    current: Optional[ScriptLine] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            current = None
            continue
        title = _TITLE_RE.match(line)
        if title:
            script.title = title.group(1).strip()
            continue
        if line.startswith("#"):
            continue
        lang = _LANG_RE.match(line)
        if lang:
            script.language = lang.group(1)
            continue
        role_decl = _ROLE_RE.match(line)
        if role_decl:
            _parse_role_decl(script, role_decl.group(1))
            continue
        if line.startswith("@"):
            raise HoerspielError(f"Unknown directive: {line!r}")
        direction = _DIRECTION_RE.match(line)
        if direction:
            inner = direction.group(1).strip()
            inner = re.sub(r"^(?:regie|stage direction|direction)\s*:\s*", "", inner, flags=re.IGNORECASE)
            pause = _PAUSE_RE.match(inner)
            if pause:
                script.lines.append(
                    ScriptLine(type="pause", pause=float(pause.group(1).replace(",", ".")))
                )
            else:
                script.lines.append(ScriptLine(type="direction", direction=inner))
            current = None
            continue
        dialogue = _split_dialogue(line)
        # A dialogue speaker is a declared role, an ALL-CAPS name, or a
        # single capitalised word -- this keeps prose lines containing a
        # colon ("Es war einmal: ...") from becoming fake speakers.
        if dialogue and _looks_like_speaker(script, dialogue[0]):
            role = script.role(dialogue[0])
            current = ScriptLine(
                type="dialogue",
                speaker=role.name,
                text=dialogue[2],
                direction=dialogue[1] or None,
            )
            script.lines.append(current)
            continue
        if current is not None and current.type == "dialogue":
            current.text = f"{current.text} {line}".strip()
            continue
        narrator = script.narrator()
        current = ScriptLine(type="dialogue", speaker=narrator.name, text=line)
        script.lines.append(current)


def _looks_like_speaker(script: Script, name: str) -> bool:
    name = name.strip()
    if any(_role_key(role.name) == _role_key(name) for role in script.roles.values()):
        return True
    if name.upper() == name and any(c.isalpha() for c in name):
        return True
    return " " not in name and name[:1].isupper() and len(name) <= 20


def _seconds(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        raise HoerspielError(f"Invalid pause: {value!r}") from None


def parse_script_data(data: dict[str, Any]) -> Script:
    """Build a :class:`Script` from its dict/JSON form."""
    if not isinstance(data, dict):
        raise HoerspielError("Script data must be an object/dict.")
    script = Script(
        title=str(data.get("title") or "Hörspiel"),
        language=data.get("language") or data.get("lang"),
    )
    roles = data.get("roles") or {}
    if isinstance(roles, list):
        roles = {str(r.get("name")): r for r in roles if isinstance(r, dict) and r.get("name")}
    if not isinstance(roles, dict):
        raise HoerspielError("roles must be an object or a list of objects.")
    for name, options in roles.items():
        role = script.role(str(name))
        if isinstance(options, str):
            options = {"voice": options}
        options = options or {}
        if not isinstance(options, dict):
            raise HoerspielError(f"Invalid options for role {name!r}: {options!r}")
        role.voice = options.get("voice") or role.voice
        role.language = options.get("language") or options.get("lang") or script.language
        role.provider = options.get("provider")
        role.rate = options.get("rate")
        role.pitch = options.get("pitch")
        role.volume = options.get("volume")
        _check_provider(role.provider)
    for entry in data.get("lines") or []:
        if isinstance(entry, str):
            # Same script, so that its speakers get roles and voices too.
            _parse_lines(script, entry)
            continue
        if not isinstance(entry, dict):
            raise HoerspielError(f"Invalid script line: {entry!r}")
        if entry.get("pause") is not None and not entry.get("text"):
            script.lines.append(ScriptLine(type="pause", pause=_seconds(entry["pause"])))
        elif entry.get("speaker") or entry.get("text"):
            role = script.role(str(entry.get("speaker") or script.narrator().name))
            script.lines.append(
                ScriptLine(
                    type="dialogue",
                    speaker=role.name,
                    text=str(entry.get("text") or "").strip(),
                    direction=entry.get("direction"),
                    pause=_seconds(entry.get("pause") or 0.0),
                )
            )
        elif entry.get("direction"):
            script.lines.append(
                ScriptLine(type="direction", direction=str(entry["direction"]))
            )
    return _finish_script(script)


# ----------------------------------------------------------------------
# Voice assignment
# ----------------------------------------------------------------------


def assign_voices(script: Script, default_language: Optional[str] = None) -> Script:
    """Give every role without a voice a distinct pool voice (in place).

    Languages without a pool keep ``None``: the provider chooses.
    """
    used = {role.voice for role in script.roles.values() if role.voice}
    counters: dict[str, int] = {}
    # Narrator first so narration keeps the first (most neutral) voice.
    ordered = sorted(
        script.roles.values(),
        key=lambda r: 0 if _role_key(r.name) in {_role_key(n) for n in NARRATOR_NAMES} else 1,
    )
    for role in ordered:
        if role.language is None:
            role.language = default_language or script.language
        if role.voice:
            continue
        lang = (role.language or "en").split("-")[0].lower()
        pool = VOICE_POOLS.get(lang)
        if not pool:
            # The provider picks a voice of the language, which an English
            # one could not pronounce.
            continue
        index = counters.get(lang, 0)
        voice = pool[index % len(pool)]
        while voice in used and index < len(pool) * 2:
            index += 1
            voice = pool[index % len(pool)]
        counters[lang] = index + 1
        role.voice = voice
        used.add(voice)
    return script


# ----------------------------------------------------------------------
# TTS provider plumbing
# ----------------------------------------------------------------------

# async (text, role, line) -> audio bytes
SynthesizeFn = Callable[[str, Role, ScriptLine], Awaitable[bytes]]


def resolve_tts_provider(provider: Optional[str] = None) -> Optional[str]:
    """Name of the first usable free TTS provider, or ``None``.

    A provider counts as usable when it loads and reports
    ``working`` (EdgeTTS/gTTS report ``False`` when their optional
    package is not installed).
    """
    candidates = [provider] if provider else list(FREE_TTS_PROVIDERS)
    for name in candidates:
        canonical = _canonical_provider(name or "")
        if canonical is None:
            raise HoerspielError(
                f"Provider {name!r} is not a free TTS provider. "
                f"Hörspiel mode only uses: {', '.join(FREE_TTS_PROVIDERS)}."
            )
        try:
            from ..Provider import ProviderLoader

            cls = ProviderLoader.from_name(canonical)
        except Exception:
            continue
        if getattr(cls, "working", False):
            return canonical
    return None


def _audio_bytes_from_response(chunk: Any) -> Optional[bytes]:
    data = getattr(chunk, "data", chunk)
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        if data.startswith("data:") and "," in data:
            return base64.b64decode(data.split(",", 1)[1])
        path = data
        if path.startswith("/media/"):
            try:
                from ..image.copy_images import get_media_dir

                path = os.path.join(get_media_dir(), os.path.basename(path))
            except Exception:
                return None
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                return fh.read()
    return None


async def _synthesize_with_provider(
    provider_name: str, text: str, role: Role, audio_format: str
) -> bytes:
    from ..Provider import ProviderLoader

    cls = cast(Any, ProviderLoader.from_name(provider_name))
    audio: dict[str, Any] = {"format": audio_format}
    if role.language:
        audio["language"] = role.language
    # EdgeTTS takes the concrete voice; gTTS/PollinationsAudio choose by
    # language/model, so only pass voices they can understand.
    if provider_name == "EdgeTTS" and role.voice:
        audio["voice"] = role.voice
    for key in ("rate", "pitch", "volume"):
        value = getattr(role, key)
        if value:
            audio[key] = value
    model = role.voice if provider_name == "EdgeTTS" and role.voice else ""
    async for chunk in cls.create_async_generator(
        model,
        [{"role": "user", "content": text}],
        prompt=text,
        audio=audio,
    ):
        audio_bytes = _audio_bytes_from_response(chunk)
        if audio_bytes:
            return audio_bytes
    raise HoerspielError(f"{provider_name} returned no audio for role {role.name!r}.")


def _slug(name: str) -> str:
    slug = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-") or "role"


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------


async def generate_hoerspiel(
    script: Union[Script, str, dict[str, Any]],
    output_dir: Optional[str] = None,
    *,
    provider: Optional[str] = None,
    language: Optional[str] = None,
    audio_format: str = "mp3",
    narrate_directions: bool = False,
    synthesize: Optional[SynthesizeFn] = None,
    dry_run: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """Render per-role audio segments plus a manifest.

    Segments are written to ``output_dir`` as ``NNN-<role>.<format>``
    together with ``manifest.json`` (skipped when ``output_dir`` is
    ``None``; segment audio is then returned base64-encoded in the
    manifest, which is what the API endpoint uses). Stage directions
    become manifest entries without audio unless
    ``narrate_directions`` speaks them with the narrator voice. A line
    whose synthesis fails is marked ``error`` and rendering continues
    (``status="partial"``); with no usable free TTS provider at all the
    manifest is returned with ``status="no_tts_provider"`` unless
    ``strict`` raises :class:`NoTTSProviderError`.
    """
    if isinstance(script, str):
        script = parse_script(script)
    elif isinstance(script, dict):
        script = parse_script_data(script)
    if language and not script.language:
        script.language = language
    if any(line.type == "direction" for line in script.lines):
        script.narrator()
    assign_voices(script, default_language=language)
    _check_provider(provider)

    resolved: Optional[str] = None
    if synthesize is None and not dry_run:
        resolved = resolve_tts_provider(provider)
        if resolved is None:
            message = (
                "No free TTS provider available (tried "
                + (provider or ", ".join(FREE_TTS_PROVIDERS))
                + "). Install one, e.g. `pip install edge-tts` or "
                "`pip install gTTS`, or check network access for "
                "PollinationsAudio."
            )
            if strict:
                raise NoTTSProviderError(message)
            manifest = _build_manifest(script, audio_format, "no_tts_provider", None)
            manifest["error"] = message
            _write_manifest(manifest, output_dir)
            return manifest

    manifest = _build_manifest(
        script, audio_format, "dry_run" if dry_run else "ok", resolved
    )
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    errors = 0
    for segment, line in zip(manifest["segments"], script.lines):
        if segment["type"] == "direction" and not narrate_directions:
            segment["status"] = "direction"
            continue
        if segment["type"] == "pause":
            segment["status"] = "pause"
            continue
        role = script.role(segment["speaker"])
        text = line.text if line.type == "dialogue" else (line.direction or "")
        if dry_run:
            segment["status"] = "pending"
            continue
        try:
            if synthesize is not None:
                audio_bytes = await synthesize(text, role, line)
                segment["provider"] = "custom"
            else:
                line_provider = (
                    _canonical_provider(role.provider) if role.provider else resolved
                ) or resolved
                assert line_provider is not None
                audio_bytes = await _synthesize_with_provider(
                    line_provider, text, role, audio_format
                )
                segment["provider"] = line_provider
            if not audio_bytes:
                raise HoerspielError("TTS returned empty audio.")
        except Exception as exc:  # keep rendering the remaining lines
            errors += 1
            segment["status"] = "error"
            segment["error"] = str(exc)
            continue
        segment["status"] = "ok"
        segment["bytes"] = len(audio_bytes)
        filename = f"{segment['index']:03d}-{_slug(role.name)}.{audio_format}"
        segment["file"] = filename
        if output_dir:
            with open(os.path.join(output_dir, filename), "wb") as fh:
                fh.write(audio_bytes)
        else:
            segment["audio_base64"] = base64.b64encode(audio_bytes).decode()

    if errors:
        manifest["status"] = "partial"
    _write_manifest(manifest, output_dir)
    return manifest


def _build_manifest(
    script: Script, audio_format: str, status: str, provider: Optional[str]
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    for index, line in enumerate(script.lines, start=1):
        segment: dict[str, Any] = {"index": index, "type": line.type, "status": "pending"}
        if line.type == "dialogue":
            role = script.role(line.speaker or script.narrator().name)
            segment.update(
                speaker=role.name, voice=role.voice, language=role.language, text=line.text
            )
            if line.direction:
                segment["direction"] = line.direction
            if line.pause:
                segment["pause_after"] = line.pause
        elif line.type == "direction":
            narrator = script.narrator()
            segment.update(
                speaker=narrator.name,
                voice=narrator.voice,
                language=narrator.language,
                direction=line.direction,
            )
        elif line.type == "pause":
            segment["pause"] = line.pause
        segments.append(segment)
    return {
        "title": script.title,
        "language": script.language,
        "format": audio_format,
        "provider": provider,
        "status": status,
        "roles": {name: role.to_dict() for name, role in script.roles.items()},
        "segments": segments,
    }


def _write_manifest(manifest: dict[str, Any], output_dir: Optional[str]) -> None:
    if not output_dir:
        return
    os.makedirs(output_dir, exist_ok=True)
    # Base64 audio belongs in API responses, not in the on-disk manifest.
    on_disk = {
        **manifest,
        "segments": [
            {k: v for k, v in segment.items() if k != "audio_base64"}
            for segment in manifest["segments"]
        ],
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(on_disk, fh, ensure_ascii=False, indent=2)


def generate_hoerspiel_sync(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Synchronous wrapper around :func:`generate_hoerspiel`."""
    return asyncio.run(generate_hoerspiel(*args, **kwargs))
