"""``g4f hoerspiel``: render a multi-voice Hörspiel (audio drama).

Usage::

    g4f hoerspiel script.txt -o out/
    g4f hoerspiel script.json --provider EdgeTTS --lang de-DE
    cat script.txt | g4f hoerspiel - --dry-run

The script format (roles/speakers, ``[stage directions]``, dialogue) is
documented in :mod:`g4f.tools.hoerspiel`. One audio segment per spoken
line plus a ``manifest.json`` are written to the output directory.
Only free TTS providers are used (EdgeTTS, gTTS, PollinationsAudio);
when none is available the manifest is still written and the command
exits with code 2 and an install hint instead of a traceback.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from ..tools.hoerspiel import (
    FREE_TTS_PROVIDERS,
    HoerspielError,
    generate_hoerspiel_sync,
    parse_script,
    parse_script_data,
)


def get_hoerspiel_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f hoerspiel",
        description=(
            "Render a multi-voice Hörspiel (audio drama) from a script "
            "file: one audio segment per spoken line plus manifest.json. "
            "Example: g4f hoerspiel script.txt -o out/"
        ),
        exit_on_error=exit_on_error,
    )
    parser.add_argument(
        "script",
        help="Script file (.txt in Hörspiel format or .json), or - for stdin",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="hoerspiel-out",
        help="Output directory for segments and manifest.json (default: %(default)s)",
    )
    parser.add_argument(
        "-p",
        "--provider",
        default=None,
        choices=list(FREE_TTS_PROVIDERS),
        help="Free TTS provider (default: first available of %(choices)s)",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Default language/locale, e.g. de-DE (script @lang wins)",
    )
    parser.add_argument(
        "--format", default="mp3", help="Audio format (default: %(default)s)"
    )
    parser.add_argument(
        "--narrate-directions",
        action="store_true",
        help="Speak [stage directions] with the narrator voice instead of "
        "only recording them in the manifest",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and assign voices, write the manifest, render no audio",
    )
    return parser


def run_hoerspiel_args(args: argparse.Namespace) -> int:
    try:
        if args.script == "-":
            text = sys.stdin.read()
            is_json = text.lstrip().startswith("{")
        else:
            with open(args.script, encoding="utf-8") as fh:
                text = fh.read()
            is_json = args.script.lower().endswith(".json")
        script = parse_script_data(json.loads(text)) if is_json else parse_script(text)
        manifest = generate_hoerspiel_sync(
            script,
            args.output,
            provider=args.provider,
            language=args.lang,
            audio_format=args.format,
            narrate_directions=args.narrate_directions,
            dry_run=args.dry_run,
        )
    except (HoerspielError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Hörspiel: {manifest['title']}")
    for role in manifest["roles"].values():
        print(f"  {role['name']}: {role.get('voice') or '-'}")
    spoken = [s for s in manifest["segments"] if s["status"] == "ok"]
    print(
        f"Segments: {len(spoken)} rendered, "
        f"{len(manifest['segments'])} total, status: {manifest['status']}"
    )
    print(f"Manifest: {os.path.join(args.output, 'manifest.json')}")
    if manifest["status"] == "no_tts_provider":
        print(f"Error: {manifest.get('error', 'No TTS provider available.')}", file=sys.stderr)
        return 2
    if manifest["status"] == "partial":
        for segment in manifest["segments"]:
            if segment["status"] == "error":
                print(
                    f"  segment {segment['index']} ({segment.get('speaker')}): "
                    f"{segment.get('error')}",
                    file=sys.stderr,
                )
        return 1
    return 0
