"""Hörspiel mode: script parsing, voice assignment, segment rendering.

TTS is faked here (injected ``synthesize`` callable); a live run against
EdgeTTS/gTTS/PollinationsAudio needs network plus the optional packages
and is not covered.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from g4f.tools.hoerspiel import (
    HoerspielError,
    NoTTSProviderError,
    assign_voices,
    generate_hoerspiel,
    parse_script,
    parse_script_data,
    resolve_tts_provider,
)

__all__ = [
    "TestHoerspielParsing",
    "TestHoerspielVoices",
    "TestHoerspielGenerate",
    "TestHoerspielCli",
]

SCRIPT = """\
# Title: Die alte Mühle
@lang de-DE
@role ANNA voice=de-DE-KatjaNeural
@role BEN rate=+5%

[Regie: Wind. Eine Tür knarrt.]
ERZÄHLER: Es war einmal eine alte Mühle.
ANNA (flüsternd): Hörst du das auch?
BEN: Nur der Wind.
  Ganz bestimmt nur der Wind.
[Pause 2s]
anna: Dann komm mit.
"""


async def fake_tts(text, role, line):
    return f"audio:{role.name}:{role.voice}:{text}".encode()


class TestHoerspielParsing(unittest.TestCase):
    def test_parse_roles_directions_dialogue(self):
        script = parse_script(SCRIPT)
        self.assertEqual(script.title, "Die alte Mühle")
        self.assertEqual(script.language, "de-DE")
        self.assertEqual(script.roles["ANNA"].voice, "de-DE-KatjaNeural")
        self.assertEqual(script.roles["BEN"].rate, "+5%")
        kinds = [line.type for line in script.lines]
        self.assertEqual(
            kinds, ["direction", "dialogue", "dialogue", "dialogue", "pause", "dialogue"]
        )
        self.assertEqual(script.lines[0].direction, "Wind. Eine Tür knarrt.")
        self.assertEqual(script.lines[2].direction, "flüsternd")
        # Continuation line joins the previous speaker.
        self.assertEqual(
            script.lines[3].text, "Nur der Wind. Ganz bestimmt nur der Wind."
        )
        self.assertEqual(script.lines[4].pause, 2.0)
        # Speaker names are case-insensitive: "anna" is ANNA.
        self.assertEqual(script.lines[5].speaker, "ANNA")

    def test_prose_colon_is_narration_not_speaker(self):
        script = parse_script("@lang de-DE\nEs war einmal: ein König.\nANNA: Hallo.\n")
        self.assertEqual(script.lines[0].speaker, "ERZÄHLER")
        self.assertEqual(script.lines[0].text, "Es war einmal: ein König.")

    def test_dict_script(self):
        script = parse_script_data(
            {
                "title": "Test",
                "language": "en-US",
                "roles": {"ADA": {"voice": "en-US-AriaNeural"}},
                "lines": [
                    {"direction": "Rain"},
                    {"speaker": "ADA", "text": "Hello.", "direction": "softly"},
                    {"pause": 1.5},
                ],
            }
        )
        self.assertEqual([line.type for line in script.lines], ["direction", "dialogue", "pause"])
        self.assertEqual(script.roles["ADA"].voice, "en-US-AriaNeural")

    def test_speaker_names_in_any_script(self):
        script = parse_script(
            "@lang uk-UA\nОПОВІДАЧ: Була ніч.\nОЛЕНА (пошепки): Чуєш?\nŁUKASZ: Tak.\n"
        )
        self.assertEqual(
            [(line.speaker, line.text) for line in script.lines],
            [("ОПОВІДАЧ", "Була ніч."), ("ОЛЕНА", "Чуєш?"), ("ŁUKASZ", "Tak.")],
        )
        assign_voices(script)
        self.assertTrue(script.roles["ОЛЕНА"].voice.startswith("uk-UA-"))

    def test_text_lines_in_a_dict_script_share_its_roles(self):
        script = parse_script_data(
            {
                "language": "en-US",
                "roles": {"ADA": "en-US-AriaNeural"},
                "lines": ["ADA: Hello.", "[Pause 2s]", "BEN: Hi."],
            }
        )
        self.assertEqual([line.type for line in script.lines], ["dialogue", "pause", "dialogue"])
        assign_voices(script)
        self.assertEqual(script.roles["ADA"].voice, "en-US-AriaNeural")
        self.assertTrue(script.roles["BEN"].voice)
        self.assertNotEqual(script.roles["BEN"].voice, script.roles["ADA"].voice)

    def test_invalid_dict_scripts_are_script_errors(self):
        line = {"speaker": "ADA", "text": "Hello."}
        for data in (
            {"roles": "ADA", "lines": [line]},
            {"roles": {"ADA": 5}, "lines": [line]},
            {"lines": [line, {"pause": "long"}]},
        ):
            with self.assertRaises(HoerspielError, msg=data):
                parse_script_data(data)

    def test_paid_provider_rejected(self):
        with self.assertRaises(HoerspielError):
            parse_script("@role ANNA provider=ElevenLabs\nANNA: Hallo.\n")
        with self.assertRaises(HoerspielError):
            resolve_tts_provider("ElevenLabs")

    def test_empty_script_rejected(self):
        with self.assertRaises(HoerspielError):
            parse_script("[Nur Regie]\n")


class TestHoerspielVoices(unittest.TestCase):
    def test_distinct_pool_voices(self):
        script = assign_voices(parse_script(SCRIPT))
        voices = [role.voice for role in script.roles.values()]
        self.assertTrue(all(voices))
        self.assertEqual(len(voices), len(set(voices)))
        self.assertEqual(script.roles["ANNA"].voice, "de-DE-KatjaNeural")
        self.assertTrue(script.roles["BEN"].voice.startswith("de-DE-"))


    def test_language_without_a_pool_is_not_read_in_english(self):
        script = assign_voices(parse_script("@lang hu-HU\nANNA: Jó napot.\n"))
        self.assertIsNone(script.roles["ANNA"].voice)
        script = assign_voices(parse_script("ANNA: Hello.\n"))
        self.assertTrue(script.roles["ANNA"].voice.startswith("en-"))


class TestHoerspielGenerate(unittest.TestCase):
    def test_segments_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = asyncio.run(
                generate_hoerspiel(parse_script(SCRIPT), tmp, synthesize=fake_tts)
            )
            self.assertEqual(manifest["status"], "ok")
            rendered = [s for s in manifest["segments"] if s["status"] == "ok"]
            self.assertEqual(len(rendered), 4)
            for segment in rendered:
                path = os.path.join(tmp, segment["file"])
                self.assertTrue(os.path.isfile(path))
                with open(path, "rb") as fh:
                    self.assertIn(segment["speaker"].encode(), fh.read())
            direction = manifest["segments"][0]
            self.assertEqual(direction["status"], "direction")
            self.assertNotIn("file", direction)
            with open(os.path.join(tmp, "manifest.json"), encoding="utf-8") as fh:
                on_disk = json.load(fh)
            self.assertEqual(on_disk["title"], "Die alte Mühle")
            self.assertEqual(len(on_disk["segments"]), 6)

    def test_narrate_directions_and_base64(self):
        manifest = asyncio.run(
            generate_hoerspiel(
                SCRIPT, None, synthesize=fake_tts, narrate_directions=True
            )
        )
        direction = manifest["segments"][0]
        self.assertEqual(direction["status"], "ok")
        self.assertIn(
            "Tür knarrt", base64.b64decode(direction["audio_base64"]).decode()
        )

    def test_partial_failure_continues(self):
        async def flaky(text, role, line):
            if role.name == "BEN":
                raise RuntimeError("provider down")
            return b"audio"

        with tempfile.TemporaryDirectory() as tmp:
            manifest = asyncio.run(
                generate_hoerspiel(SCRIPT, tmp, synthesize=flaky)
            )
        self.assertEqual(manifest["status"], "partial")
        errors = [s for s in manifest["segments"] if s["status"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("provider down", errors[0]["error"])

    def test_no_tts_provider_is_graceful(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch(
                "g4f.tools.hoerspiel.resolve_tts_provider", return_value=None
            ):
                manifest = asyncio.run(generate_hoerspiel(SCRIPT, tmp))
                self.assertEqual(manifest["status"], "no_tts_provider")
                self.assertIn("edge-tts", manifest["error"])
                self.assertTrue(
                    all(s["status"] == "pending" for s in manifest["segments"])
                )
                self.assertTrue(os.path.isfile(os.path.join(tmp, "manifest.json")))
                with self.assertRaises(NoTTSProviderError):
                    asyncio.run(generate_hoerspiel(SCRIPT, tmp, strict=True))

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = asyncio.run(generate_hoerspiel(SCRIPT, tmp, dry_run=True))
            self.assertEqual(manifest["status"], "dry_run")
            self.assertEqual(os.listdir(tmp), ["manifest.json"])


class TestHoerspielCli(unittest.TestCase):
    def test_cli_dry_run(self):
        from g4f.cli.hoerspiel import get_hoerspiel_parser, run_hoerspiel_args

        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.txt")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(SCRIPT)
            out = os.path.join(tmp, "out")
            args = get_hoerspiel_parser().parse_args(
                [script_path, "-o", out, "--dry-run"]
            )
            self.assertEqual(run_hoerspiel_args(args), 0)
            self.assertTrue(os.path.isfile(os.path.join(out, "manifest.json")))
