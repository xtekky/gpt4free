"""Media provider (g4f.media_provider) with a fake yt-dlp module.

No network, no real yt-dlp: the fake records the options/target it was
called with and returns canned extractor dicts shaped like yt-dlp's.
Live extraction against a real site stays untested here.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
import unittest
from unittest.mock import patch

from g4f.media_provider import (
    MediaDependencyError,
    MediaExtractionError,
    YtDlpMediaProvider,
    is_available,
)

__all__ = ["TestMediaProvider", "TestMediaProviderMissingDep"]

HEADERS = {"User-Agent": "FakeClient/1.0", "Accept-Language": "en"}


def fake_module(info):
    calls = []

    class FakeYoutubeDL:
        def __init__(self, options):
            self.options = options
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, target, download=False):
            calls.append((target, download))
            return info(target) if callable(info) else info

        def prepare_filename(self, info_dict):
            # Real yt-dlp sanitizes path separators out of titles.
            title = str(info_dict.get("title")).replace("/", "_")
            return f"/tmp/{title}.{info_dict.get('ext')}"

    module = types.SimpleNamespace(YoutubeDL=FakeYoutubeDL)
    return module, calls


SEARCH_INFO = {
    "extractor": "youtube:search",
    "entries": [
        {
            "id": "abc123",
            "title": "First",
            "duration": 61,
            "uploader": "Chan",
            "thumbnail": "https://img/1.jpg",
            "view_count": 42,
            "ie_key": "Youtube",
        },
        {"id": "def456", "title": "Second", "url": "https://example.com/v"},
        None,
        {"title": "no id, no url"},
    ],
}

VIDEO_INFO = {
    "id": "abc123",
    "title": "First / Video",
    "webpage_url": "https://www.youtube.com/watch?v=abc123",
    "extractor": "youtube",
    "duration": 61.5,
    "uploader": "Chan",
    "http_headers": HEADERS,
    "formats": [
        {  # storyboard: must be dropped
            "format_id": "sb0",
            "url": "https://img/sb.jpg",
            "ext": "mhtml",
            "format_note": "storyboard",
        },
        {  # video-only 1080p
            "format_id": "137",
            "url": "https://cdn/v1080",
            "ext": "mp4",
            "protocol": "https",
            "height": 1080,
            "vcodec": "avc1",
            "acodec": "none",
            "tbr": 4000,
            "http_headers": HEADERS,
        },
        {  # muxed 720p: ranks first for single-URL playback
            "format_id": "22",
            "url": "https://cdn/mux720",
            "ext": "mp4",
            "protocol": "https",
            "height": 720,
            "vcodec": "avc1",
            "acodec": "mp4a",
            "tbr": 2000,
            "filesize": 123456,
            "http_headers": HEADERS,
        },
        {  # muxed HLS: after direct https
            "format_id": "95",
            "url": "https://cdn/hls.m3u8",
            "ext": "mp4",
            "protocol": "m3u8_native",
            "height": 720,
            "vcodec": "avc1",
            "acodec": "mp4a",
        },
        {  # audio-only, no own headers -> info-level fallback
            "format_id": "140",
            "url": "https://cdn/audio",
            "ext": "m4a",
            "protocol": "https",
            "vcodec": "none",
            "acodec": "mp4a",
            "abr": 128,
        },
        {"format_id": "broken", "ext": "mp4"},  # no url: dropped
    ],
}


def provider(info, **kwargs):
    module, calls = fake_module(info)
    return YtDlpMediaProvider(loader=lambda: module, **kwargs), calls


class TestMediaProvider(unittest.TestCase):
    def test_search_flat_results_and_target(self):
        media, calls = provider(SEARCH_INFO)
        results = media.search("lofi", max_results=5)
        self.assertEqual([r.id for r in results], ["abc123", "def456"])
        self.assertEqual(
            results[0].url, "https://www.youtube.com/watch?v=abc123"
        )
        self.assertEqual(results[0].duration, 61.0)
        self.assertEqual(results[0].view_count, 42)
        self.assertIn(("ytsearch5:lofi", False), calls)
        options = calls[0]
        self.assertTrue(options["skip_download"])
        self.assertEqual(options["extract_flat"], "in_playlist")

    def test_search_rejects_empty_query_and_clamps_count(self):
        media, calls = provider(SEARCH_INFO)
        with self.assertRaises(ValueError):
            media.search("  ")
        media.search("x", max_results=999)
        self.assertIn(("ytsearch50:x", False), calls)

    def test_candidates_ranked_with_exact_headers(self):
        media, _ = provider(VIDEO_INFO)
        candidates = media.stream_candidates("https://youtu.be/abc123")
        self.assertEqual(
            [c.format_id for c in candidates], ["22", "95", "137", "140"]
        )
        best = candidates[0]
        self.assertTrue(best.is_muxed)
        self.assertEqual(best.http_headers, HEADERS)
        # Mutating the returned dict must not leak into the next call.
        best.http_headers["User-Agent"] = "mutated"
        again = media.stream_candidates("https://youtu.be/abc123")
        self.assertEqual(again[0].http_headers, HEADERS)
        audio = candidates[-1]
        self.assertTrue(audio.is_audio_only)
        self.assertEqual(audio.http_headers, HEADERS)  # info-level fallback
        self.assertTrue(candidates[2].is_video_only)

    def test_candidates_max_height_and_audio_only(self):
        media, _ = provider(VIDEO_INFO)
        capped = media.stream_candidates("u", max_height=720)
        self.assertNotIn("137", [c.format_id for c in capped])
        audio = media.stream_candidates("u", audio_only=True)
        self.assertEqual([c.format_id for c in audio], ["140"])
        # Unknown-height candidates survive a height cap (audio track).
        self.assertIn("140", [c.format_id for c in capped])

    def test_download_metadata_downloads_nothing(self):
        media, calls = provider(VIDEO_INFO)
        meta = media.download_metadata("https://youtu.be/abc123")
        self.assertEqual(meta.selected.format_id, "22")
        self.assertEqual(meta.suggested_filename, "First _ Video.mp4")
        self.assertEqual(meta.filesize, 123456)
        self.assertEqual(meta.candidate_count, 4)
        self.assertTrue(all(c.get("skip_download", True) for c in calls
                            if isinstance(c, dict)))
        self.assertIn(("https://youtu.be/abc123", False), calls)
        self.assertEqual(meta.to_dict()["selected"]["http_headers"], HEADERS)

    def test_info_and_playlist_unwrap(self):
        media, _ = provider({"entries": [None, VIDEO_INFO]})
        info = media.info("https://example.com/playlist")
        self.assertEqual(info.id, "abc123")
        self.assertEqual(len(info.candidates), 4)
        self.assertEqual(info.to_dict()["candidates"][0]["format_id"], "22")

    def test_player_clients_passed_through(self):
        media, calls = provider(
            VIDEO_INFO, player_clients=("web_safari", "ios", "tv", "mweb")
        )
        media.info("u")
        self.assertEqual(
            calls[0]["extractor_args"],
            {"youtube": {"player_client": ["web_safari", "ios", "tv", "mweb"]}},
        )

    def test_empty_extraction_raises(self):
        media, _ = provider({})
        with self.assertRaises(MediaExtractionError):
            media.info("u")
        media, _ = provider({"id": "x", "formats": []})
        with self.assertRaises(MediaExtractionError):
            media.stream_candidates("u")

    def test_extraction_failure_is_media_error(self):
        def boom(target):
            raise RuntimeError("ERROR: Video unavailable")

        media, _ = provider(boom)
        with self.assertRaises(MediaExtractionError) as ctx:
            media.info("https://example.invalid/v")
        self.assertIn("Video unavailable", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)

    def test_invalid_inputs_raise_value_error(self):
        media, _ = provider(VIDEO_INFO)
        for call in (
            lambda: media.search(None),
            lambda: media.search("x", max_results="5"),
            lambda: media.search("x", max_results=True),
            lambda: media.info("  "),
            lambda: media.stream_candidates("u", max_height=0),
            lambda: media.stream_candidates("u", max_height=-720),
            lambda: media.download_metadata("u", max_height="720"),
            lambda: YtDlpMediaProvider(socket_timeout=0),
            lambda: YtDlpMediaProvider(socket_timeout=float("inf")),
            lambda: YtDlpMediaProvider(player_clients=("",)),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_player_clients_bare_string_is_one_client(self):
        media, calls = provider(VIDEO_INFO, player_clients="ios")
        media.info("u")
        self.assertEqual(
            calls[0]["extractor_args"],
            {"youtube": {"player_client": ["ios"]}},
        )

    def test_non_finite_and_bool_numbers_are_dropped(self):
        info = dict(VIDEO_INFO, formats=[{
            "format_id": "x", "url": "https://cdn/x", "ext": "mp4",
            "width": True, "height": 720, "fps": float("nan"),
            "tbr": float("inf"), "vcodec": "avc1", "acodec": "mp4a",
        }])
        media, _ = provider(info)
        candidate = media.stream_candidates("u")[0]
        self.assertIsNone(candidate.width)
        self.assertIsNone(candidate.fps)
        self.assertIsNone(candidate.tbr)
        # to_dict() must stay strict-JSON serializable.
        json.dumps(candidate.to_dict(), allow_nan=False)

    def test_async_wrappers(self):
        media, _ = provider(
            lambda target: SEARCH_INFO if target.startswith("ytsearch")
            else VIDEO_INFO
        )
        results = asyncio.run(media.search_async("lofi"))
        self.assertEqual(results[0].id, "abc123")
        candidates = asyncio.run(
            media.stream_candidates_async("u", audio_only=True)
        )
        self.assertEqual(candidates[0].format_id, "140")
        meta = asyncio.run(media.download_metadata_async("u"))
        self.assertEqual(meta.selected.format_id, "22")


class TestMediaProviderMissingDep(unittest.TestCase):
    def test_loader_import_error_becomes_dependency_error(self):
        def loader():
            raise ImportError("No module named 'yt_dlp'")

        media = YtDlpMediaProvider(loader=loader)
        with self.assertRaises(MediaDependencyError) as ctx:
            media.search("lofi")
        self.assertIn('pip install "g4f[media]"', str(ctx.exception))
        self.assertFalse(is_available(loader))

    def test_default_loader_missing_module(self):
        # Simulate yt-dlp absent even on machines where it is installed.
        with patch.dict(sys.modules, {"yt_dlp": None}):
            media = YtDlpMediaProvider()
            with self.assertRaises(MediaDependencyError):
                media.info("https://youtu.be/abc123")
            self.assertFalse(is_available())

    def test_default_loader_uses_installed_module(self):
        module, _ = fake_module(VIDEO_INFO)
        with patch.dict(sys.modules, {"yt_dlp": module}):
            self.assertTrue(is_available())
            info = YtDlpMediaProvider().info("u")
            self.assertEqual(info.title, "First / Video")


if __name__ == "__main__":
    unittest.main()
