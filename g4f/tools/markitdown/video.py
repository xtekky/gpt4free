"""Video and audio pages (YouTube, Vimeo, SoundCloud, ...) to Markdown with yt-dlp.

The text comes from the subtitles; without any, the sound is loaded and
transcribed.
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
from typing import Any, Optional
from urllib.parse import urlparse

from .base import DocumentConverterResult, FileConversionException, MarkItDownException, MissingDependencyException
from .speech import NO_SPEECH, transcribe

YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
# yt-dlp also has a "generic" extractor for every page, so the hosts are listed.
VIDEO_HOSTS = (
    *YOUTUBE_HOSTS,
    "vimeo.com",
    "dailymotion.com",
    "dai.ly",
    "tiktok.com",
    "twitch.tv",
    "soundcloud.com",
    "bilibili.com",
    "rumble.com",
    "ted.com",
    "mixcloud.com",
)
MAX_AUDIO_SECONDS = 2 * 60 * 60
MAX_AUDIO_SIZE = 200 * 1024 * 1024
MAX_ENTRIES = 100


def _is_host(url: str, hosts: tuple[str, ...]) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return any(host == name or host.endswith(f".{name}") for name in hosts)


def is_video_url(url: str) -> bool:
    return _is_host(url, VIDEO_HOSTS)


def is_youtube_url(url: str) -> bool:
    return _is_host(url, YOUTUBE_HOSTS)


def _yt_dlp() -> Any:
    try:
        import yt_dlp
    except ImportError as e:
        raise MissingDependencyException(
            'Videos need "yt-dlp" | pip install -U g4f[markitdown-lite]'
        ) from e
    return yt_dlp


def choose_subtitles(info: dict[str, Any], language: Optional[str] = None) -> list[dict[str, Any]]:
    """The formats of the best subtitles: written by people first, in the wanted,
    the video's own or the English language. Translations by YouTube come last."""
    manual: dict[str, Any] = {
        name: formats
        for name, formats in (info.get("subtitles") or {}).items()
        if name != "live_chat" and formats
    }
    automatic: dict[str, Any] = info.get("automatic_captions") or {}
    wanted = [name.lower() for name in (language, info.get("language"), "en") if name]

    def find(tracks: dict[str, Any], name: str) -> Any:
        short = name.split("-")[0]
        for match in (name, f"{name}-orig", short, f"{short}-orig"):
            for track, formats in tracks.items():
                if track.lower() == match and formats:
                    return formats
        return next(
            (formats for track, formats in tracks.items() if track.lower().split("-")[0] == short and formats),
            None,
        )

    if language:
        found = find(manual, wanted[0]) or find(automatic, wanted[0])
        if found:
            return list(found)
    for name in wanted:
        if found := find(manual, name):
            return list(found)
    original = next((formats for name, formats in automatic.items() if name.endswith("-orig") and formats), None)
    if found := original or next((formats for formats in manual.values()), None):
        return list(found)
    return next((list(found) for name in wanted if (found := find(automatic, name))), [])


def parse_subtitles(text: str, extension: str) -> str:
    """The plain text of json3, VTT or SRT subtitles."""
    if extension == "json3":
        lines = [
            "".join(part.get("utf8", "") for part in event.get("segs") or [])
            for event in json.loads(text).get("events", [])
        ]
    else:
        lines = []
        for block in re.split(r"\n\s*\n", text.replace("\r", "")):
            _, arrow, cue = block.partition("-->")
            if arrow:
                # The rest of the first line is the end time and the position.
                lines += re.sub(r"<[^>]+>", "", cue.partition("\n")[2]).split("\n")
    result: list[str] = []
    for line in lines:
        line = " ".join(html.unescape(line).split())
        # Rolling captions show each line twice.
        if line and (not result or result[-1] != line):
            result.append(line)
    return " ".join(result)


def _subtitles(ydl: Any, info: dict[str, Any], language: Optional[str]) -> str:
    formats = {str(item.get("ext")): item for item in choose_subtitles(info, language) if item.get("url")}
    for extension in ("json3", "vtt", "srt"):
        if extension in formats:
            try:
                data = ydl.urlopen(formats[extension]["url"]).read()
                text = parse_subtitles(data.decode("utf-8", "replace"), extension)
            except Exception:
                continue
            if text:
                return text
    return ""


def _transcript(yt_dlp: Any, options: dict[str, Any], url: str, language: Optional[str]) -> str:
    with tempfile.TemporaryDirectory(prefix="g4f-video-") as folder:
        options = {
            **options,
            "format": "bestaudio[abr<=130]/bestaudio/worst[acodec!=none]",
            "outtmpl": os.path.join(folder, "audio.%(ext)s"),
            "max_filesize": MAX_AUDIO_SIZE,
        }
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.extract_info(url, download=True)
        files = [name for name in os.listdir(folder) if not name.endswith((".part", ".ytdl"))]
        if not files:
            raise FileConversionException("The sound of the video could not be loaded")
        with open(os.path.join(folder, files[0]), "rb") as file:
            return transcribe(file.read(), language)


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{rest:02}" if hours else f"{minutes}:{rest:02}"


def video_to_markdown(url: str, language: Optional[str] = None) -> DocumentConverterResult:
    """Title, facts, description and transcript of a video; a list for a playlist."""
    yt_dlp = _yt_dlp()
    options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "extract_flat": "in_playlist",
        "playlistend": MAX_ENTRIES,
        # Subtitles are enough; a video without playable formats still has them.
        "ignore_no_formats_error": True,
        # YouTube needs one of them for all formats; yt-dlp only tries deno.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
            if not isinstance(info, dict):
                raise FileConversionException("nothing found")
            text = "" if "entries" in info else _subtitles(ydl, info, language)
    except Exception as e:
        reason = re.sub(r"\x1b\[[\d;]*m", "", str(e)).removeprefix("ERROR: ")
        raise FileConversionException(f"yt-dlp cannot read {url}: {reason}") from e

    title = str(info.get("title") or "")
    parts = [f"# {title}"] if title else []
    if "entries" in info:
        for entry in info["entries"] or ():
            if entry and entry.get("url"):
                length = f" ({_duration(entry['duration'])})" if entry.get("duration") else ""
                parts.append(f"- [{entry.get('title') or entry['url']}]({entry['url']}){length}")
        return DocumentConverterResult(
            "\n".join(parts).replace(f"# {title}\n", f"# {title}\n\n", 1), title or None
        )

    seconds = info.get("duration") or 0
    date = str(info.get("upload_date") or "")
    views = info.get("view_count")
    facts = {
        "Channel": info.get("channel") or info.get("uploader"),
        "Published": f"{date[:4]}-{date[4:6]}-{date[6:]}" if len(date) == 8 else None,
        "Duration": _duration(seconds) if seconds else None,
        "Views": f"{views:,}" if isinstance(views, int) else None,
        "URL": info.get("webpage_url") or url,
    }
    parts.append("\n".join(f"- **{name}:** {value}" for name, value in facts.items() if value))
    if description := str(info.get("description") or "").strip():
        parts.append(f"## Description\n\n{description}")
    if not text and not info.get("is_live") and 0 < seconds <= MAX_AUDIO_SECONDS:
        try:
            text = _transcript(yt_dlp, options, url, language)
        except (MarkItDownException, yt_dlp.utils.YoutubeDLError) as e:
            text = "" if isinstance(e, MissingDependencyException) else f"[No transcript: {e}]"
    if text and text != NO_SPEECH:
        parts.append(f"## Transcript\n\n{text}")
    return DocumentConverterResult("\n\n".join(parts), title or None)
