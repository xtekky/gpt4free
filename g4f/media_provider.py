"""Free media search / stream-metadata provider backed by yt-dlp.

This is the StreamPlay-style slice of g4f: search for media, resolve a
page URL to playable stream candidates, and read download metadata --
without downloading anything and without any API key.  yt-dlp is an
*optional* dependency (``pip install "g4f[media]"``); it is imported
lazily, never vendored, and a missing install raises
:class:`MediaDependencyError` with the install hint instead of an
``ImportError``/``NameError`` from deep inside a provider.

Signed stream URLs are bound to the client identity that extracted
them.  Every :class:`StreamCandidate` therefore carries the exact
``http_headers`` yt-dlp reported for that format: replay them verbatim
(including the User-Agent) when fetching ``candidate.url``.  A probe
with different headers can succeed while the real player fails, and
vice versa.  On a 403, re-extract fresh candidates instead of retrying
the stale signed URL, and do not cache or share candidate URLs --
they expire.

Example::

    from g4f.media_provider import YtDlpMediaProvider

    media = YtDlpMediaProvider()
    hits = media.search("lofi beats", max_results=5)
    candidates = media.stream_candidates(hits[0].url, max_height=720)
    best = candidates[0]
    # fetch best.url with exactly best.http_headers
    meta = media.download_metadata(hits[0].url)
    print(meta.suggested_filename, meta.filesize)
"""

from __future__ import annotations

import asyncio
import importlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

__all__ = [
    "INSTALL_HINT",
    "DownloadMetadata",
    "MediaDependencyError",
    "MediaError",
    "MediaExtractionError",
    "MediaInfo",
    "MediaSearchResult",
    "StreamCandidate",
    "YtDlpMediaProvider",
    "is_available",
]

INSTALL_HINT = (
    "yt-dlp is not installed. Install the optional media extra with "
    '\'pip install "g4f[media]"\' (or \'pip install yt-dlp\'). '
    "No API key is needed."
)

_MAX_RESULTS_LIMIT = 50


class MediaError(RuntimeError):
    """Base error for the media provider."""


class MediaDependencyError(MediaError):
    """yt-dlp (the optional ``g4f[media]`` dependency) is missing."""


class MediaExtractionError(MediaError):
    """yt-dlp returned no usable search results / stream formats."""


@dataclass(frozen=True)
class MediaSearchResult:
    id: Optional[str]
    title: Optional[str]
    url: Optional[str]
    duration: Optional[float] = None
    uploader: Optional[str] = None
    thumbnail: Optional[str] = None
    view_count: Optional[int] = None
    extractor: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "duration": self.duration,
            "uploader": self.uploader,
            "thumbnail": self.thumbnail,
            "view_count": self.view_count,
            "extractor": self.extractor,
        }


@dataclass(frozen=True)
class StreamCandidate:
    """One playable stream URL plus the headers it was extracted with.

    ``http_headers`` must be replayed exactly (see module docstring);
    the URL is signed for that client identity and expires.
    """

    url: str
    format_id: Optional[str] = None
    ext: Optional[str] = None
    protocol: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    vcodec: Optional[str] = None
    acodec: Optional[str] = None
    abr: Optional[float] = None
    tbr: Optional[float] = None
    filesize: Optional[int] = None
    http_headers: dict[str, str] = field(default_factory=dict)

    @property
    def is_audio_only(self) -> bool:
        return _has_codec(self.acodec) and not _has_codec(self.vcodec)

    @property
    def is_video_only(self) -> bool:
        return _has_codec(self.vcodec) and not _has_codec(self.acodec)

    @property
    def is_muxed(self) -> bool:
        return _has_codec(self.vcodec) and _has_codec(self.acodec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "format_id": self.format_id,
            "ext": self.ext,
            "protocol": self.protocol,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "vcodec": self.vcodec,
            "acodec": self.acodec,
            "abr": self.abr,
            "tbr": self.tbr,
            "filesize": self.filesize,
            "http_headers": dict(self.http_headers),
            "is_audio_only": self.is_audio_only,
            "is_video_only": self.is_video_only,
            "is_muxed": self.is_muxed,
        }


@dataclass(frozen=True)
class MediaInfo:
    id: Optional[str]
    title: Optional[str]
    url: Optional[str]
    extractor: Optional[str] = None
    duration: Optional[float] = None
    uploader: Optional[str] = None
    thumbnail: Optional[str] = None
    is_live: bool = False
    candidates: tuple[StreamCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "extractor": self.extractor,
            "duration": self.duration,
            "uploader": self.uploader,
            "thumbnail": self.thumbnail,
            "is_live": self.is_live,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class DownloadMetadata:
    """What a download *would* produce; nothing is downloaded here."""

    id: Optional[str]
    title: Optional[str]
    url: Optional[str]
    suggested_filename: str
    ext: Optional[str]
    filesize: Optional[int]
    duration: Optional[float]
    selected: StreamCandidate
    candidate_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "suggested_filename": self.suggested_filename,
            "ext": self.ext,
            "filesize": self.filesize,
            "duration": self.duration,
            "selected": self.selected.to_dict(),
            "candidate_count": self.candidate_count,
        }


def _has_codec(codec: Optional[str]) -> bool:
    return bool(codec) and codec != "none"


def _load_yt_dlp() -> Any:
    try:
        return importlib.import_module("yt_dlp")
    except ImportError as exc:
        raise MediaDependencyError(INSTALL_HINT) from exc


def is_available(loader: Optional[Callable[[], Any]] = None) -> bool:
    """True when yt-dlp can be imported; never raises."""
    try:
        (loader or _load_yt_dlp)()
    except Exception:
        return False
    return True


def _as_int(value: Any) -> Optional[int]:
    # bool is an int subclass; NaN/Inf would break strict-JSON to_dict().
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) else None


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_max_height(max_height: Optional[int]) -> None:
    if max_height is None:
        return
    if (
        isinstance(max_height, bool)
        or not isinstance(max_height, int)
        or max_height < 1
    ):
        raise ValueError("max_height must be a positive int or None")


def _as_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _headers(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


class YtDlpMediaProvider:
    """Search + stream/download metadata via the optional yt-dlp.

    ``loader`` is injectable for tests: a callable returning a
    yt-dlp-like module (with a ``YoutubeDL`` class).  The default
    loader imports ``yt_dlp`` lazily on first use.

    ``player_clients`` is passed through as yt-dlp's YouTube
    ``player_client`` extractor argument when given.  Signed URLs are
    bound to the extracting client, so the candidate order/headers of
    one client say nothing about another; a known-good-first order
    observed on device (StreamPlay) is
    ``("web_safari", "ios", "tv", "mweb")``.  The default ``None``
    keeps yt-dlp's own client selection.
    """

    def __init__(
        self,
        loader: Optional[Callable[[], Any]] = None,
        player_clients: Optional[Union[str, tuple[str, ...]]] = None,
        socket_timeout: float = 30.0,
    ) -> None:
        if isinstance(player_clients, str):
            # A bare string is one client, not an iterable of letters.
            player_clients = (player_clients,)
        if player_clients is not None:
            player_clients = tuple(
                _require_text(client, "player_clients entry")
                for client in player_clients
            ) or None
        if (
            isinstance(socket_timeout, bool)
            or not isinstance(socket_timeout, (int, float))
            or not math.isfinite(socket_timeout)
            or socket_timeout <= 0
        ):
            raise ValueError("socket_timeout must be a positive number")
        self._loader = loader or _load_yt_dlp
        self._player_clients = player_clients
        self._socket_timeout = float(socket_timeout)
        self._module: Any = None

    def _yt_dlp(self) -> Any:
        if self._module is None:
            try:
                self._module = self._loader()
            except MediaDependencyError:
                raise
            except ImportError as exc:
                raise MediaDependencyError(INSTALL_HINT) from exc
        return self._module

    def _options(self, **extra: Any) -> dict[str, Any]:
        options: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": self._socket_timeout,
        }
        if self._player_clients:
            options["extractor_args"] = {
                "youtube": {"player_client": list(self._player_clients)}
            }
        options.update(extra)
        return options

    def _extract(self, target: str, **extra: Any) -> dict[str, Any]:
        yt_dlp = self._yt_dlp()
        try:
            with yt_dlp.YoutubeDL(self._options(**extra)) as ydl:
                info = ydl.extract_info(target, download=False)
        except MediaError:
            raise
        except Exception as exc:
            # yt-dlp raises its own DownloadError/etc.; callers only
            # need to handle MediaError (see module docstring).
            raise MediaExtractionError(
                f"Media extraction failed for {target!r}: {exc}"
            ) from exc
        if not isinstance(info, dict) or not info:
            raise MediaExtractionError(f"No media info extracted for {target!r}")
        return info

    # -- search -------------------------------------------------------

    def search(
        self, query: str, max_results: int = 10, *, search_prefix: str = "ytsearch"
    ) -> list[MediaSearchResult]:
        """Search (YouTube by default) and return flat result metadata."""
        query = _require_text(query, "query")
        search_prefix = _require_text(search_prefix, "search_prefix")
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            raise ValueError("max_results must be an int")
        count = max(1, min(max_results, _MAX_RESULTS_LIMIT))
        info = self._extract(
            f"{search_prefix}{count}:{query}", extract_flat="in_playlist"
        )
        entries = info.get("entries") or []
        results = [
            result
            for entry in entries
            if isinstance(entry, dict)
            for result in [self._search_result(entry, info)]
            if result.id or result.url
        ]
        return results[:count]

    @staticmethod
    def _search_result(
        entry: dict[str, Any], info: dict[str, Any]
    ) -> MediaSearchResult:
        entry_id = _as_str(entry.get("id"))
        url = _as_str(entry.get("webpage_url")) or _as_str(entry.get("url"))
        extractor = _as_str(entry.get("extractor")) or _as_str(
            entry.get("ie_key")
        )
        if url is None and entry_id and (extractor or "").lower().startswith(
            "youtube"
        ):
            url = f"https://www.youtube.com/watch?v={entry_id}"
        return MediaSearchResult(
            id=entry_id,
            title=_as_str(entry.get("title")),
            url=url,
            duration=_as_float(entry.get("duration")),
            uploader=_as_str(entry.get("uploader"))
            or _as_str(entry.get("channel")),
            thumbnail=_as_str(entry.get("thumbnail")),
            view_count=_as_int(entry.get("view_count")),
            extractor=extractor or _as_str(info.get("extractor")),
        )

    # -- stream candidates / info --------------------------------------

    def info(self, url: str) -> MediaInfo:
        """Full metadata for one page URL, candidates best-first."""
        url = _require_text(url, "url")
        info = self._unwrap(self._extract(url))
        return MediaInfo(
            id=_as_str(info.get("id")),
            title=_as_str(info.get("title")),
            url=_as_str(info.get("webpage_url")) or url,
            extractor=_as_str(info.get("extractor")),
            duration=_as_float(info.get("duration")),
            uploader=_as_str(info.get("uploader"))
            or _as_str(info.get("channel")),
            thumbnail=_as_str(info.get("thumbnail")),
            is_live=bool(info.get("is_live")),
            candidates=tuple(self._candidates(info)),
        )

    def stream_candidates(
        self,
        url: str,
        *,
        max_height: Optional[int] = None,
        audio_only: bool = False,
    ) -> list[StreamCandidate]:
        """Playable candidates for ``url``, best first.

        Muxed (audio+video in one URL) candidates rank before
        video-only, then audio-only; direct https before HLS/DASH
        manifests.  Replay each candidate's exact ``http_headers``;
        on 403 re-extract instead of retrying the signed URL.
        """
        _validate_max_height(max_height)
        candidates = self._filter(
            list(self.info(url).candidates),
            max_height=max_height,
            audio_only=audio_only,
        )
        if not candidates:
            raise MediaExtractionError(
                f"No stream candidates for {url!r} "
                f"(max_height={max_height}, audio_only={audio_only})"
            )
        return candidates

    def download_metadata(
        self,
        url: str,
        *,
        max_height: Optional[int] = None,
        audio_only: bool = False,
    ) -> DownloadMetadata:
        """Filename/size/format a download would use; downloads nothing."""
        url = _require_text(url, "url")
        _validate_max_height(max_height)
        info = self._unwrap(self._extract(url))
        candidates = self._filter(
            self._candidates(info), max_height=max_height, audio_only=audio_only
        )
        if not candidates:
            raise MediaExtractionError(f"No downloadable format for {url!r}")
        selected = candidates[0]
        return DownloadMetadata(
            id=_as_str(info.get("id")),
            title=_as_str(info.get("title")),
            url=_as_str(info.get("webpage_url")) or url,
            suggested_filename=self._filename(info, selected),
            ext=selected.ext or _as_str(info.get("ext")),
            filesize=selected.filesize
            or _as_int(info.get("filesize"))
            or _as_int(info.get("filesize_approx")),
            duration=_as_float(info.get("duration")),
            selected=selected,
            candidate_count=len(candidates),
        )

    # -- async wrappers (yt-dlp extraction blocks) ----------------------

    async def search_async(
        self, query: str, max_results: int = 10, *, search_prefix: str = "ytsearch"
    ) -> list[MediaSearchResult]:
        return await asyncio.to_thread(
            self.search, query, max_results, search_prefix=search_prefix
        )

    async def info_async(self, url: str) -> MediaInfo:
        return await asyncio.to_thread(self.info, url)

    async def stream_candidates_async(
        self,
        url: str,
        *,
        max_height: Optional[int] = None,
        audio_only: bool = False,
    ) -> list[StreamCandidate]:
        return await asyncio.to_thread(
            self.stream_candidates,
            url,
            max_height=max_height,
            audio_only=audio_only,
        )

    async def download_metadata_async(
        self,
        url: str,
        *,
        max_height: Optional[int] = None,
        audio_only: bool = False,
    ) -> DownloadMetadata:
        return await asyncio.to_thread(
            self.download_metadata,
            url,
            max_height=max_height,
            audio_only=audio_only,
        )

    # -- internals -------------------------------------------------------

    @staticmethod
    def _unwrap(info: dict[str, Any]) -> dict[str, Any]:
        """A playlist/search wrapper: descend to its first real entry."""
        entries = info.get("entries")
        if entries and not info.get("formats"):
            for entry in entries:
                if isinstance(entry, dict) and entry:
                    return entry
            raise MediaExtractionError("Playlist contained no entries")
        return info

    @classmethod
    def _candidates(cls, info: dict[str, Any]) -> list[StreamCandidate]:
        fallback_headers = _headers(info.get("http_headers"))
        formats = info.get("formats")
        if not isinstance(formats, list) or not formats:
            # Single-format extractors put the stream on the info dict.
            formats = [info] if info.get("url") else []
        candidates = []
        for fmt in formats:
            if not isinstance(fmt, dict):
                continue
            url = _as_str(fmt.get("url"))
            if not url or cls._is_storyboard(fmt):
                continue
            candidates.append(
                StreamCandidate(
                    url=url,
                    format_id=_as_str(fmt.get("format_id")),
                    ext=_as_str(fmt.get("ext")),
                    protocol=_as_str(fmt.get("protocol")),
                    width=_as_int(fmt.get("width")),
                    height=_as_int(fmt.get("height")),
                    fps=_as_float(fmt.get("fps")),
                    vcodec=_as_str(fmt.get("vcodec")),
                    acodec=_as_str(fmt.get("acodec")),
                    abr=_as_float(fmt.get("abr")),
                    tbr=_as_float(fmt.get("tbr")),
                    filesize=_as_int(fmt.get("filesize"))
                    or _as_int(fmt.get("filesize_approx")),
                    http_headers=_headers(fmt.get("http_headers"))
                    or dict(fallback_headers),
                )
            )
        candidates.sort(key=cls._rank)
        return candidates

    @staticmethod
    def _is_storyboard(fmt: dict[str, Any]) -> bool:
        note = str(fmt.get("format_note") or "").lower()
        # Only drop what is positively a storyboard; generic extractors
        # may omit codec fields on perfectly playable formats.
        return fmt.get("ext") == "mhtml" or "storyboard" in note

    @staticmethod
    def _rank(candidate: StreamCandidate) -> tuple[int, int, int, float, float]:
        # Lower sorts first: muxed, then video-only, then audio-only;
        # direct https before manifests; then resolution/bitrate desc.
        kind = 0 if candidate.is_muxed else 1 if candidate.is_video_only else 2
        protocol = (candidate.protocol or "").lower()
        manifest = 0 if protocol in ("https", "http", "") else 1
        return (
            kind,
            manifest,
            -(candidate.height or 0),
            -(candidate.fps or 0.0),
            -(candidate.tbr or candidate.abr or 0.0),
        )

    @classmethod
    def _filter(
        cls,
        candidates: list[StreamCandidate],
        *,
        max_height: Optional[int],
        audio_only: bool,
    ) -> list[StreamCandidate]:
        if audio_only:
            selected = [c for c in candidates if c.is_audio_only]
            selected.sort(key=lambda c: -(c.abr or c.tbr or 0.0))
            return selected
        if max_height is not None:
            candidates = [
                c
                for c in candidates
                if c.height is None or c.height <= max_height
            ]
        return candidates

    def _filename(
        self, info: dict[str, Any], selected: StreamCandidate
    ) -> str:
        yt_dlp = self._yt_dlp()
        try:
            with yt_dlp.YoutubeDL(self._options()) as ydl:
                prepare = getattr(ydl, "prepare_filename", None)
                name = (
                    prepare(dict(info, ext=selected.ext or info.get("ext")))
                    if callable(prepare)
                    else None
                )
        except Exception:
            name = None
        if isinstance(name, str) and name:
            base = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
            # Never hand back "." / ".." as a suggested filename.
            if base and base.strip("."):
                return base
        title = _as_str(info.get("title")) or _as_str(info.get("id")) or "media"
        safe = re.sub(r'[\\/:*?"<>|]+', "_", title).strip() or "media"
        ext = selected.ext or _as_str(info.get("ext"))
        return f"{safe}.{ext}" if ext else safe
