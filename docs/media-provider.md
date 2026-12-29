# Media provider (yt-dlp)

`g4f.media_provider` is a free, key-free media search and
stream-metadata provider backed by [yt-dlp](https://github.com/yt-dlp/yt-dlp):
search results, playable stream URL candidates, and download metadata
(what a download *would* produce — nothing is downloaded).

yt-dlp is an optional dependency, imported lazily and never vendored:

```bash
pip install "g4f[media]"
```

Without it, importing g4f still works and the first media call raises
`MediaDependencyError` with that install hint. `is_available()` checks
without raising. The existing YouTube search provider uses the same
extra and the same error. Extraction failures (unavailable video,
network error, no usable formats) raise `MediaExtractionError`, so
callers only need to handle the `MediaError` base class; invalid
arguments (empty query/URL, non-positive `max_height`/`socket_timeout`)
raise `ValueError` before yt-dlp is touched.

## Usage

```python
from g4f.media_provider import YtDlpMediaProvider

media = YtDlpMediaProvider()
hits = media.search("lofi beats", max_results=5)
candidates = media.stream_candidates(hits[0].url, max_height=720)
best = candidates[0]
meta = media.download_metadata(hits[0].url)
print(meta.suggested_filename, meta.filesize)
```

Async variants (`search_async`, `info_async`,
`stream_candidates_async`, `download_metadata_async`) run the blocking
extraction in a thread. Every result dataclass has `to_dict()` for
JSON/API use.

Candidates are ordered best-first for single-URL playback: muxed
(audio+video) before video-only before audio-only, direct https
before HLS/DASH manifests, then resolution/bitrate.
`audio_only=True` returns audio tracks by bitrate instead.

## Signed URLs and exact headers

Signed stream URLs are bound to the client identity that extracted
them. Each candidate carries the exact `http_headers` yt-dlp reported
for that format — replay them verbatim (including the User-Agent)
when fetching `candidate.url`. A probe with different headers can
succeed while the real player fails, and vice versa. On a 403,
re-extract fresh candidates instead of retrying the stale signed URL,
and do not cache or share candidate URLs: they expire.

`player_clients=("web_safari", "ios", "tv", "mweb")` passes a
known-good-first YouTube client order through to yt-dlp; the default
keeps yt-dlp's own client selection.
