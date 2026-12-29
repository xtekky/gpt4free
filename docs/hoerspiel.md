# Hörspiel mode (multi-voice audio drama)

Render a script with several speakers to per-role audio segments plus a
`manifest.json`, using only the free TTS providers (EdgeTTS, gTTS,
PollinationsAudio). Paid/auth TTS providers are rejected on purpose.

## Script format

```text
# Title: Die alte Mühle
@lang de-DE
@role ANNA voice=de-DE-TanjaNeural
@role BEN rate=+5%

[Regie: Wind. Eine Tür knarrt.]
ERZÄHLER: Es war einmal eine alte Mühle.
ANNA (flüsternd): Hörst du das auch?
BEN: Nur der Wind.
[Pause 2s]
ANNA: Dann komm mit.
```

- `@role NAME key=value ...` declares a cast member (`voice`, `lang`,
  `provider`, `rate`, `pitch`, `volume`). Roles without a voice get a
  distinct voice from the free pool for their language.
- `[ ... ]` is a stage direction (recorded in the manifest, not spoken
  unless `--narrate-directions`); `[Pause 2s]` records a pause.
- `NAME: text` is dialogue, `NAME (direction): text` attaches a delivery
  direction. Plain prose before any dialogue is narration.
- The same script works as JSON: `{"title", "language", "roles",
  "lines": [{"speaker", "text", "direction"} | {"direction"} | {"pause"}]}`.

## CLI

```bash
g4f hoerspiel script.txt -o out/
g4f hoerspiel script.json --provider EdgeTTS --lang de-DE
g4f hoerspiel script.txt --dry-run   # parse + manifest, no audio
```

Output: `001-erzaehler.mp3`, `002-anna.mp3`, … and `manifest.json` with
roles, voices and every segment (dialogue, directions, pauses) in
playback order.

If no free TTS provider is usable (e.g. `edge-tts`/`gTTS` not installed),
the manifest is still written with `status: "no_tts_provider"` and the
CLI exits with code 2 and an install hint. A single failing line is
marked `error` in the manifest and rendering continues
(`status: "partial"`).

## API

```bash
curl -X POST localhost:8080/v1/audio/hoerspiel \
  -H 'Content-Type: application/json' \
  -d '{"script": "@lang de-DE\nANNA: Hallo.\nBEN: Hallo Anna.\n"}'
```

Returns the manifest JSON; rendered segments carry `audio_base64`.
`provider`, `language`, `response_format`, `narrate_directions` and
`dry_run` are optional. With no free TTS provider available the manifest
is returned with HTTP 503 and `status: "no_tts_provider"`.

## Python

```python
from g4f.tools.hoerspiel import parse_script, generate_hoerspiel_sync

manifest = generate_hoerspiel_sync(parse_script(text), "out/")
```
