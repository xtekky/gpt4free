# MarkItDown lite

`g4f.tools.markitdown` converts files, web pages and videos to Markdown
without the large `markitdown[all]` package. It has the same calls
(`convert`, `convert_url`, `convert_stream`), and
`g4f.integration.markitdown` uses it on its own when Microsoft's package is
not installed. The API routes (`/markitdown/{url}`, `/text/{url}`,
`/v1/audio/transcriptions`), file uploads, the MCP tool and the CLI therefore
work in both cases.

```bash
pip install "g4f[markitdown-lite]"   # pypdf and yt-dlp; both are optional
python -m g4f.tools.markitdown report.docx https://example.com
```

It is one package with one module per tool. Each can be imported alone:

| Module | Converts | Needs |
|---|---|---|
| `webpage` | HTML pages (navigation is left out, links become absolute) | – |
| `office` | docx, xlsx, pptx, odt, ods, odp, epub | – |
| `pdf` | PDF text (no OCR) | `pypdf`, `pdfminer.six`, `PyPDF2` or the `pdftotext` program |
| `speech` | audio, and the sound of video files | the `ffmpeg` program; nothing for WAV |
| `sites` | GitHub and Wikipedia addresses, from the source instead of the page | – |
| `video` | YouTube, Vimeo, SoundCloud, TED and other video pages | `yt-dlp` |

CSV, notebooks and plain text work as well. Old `.doc`, `.xls` and `.ppt`
files and image captions do not.

```python
from g4f.tools.markitdown import MarkItDown, transcribe, video_to_markdown

print(MarkItDown().convert("report.docx").text_content)
print(transcribe(open("memo.mp3", "rb").read(), language="de-DE"))
print(video_to_markdown("https://www.youtube.com/watch?v=jNQXAC9IVRw").text_content)
```

## GitHub and Wikipedia

These addresses are recognized and not converted from HTML, with the full
MarkItDown as well:

- GitHub: files, folders, repositories (facts and README), commits, pull
  requests (text, comments, diff), issues with comments, releases, comparisons
  and the lists of open issues and pull requests; gists.
- Wikipedia articles in every language, as plain text without tables.

GitHub allows 60 API requests an hour without an account. After that, and for
all other pages, the HTML page is converted. `GITHUB_TOKEN` is not used, since
users of the API server could read private repositories with it.

## Speech recognition

The request follows `recognize_google` of
[SpeechRecognition](https://github.com/Uberi/speech_recognition) (BSD
license), written anew without that package, `pydub` and FLAC. Long recordings
are cut at pauses and sent in parts. The full MarkItDown uses it too.

`G4F_SPEECH_ENGINE` selects who listens:

- `google`: **the audio is sent to Google.** No account is needed. By default
  the public key of Chromium is used, which Google may block at any time;
  `GOOGLE_SPEECH_API_KEY` sets another one.
- `whisper`: on this computer, with `pip install faster-whisper`.
  `G4F_WHISPER_MODEL` is the model (`base`).
- `none`: no speech recognition.

Without the variable it is `whisper` if installed, otherwise `google`.

## Videos

The text comes from the subtitles, those written by people first. Only when
there are none, the sound is loaded and transcribed (up to two hours). A
channel or playlist becomes a list of links.
