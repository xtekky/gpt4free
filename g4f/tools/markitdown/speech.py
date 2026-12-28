"""Speech to text without the ``SpeechRecognition`` and ``pydub`` packages.

The Google request and the reading of its answer follow ``recognize_google``
of https://github.com/Uberi/speech_recognition. Different from the original:

* The audio is sent as raw PCM, which the service accepts as well as FLAC, so
  no FLAC encoder is needed.
* Long recordings are cut at quiet places and sent in parts.
* ``audioop``, gone since Python 3.13, is not used.

WAV files need nothing else; other formats need the ``ffmpeg`` program. With
``faster-whisper`` installed the audio stays on this computer.
"""

# The parts taken from speech_recognition are under this license:
#
# Copyright (c) 2014-, Anthony Zhang <azhang9@gmail.com>
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are
# permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of
# conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list
# of conditions and the following disclaimer in the documentation and/or other materials
# provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be
# used to endorse or promote products derived from this software without specific prior
# written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
# WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
# DAMAGE.

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .base import FileConversionException, MarkItDownException, MissingDependencyException

GOOGLE_ENDPOINT = "https://www.google.com/speech-api/v2/recognize"
# The public key of Chromium, the default of speech_recognition as well.
GOOGLE_KEY = "AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw"
NO_SPEECH = "[No speech detected]"

RATE = 16000
CHUNK_SECONDS = 45
# A part ends at the quietest place of its last seconds.
SEARCH_SECONDS = 10
MAX_SECONDS = 4 * 60 * 60
WORKERS = 4

# Only real audio and video: a playlist (HLS, concat) sent as "song.mp3" could
# make ffmpeg read other files or addresses.
FFMPEG_FORMATS = "wav,w64,aiff,mp3,mov,matroska,webm,ogg,flac,aac,amr,asf,avi,mpeg,mpegts,flv,caf,au"

AUDIO_EXTENSIONS = frozenset(
    ".wav .mp3 .m4a .mp4 .webm .ogg .oga .opus .flac .aac .aiff .aif .amr .wma .mkv .mov .avi .mpeg .mpg .m4v".split()
)


class SpeechRequestError(MarkItDownException):
    """The speech service refused the request or is out of reach."""


def _wav_samples(data: bytes) -> tuple[array[int], int]:
    """Mono 16-bit samples and the rate of a PCM WAV file."""
    with wave.open(io.BytesIO(data)) as file:
        channels, width, rate = file.getnchannels(), file.getsampwidth(), file.getframerate()
        raw = file.readframes(min(file.getnframes(), MAX_SECONDS * rate))
    raw = raw[: len(raw) // (channels * width) * channels * width]
    samples: array[int]
    if width == 1:
        samples = array("h", ((value - 128) << 8 for value in raw))
    elif width in (2, 3, 4):
        if width > 2:
            # Keep the two high bytes of each little-endian sample.
            high = bytearray(len(raw) // width * 2)
            high[0::2] = raw[width - 2 :: width]
            high[1::2] = raw[width - 1 :: width]
            raw = bytes(high)
        samples = array("h", raw)
        if sys.byteorder == "big":
            samples.byteswap()
    else:
        raise wave.Error(f"unsupported sample width: {width}")
    if channels > 1:
        samples = array(
            "h",
            (
                sum(frame) // channels
                for frame in zip(*(samples[channel::channels] for channel in range(channels)))
            ),
        )
    return samples, rate


def _ffmpeg_samples(program: str, data: bytes) -> tuple[array[int], int]:
    # A file, not a pipe: MP4 often has its index at the end.
    with tempfile.TemporaryDirectory(prefix="g4f-speech-") as folder:
        path = os.path.join(folder, "input")
        with open(path, "wb") as file:
            file.write(data)
        result = subprocess.run(
            [
                program, "-nostdin", "-v", "error",
                "-protocol_whitelist", "file", "-format_whitelist", FFMPEG_FORMATS,
                "-i", path, "-vn", "-t", str(MAX_SECONDS),
                "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-",
            ],
            capture_output=True,
            timeout=600,
        )
    if not result.stdout:
        reason = result.stderr.decode(errors="replace").strip().replace(path, "input")
        if "does not contain any stream" in reason:
            raise FileConversionException("The file has no audio")
        raise FileConversionException(f"Cannot read the audio: {reason[-300:] or 'it is empty'}")
    samples = array("h", result.stdout[: len(result.stdout) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, RATE


def load_samples(data: bytes) -> tuple[array[int], int]:
    """Mono 16-bit samples and their rate, from any audio or video file."""
    program = shutil.which("ffmpeg")
    if data[:4] == b"RIFF":
        try:
            samples, rate = _wav_samples(data)
            if 8000 <= rate <= 48000:
                return samples, rate
        except (wave.Error, EOFError):
            pass  # Compressed audio in a WAV file.
    if program is None:
        raise MissingDependencyException(
            'Transcribing this audio format needs the "ffmpeg" program in PATH (WAV works without)'
        )
    return _ffmpeg_samples(program, data)


def split_samples(samples: array[int], rate: int) -> list[array[int]]:
    """Cut a long recording into parts, at the quietest places near the limit."""
    size, window = CHUNK_SECONDS * rate, max(1, rate // 10)
    parts = []
    start = 0
    while len(samples) - start > size:
        end = start + size
        first = end - SEARCH_SECONDS * rate
        # Every 8th sample is enough to tell speech from a pause.
        quietest = min(
            range(first, end - window + 1, window),
            key=lambda position: sum(map(abs, samples[position : position + window : 8])),
        )
        cut = quietest + window // 2
        parts.append(samples[start:cut])
        start = cut
    if start < len(samples):
        parts.append(samples[start:])
    return parts


def parse_google_response(text: str) -> str:
    """The best transcript of each result; empty when nothing was understood."""
    parts = []
    for line in text.splitlines():
        if not line.strip():
            continue
        for result in json.loads(line).get("result", []):
            alternatives = [item for item in result.get("alternative", []) if item.get("transcript")]
            if alternatives:
                # Often only the first has a confidence, and it is the best.
                best = max(alternatives, key=lambda item: float(item.get("confidence", 0)))
                parts.append(best["transcript"].strip())
    return " ".join(parts)


def recognize_google(
    samples: array[int], rate: int, language: str = "en-US", key: Optional[str] = None, timeout: float = 60
) -> str:
    """Send up to about a minute of audio to Google's free speech service."""
    if sys.byteorder == "big":
        samples = samples[:]
        samples.byteswap()
    query = urlencode(
        {
            "client": "chromium",
            "lang": language,
            "key": key or os.environ.get("GOOGLE_SPEECH_API_KEY") or GOOGLE_KEY,
            "pFilter": 0,
        }
    )
    request = Request(
        f"{GOOGLE_ENDPOINT}?{query}",
        data=samples.tobytes(),
        headers={"Content-Type": f"audio/l16; rate={rate}"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8")
    except HTTPError as e:
        raise SpeechRequestError(f"Speech recognition failed: {e.code} {e.reason}") from e
    except (URLError, TimeoutError, ConnectionError) as e:
        raise SpeechRequestError(f"Speech service not reachable: {getattr(e, 'reason', e)}") from e
    try:
        return parse_google_response(text)
    except ValueError as e:
        raise SpeechRequestError("Speech recognition failed: unexpected answer") from e


def _load_whisper() -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    return WhisperModel


def recognize_whisper(model_class: Any, samples: array[int], rate: int, language: Optional[str]) -> str:
    audio = io.BytesIO()
    if sys.byteorder == "big":
        samples = samples[:]
        samples.byteswap()
    with wave.open(audio, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(samples.tobytes())
    audio.seek(0)
    model = model_class(os.environ.get("G4F_WHISPER_MODEL") or "base")
    segments, _ = model.transcribe(audio, language=language.split("-")[0].lower() if language else None)
    return " ".join(segment.text.strip() for segment in segments)


def transcribe(data: bytes, language: Optional[str] = None, engine: Optional[str] = None) -> str:
    """The spoken text of an audio or video file.

    ``engine`` (or ``G4F_SPEECH_ENGINE``) is "whisper" (on this computer),
    "google" (the audio is sent to Google) or "none". By default whisper is
    used if ``faster-whisper`` is installed, otherwise google.
    """
    engine = (engine or os.environ.get("G4F_SPEECH_ENGINE") or "auto").strip().lower()
    if engine not in ("auto", "whisper", "google", "none"):
        raise ValueError(f'Unknown speech engine: "{engine}"')
    if engine == "none":
        raise MissingDependencyException("Speech recognition is turned off (G4F_SPEECH_ENGINE=none)")
    whisper = _load_whisper() if engine != "google" else None
    if engine == "whisper" and whisper is None:
        raise MissingDependencyException('Install "faster-whisper" | pip install -U faster-whisper')
    samples, rate = load_samples(data)
    if not samples:
        return NO_SPEECH
    if whisper is not None:
        return recognize_whisper(whisper, samples, rate, language) or NO_SPEECH
    parts = split_samples(samples, rate)
    with ThreadPoolExecutor(min(WORKERS, len(parts))) as pool:
        texts = pool.map(lambda part: recognize_google(part, rate, language or "en-US"), parts)
        return " ".join(text for text in texts if text) or NO_SPEECH
