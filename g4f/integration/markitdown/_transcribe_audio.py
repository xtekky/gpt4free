from typing import BinaryIO, Optional

from ...tools.markitdown.speech import transcribe


def transcribe_audio(
    file_stream: BinaryIO, *, audio_format: str = "wav", language: Optional[str] = None
) -> str:
    """Our own speech recognition: needs neither SpeechRecognition nor pydub."""
    return transcribe(file_stream.read(), language)
