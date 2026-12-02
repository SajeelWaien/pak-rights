from typing import Literal

from openai import OpenAI, OpenAIError

from app.config import API_KEY, BASE_URL


TranscriptionLanguage = Literal["en", "ur"]
MAX_AUDIO_BYTES = 16 * 1024 * 1024

WHISPER_MODEL = "paranine/whisper-large-v3"
WHISPER_URDU_MODEL = "paranine/whisper-large-v3-urdu"

AUDIO_EXTENSIONS = {
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/mp3": ".mp3",
    "audio/mp4": ".mp4",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/webm": ".webm",
    "audio/x-m4a": ".m4a",
    "audio/x-wav": ".wav",
}


class AudioInputError(ValueError):
    pass


class TranscriptionServiceError(RuntimeError):
    pass


def normalize_audio_mime_type(mime_type: str | None) -> str:
    normalized = (mime_type or "").split(";", maxsplit=1)[0].strip().lower()
    if normalized not in AUDIO_EXTENSIONS:
        raise AudioInputError("Unsupported audio type.")
    return normalized


def validate_audio(audio: bytes, mime_type: str | None) -> str:
    if not audio:
        raise AudioInputError("Audio file is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise AudioInputError("Audio file exceeds the 16 MB limit.")
    return normalize_audio_mime_type(mime_type)


def transcribe_audio(
    audio: bytes,
    mime_type: str | None,
    language: TranscriptionLanguage,
) -> str:
    if language not in {"en", "ur"}:
        raise AudioInputError("Unsupported transcription language.")

    normalized_mime_type = validate_audio(audio, mime_type)
    if not API_KEY:
        raise TranscriptionServiceError("P9_API_KEY is not configured.")

    model = WHISPER_URDU_MODEL if language == "ur" else WHISPER_MODEL
    audio_file = (
        f"voice-input{AUDIO_EXTENSIONS[normalized_mime_type]}",
        audio,
        normalized_mime_type,
    )

    try:
        client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            timeout=60.0,
        )
        response = client.audio.transcriptions.create(
            model=model,
            file=audio_file,
            language=language,
        )
    except OpenAIError as error:
        raise TranscriptionServiceError(
            "Paranine transcription request failed."
        ) from error

    text = getattr(response, "text", None)
    if not isinstance(text, str):
        raise TranscriptionServiceError(
            "Paranine returned an invalid transcription response."
        )
    return text.strip()
