import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import transcription


class TranscriptionTest(unittest.TestCase):
    def setUp(self):
        self.client = SimpleNamespace(
            audio=SimpleNamespace(
                transcriptions=SimpleNamespace()
            )
        )
        self.create = Mock(
            return_value=SimpleNamespace(text="  My spoken question.  ")
        )
        self.client.audio.transcriptions.create = self.create

    @patch.object(transcription, "API_KEY", "test-key")
    @patch.object(transcription, "OpenAI")
    def test_english_uses_english_whisper_model(self, openai_client):
        openai_client.return_value = self.client

        result = transcription.transcribe_audio(
            b"audio bytes",
            "audio/ogg; codecs=opus",
            language="en",
        )

        self.assertEqual(result, "My spoken question.")
        openai_client.assert_called_once_with(
            base_url=transcription.BASE_URL,
            api_key="test-key",
            timeout=60.0,
        )
        self.create.assert_called_once_with(
            model="paranine/whisper-large-v3",
            file=("voice-input.ogg", b"audio bytes", "audio/ogg"),
            language="en",
        )

    @patch.object(transcription, "API_KEY", "test-key")
    @patch.object(transcription, "OpenAI")
    def test_urdu_uses_urdu_model_and_language(self, openai_client):
        openai_client.return_value = self.client

        transcription.transcribe_audio(
            b"audio bytes",
            "audio/webm",
            language="ur",
        )

        self.create.assert_called_once_with(
            model="paranine/whisper-large-v3-urdu",
            file=("voice-input.webm", b"audio bytes", "audio/webm"),
            language="ur",
        )

    def test_rejects_unsupported_mime_and_oversized_audio(self):
        with self.assertRaises(transcription.AudioInputError):
            transcription.transcribe_audio(
                b"audio",
                "video/mp4",
                language="en",
            )

        with self.assertRaises(transcription.AudioInputError):
            transcription.transcribe_audio(
                b"x" * (transcription.MAX_AUDIO_BYTES + 1),
                "audio/ogg",
                language="en",
            )

    def test_rejects_automatic_language_selection(self):
        with self.assertRaises(transcription.AudioInputError):
            transcription.transcribe_audio(
                b"audio",
                "audio/ogg",
                language="auto",
            )

    @patch.object(transcription, "API_KEY", "test-key")
    @patch.object(transcription, "OpenAI")
    def test_rejects_invalid_provider_transcription_response(
        self,
        openai_client,
    ):
        client = self.client
        client.audio.transcriptions.create.return_value = SimpleNamespace(
            text=None
        )
        openai_client.return_value = client

        with self.assertRaises(transcription.TranscriptionServiceError):
            transcription.transcribe_audio(
                b"audio",
                "audio/ogg",
                language="en",
            )


if __name__ == "__main__":
    unittest.main()
