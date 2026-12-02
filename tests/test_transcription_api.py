import os
import unittest
from unittest.mock import patch

os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test-token")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "test-verify")
os.environ.setdefault("WHATSAPP_APP_SECRET", "test-secret")

from fastapi.testclient import TestClient

from app import main


class TranscriptionApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)

    def test_transcribe_passes_audio_and_explicit_language(self):
        with patch.object(
            main,
            "transcribe_audio",
            return_value="Where can I file a case?",
        ) as transcribe:
            response = self.client.post(
                "/transcribe",
                files={"file": ("question.ogg", b"audio", "audio/ogg")},
                data={"language": "en"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "Where can I file a case?"})
        transcribe.assert_called_once_with(b"audio", "audio/ogg", "en")

    def test_transcribe_requires_an_explicit_supported_language(self):
        with patch.object(main, "transcribe_audio") as transcribe:
            response = self.client.post(
                "/transcribe",
                files={"file": ("question.ogg", b"audio", "audio/ogg")},
                data={"language": "auto"},
            )

        self.assertEqual(response.status_code, 422)
        transcribe.assert_not_called()

    def test_transcribe_rejects_unsupported_audio(self):
        with patch.object(
            main,
            "transcribe_audio",
            side_effect=main.AudioInputError("Unsupported audio type."),
        ):
            response = self.client.post(
                "/transcribe",
                files={"file": ("question.pdf", b"audio", "application/pdf")},
                data={"language": "ur"},
            )

        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["detail"], "Unsupported audio type.")

    def test_transcribe_returns_unprocessable_for_empty_transcript(self):
        with patch.object(main, "transcribe_audio", return_value="   "):
            response = self.client.post(
                "/transcribe",
                files={"file": ("question.ogg", b"audio", "audio/ogg")},
                data={"language": "ur"},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("No speech", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
