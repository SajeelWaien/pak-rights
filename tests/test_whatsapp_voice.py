import os
import unittest
from unittest.mock import patch

os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test-token")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "test-verify")
os.environ.setdefault("WHATSAPP_APP_SECRET", "test-secret")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import whatsapp, whatsapp_handler, whatsapp_wh
from app.clarification import PreparedTurn


class _MediaResponse:
    def __init__(self, *, payload=None, chunks=(), headers=None):
        self.payload = payload
        self.chunks = chunks
        self.headers = headers or {}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload

    def iter_bytes(self):
        return iter(self.chunks)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class _MediaClient:
    def __init__(self, metadata, media):
        self.metadata = metadata
        self.media = media
        self.requests = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def get(self, url, *, headers):
        self.requests.append(("get", url, headers))
        return self.metadata

    def stream(self, method, url, *, headers):
        self.requests.append((method, url, headers))
        return self.media


class WhatsAppVoiceTest(unittest.TestCase):
    def test_language_command_persists_preference(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(whatsapp_handler, "set_whatsapp_language") as set_language,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "language-message",
                "/language en",
            )

        set_language.assert_called_once_with("phone-id", "wa-id", "en")
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            "Voice transcription language set to English.",
        )

    def test_invalid_language_command_shows_usage(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(whatsapp_handler, "set_whatsapp_language") as set_language,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "language-message",
                "/language auto",
            )

        set_language.assert_not_called()
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            whatsapp_handler.LANGUAGE_USAGE_MESSAGE,
        )

    def test_voice_transcript_is_processed_as_the_user_question(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="Where can I file a case?",
        )

        def fake_stream(**kwargs):
            self.assertEqual(
                kwargs["question"],
                "Where can I file a case?",
            )
            yield {"type": "token", "text": "You can file it in court."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "download_whatsapp_media",
                return_value=(b"audio bytes", "audio/ogg"),
            ) as download,
            patch.object(
                whatsapp_handler,
                "get_whatsapp_language",
                return_value="en",
            ),
            patch.object(
                whatsapp_handler,
                "transcribe_audio",
                return_value="Where can I file a case?",
            ) as transcribe,
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "has_pending_clarification",
                return_value=False,
            ),
            patch.object(
                whatsapp_handler,
                "classify_intent",
                return_value="legal_query",
            ),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ) as prepare,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(whatsapp_handler, "delete_clarification_state"),
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "audio-message",
                audio_media_id="media-id",
                audio_mime_type="audio/ogg",
            )

        download.assert_called_once_with("media-id")
        transcribe.assert_called_once_with(b"audio bytes", "audio/ogg", "en")
        self.assertEqual(
            prepare.call_args.kwargs["message"],
            "Where can I file a case?",
        )
        self.assertEqual(
            send.call_args_list[-1].args,
            ("phone-id", "wa-id", "You can file it in court."),
        )

    def test_media_download_uses_authenticated_meta_url_and_returns_audio(self):
        media_url = "https://lookaside.fbsbx.com/audio"
        client = _MediaClient(
            _MediaResponse(payload={"url": media_url}),
            _MediaResponse(
                chunks=(b"audio ", b"bytes"),
                headers={"content-type": "audio/ogg; codecs=opus"},
            ),
        )

        with patch.object(whatsapp.httpx, "Client", return_value=client):
            result = whatsapp.download_whatsapp_media("media-id")

        self.assertEqual(result, (b"audio bytes", "audio/ogg"))
        self.assertEqual(client.requests[1][0], "GET")
        self.assertEqual(client.requests[1][1], media_url)
        self.assertEqual(
            client.requests[1][2],
            {"Authorization": "Bearer test-token"},
        )

    def test_media_download_rejects_untrusted_url(self):
        client = _MediaClient(
            _MediaResponse(payload={"url": "https://example.com/audio"}),
            _MediaResponse(chunks=(b"audio",)),
        )

        with (
            patch.object(whatsapp.httpx, "Client", return_value=client),
            self.assertRaises(whatsapp.WhatsAppMediaError),
        ):
            whatsapp.download_whatsapp_media("media-id")

        self.assertEqual(len(client.requests), 1)

    def test_media_download_rejects_files_over_the_size_limit(self):
        media_url = "https://lookaside.fbsbx.com/audio"
        client = _MediaClient(
            _MediaResponse(payload={"url": media_url}),
            _MediaResponse(
                headers={
                    "content-length": str(whatsapp.MAX_AUDIO_BYTES + 1),
                },
            ),
        )

        with (
            patch.object(whatsapp.httpx, "Client", return_value=client),
            self.assertRaises(whatsapp.WhatsAppMediaError),
        ):
            whatsapp.download_whatsapp_media("media-id")

        self.assertEqual(len(client.requests), 2)

    def test_webhook_queues_audio_message_for_transcription(self):
        app = FastAPI()
        app.include_router(whatsapp_wh.router)
        client = TestClient(app)
        self.addCleanup(client.close)
        payload = {
            "entry": [{
                "changes": [{
                    "field": "messages",
                    "value": {
                        "metadata": {"phone_number_id": "phone-id"},
                        "messages": [{
                            "from": "wa-id",
                            "id": "message-id",
                            "type": "audio",
                            "audio": {
                                "id": "media-id",
                                "mime_type": "audio/ogg",
                                "voice": True,
                            },
                        }],
                    },
                }],
            }],
        }

        with (
            patch.object(whatsapp_wh, "verify_signature", return_value=True),
            patch.object(whatsapp_wh, "process_whatsapp_message") as process,
        ):
            response = client.post("/webhooks/whatsapp", json=payload)

        self.assertEqual(response.status_code, 200)
        process.assert_called_once_with(
            "phone-id",
            "wa-id",
            "message-id",
            "",
            "media-id",
            "audio/ogg",
        )


if __name__ == "__main__":
    unittest.main()
