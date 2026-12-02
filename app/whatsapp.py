import os
from urllib.parse import quote, urlparse

import httpx

from app.transcription import MAX_AUDIO_BYTES

WHATSAPP_TOKEN = os.environ["WHATSAPP_ACCESS_TOKEN"]

GRAPH_VERSION = os.getenv(
    "WHATSAPP_GRAPH_API_VERSION",
    "v27.0"
)

MAX_MESSAGE_LENGTH = 4096


class WhatsAppMediaError(RuntimeError):
    pass


def download_whatsapp_media(media_id: str) -> tuple[bytes, str | None]:
    if not media_id:
        raise WhatsAppMediaError("WhatsApp audio message has no media ID.")

    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    media_info_url = (
        f"https://graph.facebook.com/{GRAPH_VERSION}/{quote(media_id, safe='')}"
    )

    try:
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            media_info_response = client.get(media_info_url, headers=headers)
            media_info_response.raise_for_status()
            media_info = media_info_response.json()
            media_url = (
                media_info.get("url")
                if isinstance(media_info, dict)
                else None
            )
            if not isinstance(media_url, str):
                raise WhatsAppMediaError(
                    "WhatsApp did not return a media download URL."
                )

            parsed_url = urlparse(media_url)
            hostname = (parsed_url.hostname or "").lower()
            trusted_host = (
                hostname == "graph.facebook.com"
                or hostname.endswith(".fbsbx.com")
                or hostname.endswith(".fbcdn.net")
            )
            if parsed_url.scheme != "https" or not trusted_host:
                raise WhatsAppMediaError(
                    "WhatsApp returned an untrusted media download URL."
                )

            audio = bytearray()
            with client.stream("GET", media_url, headers=headers) as response:
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                if content_length and content_length.isdigit():
                    if int(content_length) > MAX_AUDIO_BYTES:
                        raise WhatsAppMediaError(
                            "WhatsApp audio exceeds the 16 MB limit."
                        )

                for chunk in response.iter_bytes():
                    if len(audio) + len(chunk) > MAX_AUDIO_BYTES:
                        raise WhatsAppMediaError(
                            "WhatsApp audio exceeds the 16 MB limit."
                        )
                    audio.extend(chunk)

                mime_type = response.headers.get("content-type")
                if mime_type:
                    mime_type = mime_type.split(";", maxsplit=1)[0].strip()

            return bytes(audio), mime_type
    except httpx.HTTPError as error:
        raise WhatsAppMediaError(
            "Could not retrieve the WhatsApp audio message."
        ) from error
    except ValueError as error:
        raise WhatsAppMediaError(
            "WhatsApp returned invalid media metadata."
        ) from error


def _split_message(message: str) -> list[str]:
    parts = []

    while len(message) > MAX_MESSAGE_LENGTH:
        window = message[:MAX_MESSAGE_LENGTH]
        split_at = window.rfind("\n\n")

        if split_at >= MAX_MESSAGE_LENGTH // 2:
            split_at += 2
        else:
            split_at = max(
                window.rfind("\n"),
                window.rfind(" ")
            )
            if split_at >= MAX_MESSAGE_LENGTH // 2:
                split_at += 1
            else:
                split_at = MAX_MESSAGE_LENGTH

        parts.append(message[:split_at])
        message = message[split_at:]

    if message or not parts:
        parts.append(message)

    return parts


def send_whatsapp_message(
    phone_number_id: str,
    recipient: str,
    message: str
):
    url = (
        f"https://graph.facebook.com/"
        f"{GRAPH_VERSION}/{phone_number_id}/messages"
    )

    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json"
    }

    result = None
    try:
        for part in _split_message(message):
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": recipient,
                "type": "text",
                "text": {
                    "preview_url": False,
                    "body": part
                }
            }

            response = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()

    except httpx.HTTPStatusError as exc:
        print("Meta API Error:", exc.response.text)

    return result