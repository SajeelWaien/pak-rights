# Voice input

## Web API

The backend exposes `POST /transcribe` as a multipart upload endpoint. Send an audio file in the `file` field and select a transcription language with `language=en` or `language=ur`. The language is required; the service selects the corresponding Paranine Whisper model and returns `{"text":"..."}`.

The browser client can then send that transcript to the existing `POST /chat` endpoint, preserving its `conversation_id` and other chat options:

```text
POST /transcribe
Content-Type: multipart/form-data
file=<audio file>
language=ur
```

```json
{"text": "Transcribed question"}
```

Pass the returned text as `question` in the subsequent `/chat` JSON request. This repository contains the backend API only; recording controls and browser UI belong to the web client.

Unsupported or empty audio returns `415`; missing or unsupported language and unrecognized speech return `422`; a Paranine service failure returns `502`. Audio uploads are limited to 16 MB and are not persisted.

## WhatsApp

The webhook accepts WhatsApp audio messages, retrieves the media from Meta using the configured WhatsApp access token, transcribes it, and sends the transcript through the same message processing path as a typed question. Downloaded audio is limited to 16 MB and held only for the duration of processing.

The default voice transcription language is Urdu. Users can change their saved preference by sending `/language en` or `/language ur`. The preference is scoped to the sender and WhatsApp business phone number. Text messages and existing conversation commands continue to work as before.

If media retrieval or transcription fails, the user receives an error reply asking them to retry or send the question as text.
