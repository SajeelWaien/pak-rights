import logging
import sqlite3
from pathlib import Path

from app.clarification import (
    conversation_lock,
    delete_clarification_state,
    extract_brief_modifier,
    has_pending_clarification,
    prepare_turn,
)
from app.memory import get_memory
from app.search_legal_docs import search_legal_docs_stream
from app.intent_classifier import classify_intent

from app.transcription import (
    AudioInputError,
    TranscriptionServiceError,
    transcribe_audio,
)
from app.whatsapp import (
    WhatsAppMediaError,
    download_whatsapp_media,
    send_whatsapp_message,
)

from app.whatsapp_store import (
    claim_message,
    get_whatsapp_language,
    get_or_create_conversation,
    create_new_conversation,
    list_conversations,
    set_current_conversation,
    set_whatsapp_language,
)


logger = logging.getLogger(__name__)

DEFAULT_MODEL = "paranine/gpt-oss-120b(high)"
PROCESSING_MESSAGE = (
    "I'm reviewing your question so I can provide the most relevant guidance. "
    "I'll respond shortly."
)
BRIEF_USAGE_MESSAGE = (
    "Use /brief followed by your question, for example:\n"
    "/brief What are my options?"
)
HISTORY_LIMIT = 5
HISTORY_PREVIEW_LENGTH = 120
HISTORY_USAGE_MESSAGE = "Use /history to see your recent conversations."
RESUME_USAGE_MESSAGE = (
    "Use /resume followed by a number from your /history list."
)
LANGUAGE_USAGE_MESSAGE = (
    "Use /language ur for Urdu voice messages or /language en for English."
)


def _whatsapp_lock_key(phone_number_id: str, wa_id: str) -> str:
    return f"whatsapp:{phone_number_id}:{wa_id}"


def _append_sources(answer: str, sources: list[dict]) -> str:
    if not sources:
        return answer

    source_lines = []
    for source in sources:
        file_name = source.get("file") or "Legal document"
        source_lines.append(
            f"• {Path(file_name).stem} "
            f"(Page {source.get('page', 'N/A')})"
        )

    return answer + "\n\nSources:\n" + "\n".join(source_lines)


def _conversation_preview(conversation_id: str) -> str:
    messages = get_memory(conversation_id).get_all()

    for message in reversed(messages):
        role = getattr(message, "role", None)
        role_value = getattr(role, "value", str(role or "")).lower()
        content = " ".join((getattr(message, "content", "") or "").split())
        if role_value == "user" and content:
            if len(content) > HISTORY_PREVIEW_LENGTH:
                return content[:HISTORY_PREVIEW_LENGTH - 3].rstrip() + "..."
            return content

    return "No messages yet"


def _history_message(conversations: list[dict]) -> str:
    if not conversations:
        return "You don't have any saved conversations yet."

    lines = ["Your recent conversations:"]
    for number, conversation in enumerate(conversations, start=1):
        created_at = conversation["created_at"][:10]
        preview = _conversation_preview(conversation["conversation_id"])
        lines.append(f"{number}. {created_at} - {preview}")

    lines.append("To continue one, send /resume followed by its number.")
    return "\n".join(lines)


def process_whatsapp_message(
    phone_number_id: str,
    wa_id: str,
    message_id: str,
    question: str = "",
    audio_media_id: str | None = None,
    audio_mime_type: str | None = None,
):

    # Prevent duplicate processing
    if not claim_message(message_id):
        return

    lock_key = _whatsapp_lock_key(phone_number_id, wa_id)

    # Serialize the whole turn, not just the state transition.  Two messages
    # from the same WhatsApp user must not both be treated as the reply to one
    # clarification round.  Use the WhatsApp identity, not the conversation ID,
    # so /new cannot race a message that already read the old conversation.
    with conversation_lock(lock_key):
        if audio_media_id:
            try:
                audio, downloaded_mime_type = download_whatsapp_media(
                    audio_media_id
                )
                mime_type = (
                    downloaded_mime_type
                    if downloaded_mime_type
                    and downloaded_mime_type.lower().startswith("audio/")
                    else audio_mime_type or downloaded_mime_type
                )
                language = get_whatsapp_language(phone_number_id, wa_id)
                question = transcribe_audio(audio, mime_type, language)
            except (
                AudioInputError,
                TranscriptionServiceError,
                WhatsAppMediaError,
                sqlite3.Error,
            ):
                logger.exception("Could not transcribe WhatsApp voice message")
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    "Sorry, I couldn't transcribe that voice message. "
                    "Please try again or send your question as text.",
                )
                return

            if not question.strip():
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    "I couldn't hear speech in that voice message. "
                    "Please try again or send your question as text.",
                )
                return

        parts = question.strip().split(maxsplit=1)
        command = parts[0].lower() if parts else ""

        if command == "/language":
            language = parts[1].lower() if len(parts) == 2 else ""
            if language not in {"ur", "en"}:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    LANGUAGE_USAGE_MESSAGE,
                )
                return

            try:
                set_whatsapp_language(phone_number_id, wa_id, language)
            except sqlite3.Error:
                logger.exception("Could not save WhatsApp language preference")
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    "Sorry, I couldn't update your voice language. "
                    "Please try again.",
                )
                return
            label = "Urdu" if language == "ur" else "English"
            send_whatsapp_message(
                phone_number_id,
                wa_id,
                f"Voice transcription language set to {label}.",
            )
            return

        if command == "/history":
            if len(parts) != 1:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    HISTORY_USAGE_MESSAGE
                )
                return

            try:
                conversations = list_conversations(
                    phone_number_id,
                    wa_id,
                    limit=HISTORY_LIMIT,
                )
                message = _history_message(conversations)
            except Exception:
                logger.exception("Could not load WhatsApp conversation history")
                message = "Sorry, I couldn't load your conversation history."

            send_whatsapp_message(phone_number_id, wa_id, message)
            return

        if command == "/resume":
            if len(parts) != 2:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    RESUME_USAGE_MESSAGE
                )
                return

            try:
                selection = int(parts[1])
            except ValueError:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    RESUME_USAGE_MESSAGE
                )
                return

            try:
                conversations = list_conversations(
                    phone_number_id,
                    wa_id,
                    limit=HISTORY_LIMIT,
                )
                if not conversations:
                    message = "You don't have any saved conversations yet."
                elif selection < 1 or selection > len(conversations):
                    message = (
                        "That number isn't in your recent history. "
                        "Send /history to see the available conversations."
                    )
                else:
                    selected = conversations[selection - 1]
                    resumed = set_current_conversation(
                        phone_number_id,
                        wa_id,
                        selected["conversation_id"],
                    )
                    if resumed:
                        message = (
                            f"Resumed conversation from "
                            f"{selected['created_at'][:10]}. "
                            "Send your next question to continue."
                        )
                    else:
                        logger.error("Could not select WhatsApp conversation")
                        message = (
                            "Sorry, I couldn't resume that conversation. "
                            "Please try /history again."
                        )
            except Exception:
                logger.exception("Could not resume WhatsApp conversation")
                message = "Sorry, I couldn't resume that conversation."

            send_whatsapp_message(phone_number_id, wa_id, message)
            return

        # /new may be sent alone or prefix the first question in a new chat.
        conversation_id = None
        if command == "/new":
            old_conversation_id = get_or_create_conversation(
                phone_number_id,
                wa_id
            )

            delete_clarification_state(old_conversation_id)
            conversation_id = create_new_conversation(
                phone_number_id,
                wa_id,
            )

            question = parts[1] if len(parts) > 1 else ""

            if not question:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    "Started a new legal discussion. How can I help?"
                )
                return

        brief, question_text = extract_brief_modifier(question)
        if brief and not question_text:
            send_whatsapp_message(
                phone_number_id,
                wa_id,
                BRIEF_USAGE_MESSAGE
            )
            return

        if conversation_id is None:
            conversation_id = get_or_create_conversation(
                phone_number_id,
                wa_id
            )

        answer_command = question_text.lower() in {"/answer", "/justanswer"}
        try:
            pending_clarification = has_pending_clarification(conversation_id)
        except (sqlite3.Error, OSError):
            logger.exception(
                "Could not check pending WhatsApp clarification state"
            )
            pending_clarification = True

        defer_intent_classification = (
            pending_clarification or answer_command
        )
        try:
            memory = get_memory(conversation_id)
        except Exception:
            logger.exception("Could not load WhatsApp conversation memory")
            send_whatsapp_message(
                phone_number_id,
                wa_id,
                "Sorry, I couldn't process your question. Please try again.",
            )
            return

        intent = None
        if not defer_intent_classification:
            intent = classify_intent(
                question_text,
                model_name=DEFAULT_MODEL,
                memory=memory,
            )
            if intent != "legal_query":
                from app.search_legal_docs import CANNED_RESPONSES
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    CANNED_RESPONSES[intent]
                )
                return

        try:
            send_whatsapp_message(
                phone_number_id,
                wa_id,
                PROCESSING_MESSAGE
            )

            try:
                prepared = prepare_turn(
                    conversation_id=conversation_id,
                    message=question_text,
                    model_name=DEFAULT_MODEL,
                    memory=memory,
                    brief=brief,
                )
            except Exception:
                logger.exception(
                    "Clarification preprocessing failed; answering normally"
                )
                prepared = None

            if prepared is not None and prepared.needs_clarification:
                send_whatsapp_message(
                    phone_number_id,
                    wa_id,
                    prepared.message or ""
                )
                return

            if intent is None:
                if (
                    prepared is not None
                    and (
                        prepared.case_context
                        or prepared.answer_guidance
                    )
                ) or (
                    prepared is None and defer_intent_classification
                ):
                    intent = "legal_query"
                else:
                    intent = classify_intent(
                        question_text,
                        model_name=DEFAULT_MODEL,
                        memory=memory,
                    )

                if intent != "legal_query":
                    from app.search_legal_docs import CANNED_RESPONSES
                    send_whatsapp_message(
                        phone_number_id,
                        wa_id,
                        CANNED_RESPONSES[intent]
                    )
                    return

            answer_parts = []
            sources = []

            for event in search_legal_docs_stream(
                question=question_text,
                model_name=DEFAULT_MODEL,
                conversation_id=conversation_id,
                whatsapp_format=True,
                memory=memory,
                case_context=(
                    prepared.case_context if prepared is not None else None
                ),
                answer_guidance=(
                    prepared.answer_guidance if prepared is not None else None
                ),
                brief=(
                    prepared.brief if prepared is not None else brief
                ),
                intent=intent,
            ):

                if event.get("type") == "token":
                    answer_parts.append(
                        event.get("text", "")
                    )

                elif event.get("type") == "sources":
                    sources = event.get("sources", [])

                elif event.get("type") == "error":
                    raise RuntimeError(event.get("message"))

            answer = "".join(answer_parts).strip()
            if answer:
                answer = _append_sources(answer, sources)

            send_whatsapp_message(
                phone_number_id,
                wa_id,
                answer or "I couldn't generate an answer. Please try again."
            )

            # Only clear the pending round after an answer has been produced.
            delete_clarification_state(conversation_id)

        except Exception:

            logger.exception("WhatsApp RAG processing failed")

            send_whatsapp_message(
                phone_number_id,
                wa_id,
                "Sorry, I couldn't process your question. Please try again."
            )
