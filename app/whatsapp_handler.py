import logging

from app.clarification import (
    conversation_lock,
    delete_clarification_state,
    extract_brief_modifier,
    prepare_turn,
)
from app.memory import get_memory
from app.rag import ask_stream

from app.whatsapp import send_whatsapp_message

from app.whatsapp_store import (
    claim_message,
    get_or_create_conversation,
    create_new_conversation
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


def _whatsapp_lock_key(phone_number_id: str, wa_id: str) -> str:
    return f"whatsapp:{phone_number_id}:{wa_id}"


def _append_sources(answer: str, sources: list[dict]) -> str:
    if not sources:
        return answer

    source_lines = []
    for source in sources:
        source_lines.append(
            f"• {source.get('file', 'Legal document')} "
            f"(Page {source.get('page', 'N/A')})"
        )

    return answer + "\n\nSources:\n" + "\n".join(source_lines)


def process_whatsapp_message(
    phone_number_id: str,
    wa_id: str,
    message_id: str,
    question: str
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
        # /new may be sent alone or prefix the first question in a new chat.
        parts = question.strip().split(maxsplit=1)
        conversation_id = None
        if parts and parts[0].lower() == "/new":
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

        try:
            send_whatsapp_message(
                phone_number_id,
                wa_id,
                PROCESSING_MESSAGE
            )

            memory = get_memory(conversation_id)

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

            answer_parts = []
            sources = []

            for event in ask_stream(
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
