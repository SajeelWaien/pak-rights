import json
import logging
import os
import re
import sqlite3
import threading

from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal
from weakref import WeakValueDictionary

from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel, Field

from app.config import get_llm


logger = logging.getLogger(__name__)

DEFAULT_MAX_QUESTIONS = 3
MAX_ALLOWED_QUESTIONS = 5
DEFAULT_TTL_HOURS = 24
MAX_QUESTION_LENGTH = 320
MAX_CONTEXT_LENGTH = 5000

CLARIFICATION_DB_PATH = Path(
    os.getenv("CLARIFICATION_DB_PATH", "./storage/clarification.sqlite3")
)

_CONVERSATION_LOCKS: WeakValueDictionary[str, threading.RLock] = (
    WeakValueDictionary()
)
_CONVERSATION_LOCKS_GUARD = threading.Lock()

_STORE: "ClarificationStore | None" = None
_STORE_LOCK = threading.Lock()


class ClarificationAnswer(BaseModel):
    question: str = ""
    answer: str | None = None


class IntakeDecision(BaseModel):
    """Structured result of either clarification turn.

    Turn one uses ``needs_clarification``, ``questions``, and ``urgent``.
    Turn two uses ``topic``, ``user_declined``, and ``answers``.  Keeping one
    schema keeps the LLM contract small and makes the fallback paths simple.
    """

    needs_clarification: bool = False
    questions: list[str] = Field(default_factory=list)
    topic: Literal["same", "new"] = "same"
    user_declined: bool = False
    urgent: bool = False
    answers: list[ClarificationAnswer] = Field(default_factory=list)


@dataclass(frozen=True)
class ClarificationState:
    conversation_id: str
    original_question: str
    questions: tuple[str, ...]
    updated_at: datetime
    brief: bool = False


@dataclass(frozen=True)
class PreparedTurn:
    status: Literal["answer", "clarification"]
    original_question: str
    questions: tuple[str, ...] = field(default_factory=tuple)
    message: str | None = None
    case_context: str | None = None
    answer_guidance: str | None = None
    brief: bool = False

    @property
    def needs_clarification(self) -> bool:
        return self.status == "clarification"


class ClarificationStore:
    """Small SQLite store for the one pending clarification round."""

    def __init__(
        self,
        path: str | Path = CLARIFICATION_DB_PATH,
        ttl_hours: float | None = None,
    ):
        self.path = Path(path)
        self.ttl_hours = (
            _configured_ttl_hours() if ttl_hours is None else float(ttl_hours)
        )
        self._schema_lock = threading.Lock()
        self._schema_ready = False

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return

        with self._schema_lock:
            if self._schema_ready:
                return

            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS clarification_sessions (
                        conversation_id TEXT PRIMARY KEY,
                        original_question TEXT NOT NULL,
                        questions_json TEXT NOT NULL,
                        brief INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(clarification_sessions)"
                    )
                }
                if "brief" not in columns:
                    conn.execute(
                        """
                        ALTER TABLE clarification_sessions
                        ADD COLUMN brief INTEGER NOT NULL DEFAULT 0
                        """
                    )

                conn.commit()

            self._schema_ready = True

    def _connect(self) -> sqlite3.Connection:
        self._ensure_schema()
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def get(
        self,
        conversation_id: str,
        now: datetime | None = None,
    ) -> ClarificationState | None:
        now = now or datetime.now(timezone.utc)

        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT conversation_id, original_question, questions_json,
                       brief, updated_at
                FROM clarification_sessions
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

            if row is None:
                return None

            updated_at = _parse_datetime(row["updated_at"])
            if updated_at is None or now - updated_at > timedelta(
                hours=self.ttl_hours
            ):
                conn.execute(
                    """
                    DELETE FROM clarification_sessions
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                )
                conn.commit()
                return None

            try:
                questions = json.loads(row["questions_json"])
            except (TypeError, json.JSONDecodeError):
                questions = None

            if not isinstance(questions, list):
                conn.execute(
                    """
                    DELETE FROM clarification_sessions
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                )
                conn.commit()
                return None

            clean_questions = tuple(
                question
                for question in questions
                if isinstance(question, str) and question.strip()
            )
            if not clean_questions:
                conn.execute(
                    """
                    DELETE FROM clarification_sessions
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                )
                conn.commit()
                return None

            return ClarificationState(
                conversation_id=row["conversation_id"],
                original_question=row["original_question"],
                questions=clean_questions,
                updated_at=updated_at,
                brief=bool(row["brief"]),
            )

    def save(
        self,
        conversation_id: str,
        original_question: str,
        questions: list[str] | tuple[str, ...],
        now: datetime | None = None,
        brief: bool = False,
    ) -> ClarificationState:
        now = now or datetime.now(timezone.utc)
        timestamp = now.isoformat()

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO clarification_sessions (
                    conversation_id, original_question, questions_json,
                    brief, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    original_question = excluded.original_question,
                    questions_json = excluded.questions_json,
                    brief = excluded.brief,
                    updated_at = excluded.updated_at
                """,
                (
                    conversation_id,
                    original_question,
                    json.dumps(list(questions), ensure_ascii=False),
                    int(bool(brief)),
                    timestamp,
                    timestamp,
                ),
            )
            conn.commit()

        return ClarificationState(
            conversation_id=conversation_id,
            original_question=original_question,
            questions=tuple(questions),
            updated_at=now,
            brief=bool(brief),
        )

    def delete(self, conversation_id: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                DELETE FROM clarification_sessions
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )
            conn.commit()


def _configured_max_questions() -> int:
    raw = os.getenv("CLARIFICATION_MAX_QUESTIONS", str(DEFAULT_MAX_QUESTIONS))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid CLARIFICATION_MAX_QUESTIONS=%r; using %s",
            raw,
            DEFAULT_MAX_QUESTIONS,
        )
        return DEFAULT_MAX_QUESTIONS
    return max(0, min(MAX_ALLOWED_QUESTIONS, value))


def _configured_ttl_hours() -> float:
    raw = os.getenv(
        "CLARIFICATION_STATE_TTL_HOURS",
        str(DEFAULT_TTL_HOURS),
    )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid CLARIFICATION_STATE_TTL_HOURS=%r; using %s",
            raw,
            DEFAULT_TTL_HOURS,
        )
        return DEFAULT_TTL_HOURS
    return value if value > 0 else DEFAULT_TTL_HOURS


def _parse_datetime(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


_BRIEF_COMMAND = re.compile(r"^\s*/brief(?:\s+|$)", re.IGNORECASE)


def extract_brief_modifier(message: str) -> tuple[bool, str]:
    """Return ``(brief_requested, message_without_modifier)``.

    ``/brief`` is only recognised as a leading command, so a normal sentence
    that merely contains the word is left untouched.  The command itself may
    be followed by whitespace and the user's question.
    """

    match = _BRIEF_COMMAND.match(message)
    if match is None:
        return False, message.strip()
    return True, message[match.end():].strip()


def get_clarification_store() -> ClarificationStore:
    global _STORE

    if _STORE is not None:
        return _STORE

    with _STORE_LOCK:
        if _STORE is None:
            _STORE = ClarificationStore()
        return _STORE


def has_pending_clarification(
    conversation_id: str,
    store: ClarificationStore | None = None,
) -> bool:
    return (store or get_clarification_store()).get(conversation_id) is not None


@contextmanager
def conversation_lock(conversation_id: str):
    """Serialize turns for one conversation inside this process.

    The application is deployed as a single uvicorn process.  A process-local
    lock is enough to keep two WhatsApp messages from racing the same pending
    state; a multi-process deployment would need a database/queue lock instead.
    """

    with _CONVERSATION_LOCKS_GUARD:
        lock = _CONVERSATION_LOCKS.get(conversation_id)
        if lock is None:
            lock = threading.RLock()
            _CONVERSATION_LOCKS[conversation_id] = lock

    with lock:
        yield


def delete_clarification_state(
    conversation_id: str,
    store: ClarificationStore | None = None,
) -> None:
    try:
        (store or get_clarification_store()).delete(conversation_id)
    except Exception:
        logger.exception(
            "Could not delete clarification state for %s",
            conversation_id,
        )


def render_clarification_message(questions: list[str] | tuple[str, ...]) -> str:
    questions = list(questions)
    if not questions:
        return ""

    if len(questions) == 1:
        return (
            "To give you a focused answer, I need one detail:\n\n"
            f"{questions[0]}\n\n"
            "Please reply in one message. If you're unsure, just say so."
        )

    numbered = "\n".join(
        f"{index}. {question}"
        for index, question in enumerate(questions, start=1)
    )
    return (
        "To give you a focused answer, I need a few details:\n\n"
        f"{numbered}\n\n"
        "Please reply in one message, using the numbers. "
        "If you're unsure about any, just say so."
    )


GATE_PROMPT = """
You are the intake controller for a Pakistani legal information assistant.
Decide whether the assistant can give a useful, focused answer now, or whether
the user first needs to supply a small number of facts.

Use a clarify-first default for case-specific questions. Before answering,
identify whether one missing fact could narrow the response to a more specific
answer about the user's rights, obligations, eligibility, amount, options,
applicable law, procedure, or next steps. If so, ask the smallest useful
question, even when a broad overview could be given without it. Do not require
certainty that different facts produce different outcomes: when a missing
fact is likely to make the answer meaningfully more specific, ask.

Answer directly only when the request is already specific enough for a focused
answer, or when the user explicitly asks for general information (such as a
definition or overview) that does not depend on personal facts. Do not answer
a broad case-specific question with only a generic overview when one concise
question could materially narrow the guidance.

Do not ask for clarification when:
- the question is a general question about the law, a definition, punishment,
  or procedure, explicitly asked as general information rather than advice
  about the user's situation;
- the missing detail would only add colour and not materially change the
  applicable law, practical advice, or next steps;
- a clearly stated assumption would not materially change the useful answer
  or practical next steps;
- the user is in an urgent situation (arrest, detention, violence, a threat,
  or an imminent deadline);
- the user says "just answer", "I don't know", or otherwise declines.

When clarification is needed:
- Ask only the smallest useful set of independent, high-impact questions.
- Ask at most {max_questions}.
- Ask one fact per question, in one short sentence.
- Use clear, grammatically correct English.
- Never ask more than one question mark in a question.
- If one question must be answered before the next question can be chosen,
  ask only that first question.
- Do not ask for personal data: CNIC/NIC, phone or WhatsApp number, email,
  home or postal address, names, passport/account/card numbers, or documents.
- Do not ask for facts already supplied in the message or recent history.
- Ask for facts, not legal conclusions or opinions.
- Prefer concrete choices where possible, for example province, relationship,
  written/oral agreement, or procedural stage.

Recent conversation:
{history}

Latest user message:
{question}

Return one JSON object and nothing else. Use this exact shape:
{{
  "needs_clarification": false,
  "questions": [],
  "urgent": false
}}

Set "urgent" to true only for an apparently urgent situation that should
bypass clarification.
"""


REPLY_PROMPT = """
You are resolving exactly one clarification round for a Pakistani legal
information assistant. The assistant asked the questions below. The user has
now replied. Extract the facts the user supplied.

Original question:
{original_question}

Clarification questions:
{questions}

User's reply:
{reply}

Return one JSON object and nothing else. Use this exact shape:
{{
  "topic": "same",
  "user_declined": false,
  "answers": [
    {{"question": "the question that was asked", "answer": "the user's answer"}}
  ]
}}

Rules:
- Do not ask any new questions.
- Set "topic" to "new" only when the reply changes to a different legal matter
  that is unrelated to the original question. A short answer such as "Punjab"
  or "No" is still the same topic.
- Set "user_declined" to true when the user says "just answer", "I don't know",
  "skip", or otherwise refuses to provide the requested facts.
- Include only answers the user actually supplied. Do not infer or invent an
  answer.
- If the user answered only some questions, return only those answers.
- Use the question text from the list above where possible.
"""


URGENT_GUIDANCE = """
The user appears to be in an urgent situation. Answer now without asking for
more information. Put immediate practical steps first, mention time-sensitive
risks, and clearly say that this is legal information rather than a substitute
for a lawyer.
"""


def _truncate(value: str, limit: int) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _recent_history_text(memory: Any, max_messages: int = 6) -> str:
    if memory is None:
        return "(none)"

    try:
        messages = memory.get_all()
    except Exception:
        logger.exception("Could not read chat history for clarification")
        return "(unavailable)"

    lines = []
    for message in messages[-max_messages:]:
        role = getattr(message, "role", None)
        role_value = getattr(role, "value", str(role or "")).lower()
        if role_value not in {"user", "assistant"}:
            continue
        content = _truncate(getattr(message, "content", "") or "", 700)
        if content:
            lines.append(f"{role_value.title()}: {content}")

    return "\n".join(lines) or "(none)"


def _llm_text(llm: Any, prompt: str) -> str:
    response = llm.complete(prompt)
    text = getattr(response, "text", None)
    if text is None:
        text = str(response)
    return text


def _extract_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    raise ValueError("LLM response did not contain a JSON object")


def _coerce_decision_payload(payload: dict[str, Any]) -> dict[str, Any]:
    clean = dict(payload)

    questions = clean.get("questions")
    if isinstance(questions, str):
        clean["questions"] = [questions]
    elif isinstance(questions, list):
        clean["questions"] = [
            item.get("question") or item.get("text")
            if isinstance(item, dict)
            else item
            for item in questions
        ]
    else:
        clean["questions"] = []

    if "needs_clarification" not in clean:
        clean["needs_clarification"] = bool(clean["questions"])

    answers = clean.get("answers")
    if isinstance(answers, dict):
        clean["answers"] = [
            {"question": key, "answer": value}
            for key, value in answers.items()
        ]
    elif isinstance(answers, str):
        clean["answers"] = [{"question": "", "answer": answers}]
    elif isinstance(answers, list):
        normalized_answers = []
        for item in answers:
            if isinstance(item, dict):
                question = item.get("question", item.get("q", ""))
                answer = item.get("answer", item.get("a"))
                normalized_answers.append({
                    "question": "" if question is None else str(question),
                    "answer": None if answer is None else str(answer),
                })
            elif isinstance(item, str):
                normalized_answers.append({"question": "", "answer": item})
        clean["answers"] = normalized_answers
    else:
        clean["answers"] = []

    topic = clean.get("topic")
    if isinstance(topic, str):
        clean["topic"] = topic.strip().lower()
    else:
        clean["topic"] = "same"

    return clean


def _request_decision(llm: Any, prompt: str) -> IntakeDecision:
    last_error: Exception | None = None

    for attempt in range(2):
        current_prompt = prompt
        if attempt:
            current_prompt += (
                "\nYour previous response was not valid JSON. "
                "Return only the JSON object, with no explanation or code fence."
            )

        try:
            text = _llm_text(llm, current_prompt)
            payload = _extract_json_object(text)
            return IntakeDecision.model_validate(
                _coerce_decision_payload(payload)
            )
        except Exception as error:
            last_error = error
            logger.warning(
                "Clarification decision attempt %s failed: %s",
                attempt + 1,
                error,
            )

    raise ValueError("Could not obtain a valid clarification decision") from last_error


_PII_PATTERN = re.compile(
    r"\b(?:"
    r"cnic|nic|national identity card|identity card number|shahadar|"
    r"phone number|mobile number|whatsapp number|contact number|"
    r"email|e-mail|"
    r"home address|residential address|postal address|mailing address|"
    r"your (?:full |legal |real )?name|"
    r"\b(?:father|mother|husband|wife|spouse|guardian|child|son|daughter)"
    r"(?:'s|s')? name|"
    r"your (?:employer|landlord|tenant|colleague|witness)(?:'s|s')? name|"
    r"names? of (?:the )?(?:parties|party|person|people|individuals)|"
    r"date of birth|passport number|bank account|account number|iban|"
    r"card number"
    r")\b",
    re.IGNORECASE,
)

_LEADING_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*])\s*")


def _normalise_question(value: str) -> str:
    question = re.sub(r"\s+", " ", value).strip()
    question = _LEADING_MARKER.sub("", question).strip()
    return question


def _question_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _validate_questions(
    raw_questions: list[str],
    max_questions: int,
) -> list[str]:
    questions: list[str] = []
    seen: set[str] = set()

    for raw_question in raw_questions:
        if not isinstance(raw_question, str):
            continue

        question = _normalise_question(raw_question)
        if len(question) < 8 or len(question) > MAX_QUESTION_LENGTH:
            continue
        if question.count("?") > 1:
            continue
        if _PII_PATTERN.search(question):
            continue

        question = question.rstrip(" .;:")
        if not question.endswith("?"):
            question += "?"

        key = _question_key(question)
        if not key or key in seen:
            continue

        seen.add(key)
        questions.append(question)
        if len(questions) >= max_questions:
            break

    return questions


_STRONG_URGENT_PATTERN = re.compile(
    r"\b(?:"
    r"arrest(?:ed)?|detain(?:ed)?|in custody|police custody|"
    r"threat(?:ened|ening)?|violence|physical abuse|emergency|"
    r"about to be (?:arrested|detained|evicted|deported)|"
    r"right now|immediately"
    r")\b",
    re.IGNORECASE,
)

_TIME_URGENT_PATTERN = re.compile(
    r"\b(?:today|tomorrow|tonight|this week)\b",
    re.IGNORECASE,
)

_EVENT_URGENT_PATTERN = re.compile(
    r"\b(?:hearing|court|evict(?:ed|ion)?|deadline|notice|police|"
    r"arrest|detained|deport(?:ed|ation)?)\b",
    re.IGNORECASE,
)


def _looks_urgent(message: str) -> bool:
    if _STRONG_URGENT_PATTERN.search(message):
        return True
    return bool(
        _TIME_URGENT_PATTERN.search(message)
        and _EVENT_URGENT_PATTERN.search(message)
    )


_DECLINE_PATTERN = re.compile(
    r"(?:^|\b)(?:"
    r"/answer|just answer|answer (?:it )?anyway|answer without|"
    r"i (?:really )?don'?t know|i do not know|not sure|no idea|skip|"
    r"don'?t ask|no more questions|go ahead and answer"
    r")\b",
    re.IGNORECASE,
)


def _looks_like_decline(message: str) -> bool:
    return bool(_DECLINE_PATTERN.search(message))


def _build_questions_text(questions: tuple[str, ...]) -> str:
    return "\n".join(
        f"{index}. {question}"
        for index, question in enumerate(questions, start=1)
    )


def _similar_question(left: str, right: str) -> bool:
    left_key = _question_key(left)
    right_key = _question_key(right)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    if left_key in right_key or right_key in left_key:
        return True
    return SequenceMatcher(None, left_key, right_key).ratio() >= 0.72


def _clean_answers(
    answers: list[ClarificationAnswer],
) -> list[ClarificationAnswer]:
    cleaned = []
    for answer in answers:
        value = (answer.answer or "").strip()
        question = _normalise_question(answer.question or "")
        if not value:
            continue
        cleaned.append(
            ClarificationAnswer(
                question=_truncate(question, MAX_QUESTION_LENGTH),
                answer=_truncate(value, 1200),
            )
        )
    return cleaned


def _missing_questions(
    questions: tuple[str, ...],
    answers: list[ClarificationAnswer],
) -> list[str]:
    missing = []
    for question in questions:
        if not any(
            answer.answer
            and _similar_question(question, answer.question)
            for answer in answers
        ):
            missing.append(question)
    return missing


def _format_case_context(
    state: ClarificationState,
    reply: str,
    answers: list[ClarificationAnswer],
) -> str:
    lines = [
        "Original question:",
        _truncate(state.original_question, 1800),
        "",
        "Clarification questions asked:",
        _build_questions_text(state.questions),
        "",
        "User's clarification reply:",
        _truncate(reply, 2000),
    ]

    if answers:
        lines.extend([
            "",
            "Extracted facts (the user's quoted reply above is authoritative):",
        ])
        for index, answer in enumerate(answers, start=1):
            question = answer.question or "Clarification question"
            lines.append(
                f"{index}. Q: {_truncate(question, 300)} "
                f"A: {_truncate(answer.answer or '', 800)}"
            )

    return _truncate("\n".join(lines), MAX_CONTEXT_LENGTH)


def _build_answer_guidance(
    missing: list[str],
    declined: bool,
    extraction_failed: bool,
    urgent: bool,
) -> str:
    parts = [
        "Answer the original question using the clarification facts above. "
        "The user's quoted reply is the source of truth; extracted facts are "
        "only a convenience. "
        "Do not ask any further clarification questions in this response. "
        "If a material fact is missing, state the assumption you are making "
        "and how the answer could change."
    ]

    if declined:
        parts.append(
            "The user chose not to provide further details. Give a careful "
            "best-effort answer, make the uncertainty explicit, and do not "
            "press the user for the same facts again."
        )
    elif extraction_failed:
        parts.append(
            "The reply could not be structured automatically. Use the quoted "
            "reply carefully and do not invent facts that are not present."
        )
    elif missing:
        missing_text = "; ".join(_truncate(item, 180) for item in missing)
        parts.append(
            "The following questions were not clearly answered: "
            f"{missing_text}. Answer on a best-effort basis and identify the "
            "missing facts without asking the questions again."
        )
    else:
        parts.append(
            "Treat the user's answers as facts about their situation, not as "
            "legal authority. Cite only the retrieved legal documents."
        )

    if urgent:
        parts.append(URGENT_GUIDANCE)

    return " ".join(parts)


def _answer_turn(
    question: str,
    case_context: str | None = None,
    answer_guidance: str | None = None,
    brief: bool = False,
) -> PreparedTurn:
    return PreparedTurn(
        status="answer",
        original_question=question,
        case_context=case_context,
        answer_guidance=answer_guidance,
        brief=brief,
    )


def _remember_clarification(
    memory: Any,
    original_question: str,
    message: str,
) -> None:
    if memory is None:
        return

    memory.put(
        ChatMessage(
            role=MessageRole.USER,
            content=original_question,
        )
    )
    memory.put(
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=message,
        )
    )


def _get_decision_llm(model_name: str, llm: Any) -> Any:
    if llm is not None:
        return llm
    return get_llm(model_name, temperature=0.0, max_tokens=900)


def _start_new_matter(
    conversation_id: str,
    message: str,
    model_name: str,
    memory: Any,
    store: ClarificationStore,
    max_questions: int,
    llm: Any,
    brief: bool = False,
) -> PreparedTurn:
    if max_questions <= 0:
        logger.warning(
            "Clarification gate disabled (CLARIFICATION_MAX_QUESTIONS=0); "
            "answering conversation %s directly",
            conversation_id,
        )
        return _answer_turn(message, brief=brief)

    history = _recent_history_text(memory)
    prompt = GATE_PROMPT.format(
        max_questions=max_questions,
        history=history,
        question=_truncate(message, 3500),
    )

    try:
        decision = _request_decision(
            _get_decision_llm(model_name, llm),
            prompt,
        )
    except Exception:
        logger.exception("Clarification gate failed; answering normally")
        return _answer_turn(message, brief=brief)

    urgent = decision.urgent or _looks_urgent(message)
    if urgent:
        return _answer_turn(
            message,
            answer_guidance=URGENT_GUIDANCE,
            brief=brief,
        )

    questions = _validate_questions(
        decision.questions if decision.needs_clarification else [],
        max_questions,
    )
    if not questions:
        logger.info(
            "Clarification gate chose to answer conversation %s directly "
            "(needs_clarification=%s, urgent=%s)",
            conversation_id,
            decision.needs_clarification,
            urgent,
        )
        return _answer_turn(message, brief=brief)

    logger.info(
        "Clarification gate asked %s question(s) for conversation %s",
        len(questions),
        conversation_id,
    )

    try:
        store.save(
            conversation_id=conversation_id,
            original_question=message,
            questions=questions,
            brief=brief,
        )
    except Exception:
        logger.exception(
            "Could not save clarification state; answering normally"
        )
        return _answer_turn(message, brief=brief)

    clarification_message = render_clarification_message(questions)

    try:
        _remember_clarification(
            memory,
            original_question=message,
            message=clarification_message,
        )
    except Exception:
        logger.exception(
            "Could not store clarification turn in chat memory; "
            "rolling back pending state"
        )
        delete_clarification_state(conversation_id, store=store)
        return _answer_turn(message, brief=brief)

    return PreparedTurn(
        status="clarification",
        original_question=message,
        questions=tuple(questions),
        message=clarification_message,
        brief=brief,
    )


def _continue_pending_matter(
    state: ClarificationState,
    message: str,
    model_name: str,
    memory: Any,
    store: ClarificationStore,
    max_questions: int,
    llm: Any,
    brief: bool = False,
) -> PreparedTurn:
    declined = _looks_like_decline(message)
    decision: IntakeDecision | None = None
    extraction_failed = False

    if not declined:
        prompt = REPLY_PROMPT.format(
            original_question=_truncate(state.original_question, 2500),
            questions=_build_questions_text(state.questions),
            reply=_truncate(message, 3000),
        )
        try:
            decision = _request_decision(
                _get_decision_llm(model_name, llm),
                prompt,
            )
        except Exception:
            logger.exception(
                "Clarification reply extraction failed; answering with the "
                "raw reply"
            )
            extraction_failed = True

    if (
        decision is not None
        and decision.topic == "new"
        and not declined
        and not decision.user_declined
    ):
        delete_clarification_state(state.conversation_id, store=store)
        return _start_new_matter(
            conversation_id=state.conversation_id,
            message=message,
            model_name=model_name,
            memory=memory,
            store=store,
            max_questions=max_questions,
            llm=llm,
            # A new matter starts a fresh round.  It inherits brief mode only
            # when the new message itself carries /brief.
            brief=brief,
        )

    declined = declined or bool(decision and decision.user_declined)
    answers = _clean_answers(decision.answers) if decision else []
    missing = _missing_questions(state.questions, answers)

    return _answer_turn(
        question=state.original_question,
        case_context=_format_case_context(state, message, answers),
        answer_guidance=_build_answer_guidance(
            missing=missing,
            declined=declined,
            extraction_failed=extraction_failed,
            urgent=False,
        ),
        brief=state.brief or brief,
    )


def prepare_turn(
    conversation_id: str,
    message: str,
    model_name: str,
    memory: Any = None,
    store: ClarificationStore | None = None,
    max_questions: int | None = None,
    llm: Any = None,
    brief: bool = False,
) -> PreparedTurn:
    """Decide whether to ask one batch of questions or answer now.

    A pending state means exactly one clarification round is in progress.  The
    next user message is always treated as the answer; this function never
    asks a second batch for the same matter.  A clearly unrelated new legal
    question discards the old state and can start its own round.
    """

    store = store or get_clarification_store()
    if max_questions is None:
        max_questions = _configured_max_questions()
    else:
        max_questions = max(0, min(MAX_ALLOWED_QUESTIONS, int(max_questions)))

    parsed_brief, message = extract_brief_modifier(message)
    brief = brief or parsed_brief
    message = message.strip()
    if not message:
        return _answer_turn(message, brief=brief)

    with conversation_lock(conversation_id):
        try:
            pending = store.get(conversation_id)
        except Exception:
            logger.exception(
                "Could not read clarification state; answering normally"
            )
            return _answer_turn(message, brief=brief)

        if pending is not None:
            return _continue_pending_matter(
                state=pending,
                message=message,
                model_name=model_name,
                memory=memory,
                store=store,
                max_questions=max_questions,
                llm=llm,
                brief=brief,
            )

        if message.lower() in {"/answer", "/justanswer"}:
            return _answer_turn(
                message,
                answer_guidance=(
                    "The user asked you to answer without further "
                    "clarification. Answer the previous question on a "
                    "best-effort basis and do not ask for more details."
                ),
                brief=brief,
            )

        return _start_new_matter(
            conversation_id=conversation_id,
            message=message,
            model_name=model_name,
            memory=memory,
            store=store,
            max_questions=max_questions,
            llm=llm,
            brief=brief,
        )
