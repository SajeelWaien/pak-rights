import json
import logging
import os

from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.clarification import (
    conversation_lock,
    delete_clarification_state,
    extract_brief_modifier,
    prepare_turn,
)
from app.memory import get_memory
from app.rag import initialize_index, is_index_ready
from app.search_legal_docs import search_legal_docs, search_legal_docs_stream
from app.transcription import (
    AudioInputError,
    MAX_AUDIO_BYTES,
    TranscriptionLanguage,
    TranscriptionServiceError,
    transcribe_audio,
)
from app.whatsapp_wh import router as whatsapp_router


logger = logging.getLogger(__name__)

ChatModel = Literal[
    "paranine/gpt-oss-120b(high)",
    "paranine/qwen-3.8-27b"
]


# Request schema
class ChatRequest(BaseModel):
    conversation_id: str | None = None
    question: str = Field(
        min_length=3,
        max_length=5000
    )

    model: ChatModel = "paranine/gpt-oss-120b(high)"


# Response schemas
class Source(BaseModel):
    file: str | None = None
    page: int | None = None
    score: float | None = None
    snippet: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    status: Literal["answer", "clarification"] = "answer"
    clarification_questions: list[str] = Field(default_factory=list)
    conversation_id: str


class TranscriptionResponse(BaseModel):
    text: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_index()
    yield


app = FastAPI(
    title="Pakistan Legal RAG API",
    description="Legal information assistant powered by Paranine and LlamaIndex",
    version="0.1.0",
    lifespan=lifespan
)
app.include_router(whatsapp_router)


# Allow your Next.js frontend to communicate with FastAPI
allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_voice(
    file: UploadFile = File(...),
    language: TranscriptionLanguage = Form(...),
):
    try:
        audio = await file.read(MAX_AUDIO_BYTES + 1)
    finally:
        await file.close()

    try:
        transcript = transcribe_audio(audio, file.content_type, language)
    except AudioInputError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except TranscriptionServiceError as error:
        logger.exception("Audio transcription failed")
        raise HTTPException(
            status_code=502,
            detail="Audio transcription failed. Please try again.",
        ) from error

    if not transcript:
        raise HTTPException(
            status_code=422,
            detail="No speech was recognized in the audio.",
        )

    return TranscriptionResponse(text=transcript)


@app.get("/health")
def health():
    index_ready = is_index_ready()
    return {
        "status": "ok" if index_ready else "degraded",
        "index_ready": index_ready
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if not is_index_ready():
        raise HTTPException(
            status_code=503,
            detail="Qdrant vector index is not ready."
        )

    brief, question = extract_brief_modifier(request.question)
    if brief and not question:
        raise HTTPException(
            status_code=400,
            detail="Please include a question after /brief."
        )

    conversation_id = str(request.conversation_id or uuid4())

    try:
        with conversation_lock(conversation_id):
            memory = get_memory(conversation_id)
            prepared = prepare_turn(
                conversation_id=conversation_id,
                message=question,
                model_name=request.model,
                memory=memory,
                brief=brief,
            )

            if prepared.needs_clarification:
                return ChatResponse(
                    answer=prepared.message or "",
                    sources=[],
                    status="clarification",
                    clarification_questions=list(prepared.questions),
                    conversation_id=conversation_id,
                )

            result = search_legal_docs(
                conversation_id=conversation_id,
                question=question,
                model_name=request.model,
                memory=memory,
                case_context=prepared.case_context,
                answer_guidance=prepared.answer_guidance,
                brief=prepared.brief,
            )

            delete_clarification_state(conversation_id)

            return ChatResponse(
                answer=result["answer"],
                sources=result["sources"],
                status="answer",
                conversation_id=conversation_id,
            )

    except Exception:
        logger.exception("Failed to process legal query")

        raise HTTPException(
            status_code=500,
            detail="Failed to process query. Check server logs."
        )


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):

    if not is_index_ready():
        raise HTTPException(
            status_code=503,
            detail="Qdrant vector index is not ready."
        )

    brief, question = extract_brief_modifier(request.question)
    if brief and not question:
        raise HTTPException(
            status_code=400,
            detail="Please include a question after /brief."
        )

    # Reuse existing ID or generate one for a new conversation
    conversation_id = str(
        request.conversation_id or uuid4()
    )

    def event_stream():

        # Send conversation ID immediately, before generating tokens
        payload = json.dumps({
            "type": "conversation",
            "conversation_id": conversation_id,
        })
        yield f"data: {payload}\n\n"

        try:
            with conversation_lock(conversation_id):
                memory = get_memory(conversation_id)
                prepared = prepare_turn(
                    conversation_id=conversation_id,
                    message=question,
                    model_name=request.model,
                    memory=memory,
                    brief=brief,
                )

                if prepared.needs_clarification:
                    clarification_event = {
                        "type": "clarification",
                        "questions": list(prepared.questions),
                        "message": prepared.message or "",
                    }
                    yield (
                        "data: "
                        f"{json.dumps(clarification_event, ensure_ascii=False)}"
                        "\n\n"
                    )
                    yield (
                        "data: "
                        f"{json.dumps({'type': 'token', 'text': prepared.message or ''}, ensure_ascii=False)}"
                        "\n\n"
                    )
                    yield (
                        "data: "
                        f"{json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}"
                        "\n\n"
                    )
                else:
                    for event in search_legal_docs_stream(
                        conversation_id=conversation_id,
                        question=question,
                        model_name=request.model,
                        memory=memory,
                        case_context=prepared.case_context,
                        answer_guidance=prepared.answer_guidance,
                        brief=prepared.brief,
                    ):
                        yield (
                            "data: "
                            f"{json.dumps(event, ensure_ascii=False)}\n\n"
                        )

                    delete_clarification_state(conversation_id)

            yield 'data: {"type":"done"}\n\n'
        except Exception:
            logger.exception("Failed to stream legal query")
            error = {
                "type": "error",
                "message": "Failed to process query. Check server logs."
            }
            yield f"data: {json.dumps(error)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/conversations/{conversation_id}/messages")
async def get_conversation_history(conversation_id: str):

    memory = get_memory(conversation_id)

    exists = await memory.sql_store.count_messages(
        conversation_id, status=None
    ) > 0

    if not exists:
        raise HTTPException(
            status_code=404,
            detail=f"No conversation found with ID: {conversation_id}"
        )

    history = await memory.aget_all()

    messages = []

    for message in history:

        role = message.role.value

        # Only return messages visible in the chat UI
        if role not in ["user", "assistant"]:
            continue

        messages.append({
            "role": role,
            "content": message.content or ""
        })

    return {
        "conversation_id": conversation_id,
        "messages": messages
    }