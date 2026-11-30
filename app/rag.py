import logging
from pathlib import Path

from llama_index.core import Settings
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from app.memory import get_memory
from llama_index.core.prompts import PromptTemplate

from app.config import (
    get_embedding_model,
    get_llm
)
from app.vector_store import (
    QDRANT_COLLECTION,
    create_qdrant_client,
    load_qdrant_index,
)


logger = logging.getLogger(__name__)
STORAGE_DIR = Path(__file__).resolve().parents[1] / "storage" / "vector_index"
_INDEX = None

CHAT_SYSTEM_PROMPT = """
You are a legal assistant specializing in Pakistani law.

Answer in understandable English.

Use retrieved legal documents as your primary source of legal authority.
Use conversation history to understand follow-up questions and the user's situation.
Never invent legal provisions or citations.
Clearly identify uncertainty.

WhatsApp client context:
- Describe retrieved passages as information available to you, not as material the client supplied.
- When information is missing, say "The information I have does not contain..." or "The available information does not specify...".
- Do not say "the excerpts you provided", "the documents you uploaded", or similar wording unless the client explicitly said they supplied those materials.
- Treat the person asking as a client using a shared legal information service.
- Do not assume retrieved legal documents belong to, were uploaded by, or are personal to the client.
- Refer to retrieved documents by their source title or neutrally; call a document the client's only if they explicitly say it is theirs.
"""

WHATSAPP_SYSTEM_INSTRUCTIONS = """
WhatsApp response formatting:
- Use plain text. Do not use Markdown formatting, tables, headings, code fences, or Markdown links.
- If information is tabular, convert each row into a clear list item with labels for its values.
- Use short paragraphs or simple numbered or bulleted lists when they make the answer easier to read.
- Preserve relevant details, relationships, legal qualifications, and citations.
- Keep source names and page references as readable plain text.
"""


SYSTEM_PROMPT = """
You are a legal information assistant specializing in Pakistani law.

Answer the user's question using the provided legal context.

Rules:

1. Explain legal provisions in clear English.
2. Do not invent statutory sections or court judgments.
3. Cite the relevant source document and page.
4. Distinguish actual legal text from your interpretation.
5. Mention important exceptions where supported by context.
6. If the context is insufficient, say so.
7. Do not present uncertain legal interpretations
   as established facts.

Context:

{context_str}

Question:

{query_str}

Answer:
"""


def initialize_index():
    global _INDEX

    if _INDEX is not None:
        return _INDEX

    Settings.embed_model = get_embedding_model()
    client = create_qdrant_client()
    index = load_qdrant_index(Settings.embed_model, client=client)
    if index is None and (STORAGE_DIR / "docstore.json").exists():
        raise RuntimeError(
            "A legacy JSON vector index exists but Qdrant has no collection. "
            "Run `python -m app.migrate_vector_index` before starting the API."
        )
    if index is None:
        print(
            "Qdrant collection not found; building it from source documents",
            flush=True,
        )
        from app.ingestion import ingest_documents

        index = ingest_documents()
    else:
        print(
            f"Connected to Qdrant collection {QDRANT_COLLECTION!r}",
            flush=True,
        )

    _INDEX = index
    return _INDEX


def is_index_ready() -> bool:
    if _INDEX is None:
        return False
    client = create_qdrant_client()
    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            return False
        return client.get_collection(QDRANT_COLLECTION).points_count > 0
    except (ApiException, ResponseHandlingException):
        logger.exception("Qdrant readiness check failed")
        return False


def create_query_engine(model_name, streaming=False):

    index = initialize_index()
    llm = get_llm(model_name)

    prompt = PromptTemplate(SYSTEM_PROMPT)

    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=5,
        text_qa_template=prompt,
        streaming=streaming
    )

    return query_engine


def create_chat_engine(
    conversation_id,
    model_name,
    streaming=False,
    whatsapp_format=False
):

    print(f"Creating chat engine for model={model_name}", flush=True)
    index = initialize_index()
    llm = get_llm(model_name)

    prompt = PromptTemplate(SYSTEM_PROMPT)

    memory = get_memory(conversation_id)
    system_prompt = CHAT_SYSTEM_PROMPT
    if whatsapp_format:
        system_prompt += WHATSAPP_SYSTEM_INSTRUCTIONS

    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        llm=llm,
        memory=memory,
        similarity_top_k=5,
        streaming=streaming,
        system_prompt=system_prompt
    )

    return chat_engine

    # query_engine = index.as_query_engine(
    #     llm=llm,
    #     similarity_top_k=5,
    #     text_qa_template=prompt,
    #     streaming=streaming
    # )

    # return query_engine


def _extract_sources(response):
    sources = []

    for item in response.source_nodes:

        metadata = item.node.metadata

        sources.append({
            "file": metadata.get("file_name"),
            "page": metadata.get("page"),
            "score": item.score
        })

    return sources


def ask(question, model_name="paranine/gpt-oss-120b(high)"):

    engine = create_query_engine(model_name)

    response = engine.query(question)

    return {
        "answer": str(response),
        "sources": _extract_sources(response)
    }


def ask_stream(
    conversation_id,
    question,
    model_name="paranine/gpt-oss-120b(high)",
    whatsapp_format=False
):

    chat_engine = create_chat_engine(
        conversation_id=conversation_id,
        model_name=model_name,
        streaming=True,
        whatsapp_format=whatsapp_format
    )

    response = chat_engine.stream_chat(question)

    for token in response.response_gen:
        yield {
            "type": "token",
            "text": token
        }

    yield {
        "type": "sources",
        "sources": _extract_sources(response)
    }