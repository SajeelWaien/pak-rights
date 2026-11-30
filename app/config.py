import os
import time
from dotenv import load_dotenv

from openai import APIConnectionError, APIStatusError, APITimeoutError

from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai_like import (
    OpenAILikeEmbedding
)

from llama_index.llms.openai_like import OpenAILike

load_dotenv()

API_KEY = os.getenv("P9_API_KEY")  # Load from .env or environment; keep None if not set
LLAMA_PARSE_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")
DEFAULT_EMBEDDING_MAX_REQUEST_TOKENS = 24_000

try:
    EMBEDDING_MAX_REQUEST_TOKENS = int(os.getenv(
        "EMBEDDING_MAX_REQUEST_TOKENS",
        str(DEFAULT_EMBEDDING_MAX_REQUEST_TOKENS),
    ))
except ValueError as error:
    raise ValueError(
        "EMBEDDING_MAX_REQUEST_TOKENS must be a positive integer."
    ) from error

if EMBEDDING_MAX_REQUEST_TOKENS <= 0:
    raise ValueError("EMBEDDING_MAX_REQUEST_TOKENS must be a positive integer.")

BASE_URL = "https://sovereign.paranine.com/v1"

EMBEDDING_MODEL = "paranine/qwen3-embedding"

CHAT_MODELS = {
    "paranine/gpt-oss-120b(high)": 128000,
    "paranine/qwen-3.8-27b": 32768,
}


class TokenLimitedOpenAILikeEmbedding(OpenAILikeEmbedding):
    max_request_tokens: int = DEFAULT_EMBEDDING_MAX_REQUEST_TOKENS

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        splitter = None
        request_texts: list[str] = []
        request_metadata: list[tuple[int, int]] = []
        request_tokens = 0
        embeddings_by_text: list[list[tuple[list[float], int]]] = [
            [] for _ in texts
        ]

        def flush_request() -> None:
            nonlocal request_texts, request_metadata, request_tokens
            if not request_texts:
                return

            def request_embeddings(texts: list[str]) -> list[list[float]]:
                max_attempts = 6
                for attempt in range(1, max_attempts + 1):
                    try:
                        return super(
                            TokenLimitedOpenAILikeEmbedding, self
                        )._get_text_embeddings(texts)
                    except (APIConnectionError, APITimeoutError) as error:
                        retryable = True
                        status_code = None
                        last_error = error
                    except APIStatusError as error:
                        retryable = error.status_code in {429, 502, 503, 504}
                        status_code = error.status_code
                        last_error = error

                    if not retryable:
                        raise last_error

                    if status_code in {502, 503, 504} and len(texts) > 1:
                        split_index = (len(texts) + 1) // 2
                        print(
                            f"Embedding batch retry: provider {status_code}; "
                            f"splitting {len(texts)} inputs",
                            flush=True,
                        )
                        left = request_embeddings(texts[:split_index])
                        right = request_embeddings(texts[split_index:])
                        return left + right

                    if attempt == max_attempts:
                        raise last_error

                    delay = min(2 ** attempt, 30)
                    print(
                        f"Embedding batch retry {attempt}/{max_attempts - 1}; "
                        f"waiting {delay}s",
                        flush=True,
                    )
                    time.sleep(delay)

                raise RuntimeError("Embedding retry loop exited unexpectedly")

            embeddings = request_embeddings(request_texts)
            if len(embeddings) != len(request_metadata):
                raise RuntimeError(
                    "Embedding response count did not match request count."
                )

            for (text_index, token_count), embedding in zip(
                request_metadata,
                embeddings,
            ):
                embeddings_by_text[text_index].append(
                    (embedding, max(token_count, 1))
                )

            request_texts = []
            request_metadata = []
            request_tokens = 0

        for text_index, text in enumerate(texts):
            token_count = len(Settings.tokenizer(text))
            if token_count > self.max_request_tokens:
                if splitter is None:
                    splitter = SentenceSplitter(
                        chunk_size=self.max_request_tokens,
                        chunk_overlap=0,
                    )
                parts = splitter.split_text(text)
            else:
                parts = [text]
            if not parts:
                parts = [text]

            if len(parts) > 1:
                print(
                    f"Embedding request guard: split {token_count}-token "
                    f"input into {len(parts)} parts",
                    flush=True,
                )

            for part in parts:
                part_tokens = len(Settings.tokenizer(part))
                if part_tokens > self.max_request_tokens:
                    raise ValueError(
                        "Embedding input still exceeds "
                        "EMBEDDING_MAX_REQUEST_TOKENS after splitting "
                        f"({part_tokens} > {self.max_request_tokens})."
                    )

                if request_texts and (
                    len(request_texts) >= self.embed_batch_size
                    or request_tokens + part_tokens > self.max_request_tokens
                ):
                    flush_request()

                request_texts.append(part)
                request_metadata.append((text_index, part_tokens))
                request_tokens += part_tokens

        flush_request()

        combined_embeddings = []
        for parts in embeddings_by_text:
            total_tokens = sum(token_count for _, token_count in parts)
            dimensions = len(parts[0][0])
            combined_embeddings.append([
                sum(
                    embedding[index] * token_count
                    for embedding, token_count in parts
                )
                / total_tokens
                for index in range(dimensions)
            ])

        return combined_embeddings


def get_embedding_model():

    return TokenLimitedOpenAILikeEmbedding(
        model_name=EMBEDDING_MODEL,
        api_base=BASE_URL,
        api_key=API_KEY,
        embed_batch_size=5,
        max_request_tokens=EMBEDDING_MAX_REQUEST_TOKENS,
    )


def get_llm(
    model_name="paranine/gpt-oss-120b(high)",
    *,
    temperature=0.1,
    max_tokens=None,
):

    context_window = CHAT_MODELS[model_name]

    return OpenAILike(
        model=model_name,
        api_base=BASE_URL,
        api_key=API_KEY,
        is_chat_model=True,
        context_window=context_window,
        temperature=temperature,
        max_tokens=max_tokens,
    )