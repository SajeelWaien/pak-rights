import logging
import os
import uuid
from functools import lru_cache

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException
from qdrant_client.http.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    PayloadSchemaType,
    VectorParams,
)


load_dotenv()

logger = logging.getLogger(__name__)
QDRANT_URL = os.getenv("PAK_RIGHTS_QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv(
    "PAK_RIGHTS_QDRANT_COLLECTION",
    "pak_rights",
)

try:
    QDRANT_VECTOR_SIZE = int(os.getenv("PAK_RIGHTS_VECTOR_SIZE", "4096"))
except ValueError as error:
    raise ValueError("PAK_RIGHTS_VECTOR_SIZE must be a positive integer.") from error

if QDRANT_VECTOR_SIZE <= 0:
    raise ValueError("PAK_RIGHTS_VECTOR_SIZE must be a positive integer.")

NODE_ID_NAMESPACE = uuid.UUID("57e3d4d1-b14f-48f8-8af8-4e642e51704a")


@lru_cache(maxsize=1)
def create_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def qdrant_node_id(node_id: str) -> str:
    return str(uuid.uuid5(NODE_ID_NAMESPACE, node_id))


def prepare_node_for_qdrant(
    node: BaseNode,
    original_node_id: str | None = None,
) -> None:
    original_node_id = original_node_id or node.node_id
    node.id_ = qdrant_node_id(original_node_id)
    node.metadata["original_node_id"] = original_node_id
    for key in ("excluded_embed_metadata_keys", "excluded_llm_metadata_keys"):
        excluded_keys = getattr(node, key)
        if "original_node_id" not in excluded_keys:
            excluded_keys.append("original_node_id")


def create_qdrant_vector_store(
    client: QdrantClient,
    *,
    vector_size: int = QDRANT_VECTOR_SIZE,
    collection_name: str = QDRANT_COLLECTION,
) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        dense_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
            on_disk=True,
        ),
        payload_indexes=[{
            "field_name": "source_path",
            "field_schema": PayloadSchemaType.KEYWORD,
        }],
    )


def active_collection_name(client: QdrantClient) -> str | None:
    for alias in client.get_aliases().aliases:
        if alias.alias_name == QDRANT_COLLECTION:
            return alias.collection_name
    return None


def promote_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
) -> None:
    previous_collection = active_collection_name(client)
    if previous_collection is None and client.collection_exists(QDRANT_COLLECTION):
        raise ValueError(
            f"Qdrant name {QDRANT_COLLECTION!r} is already a collection, not an "
            "alias. Refusing to replace it during cutover."
        )

    operations = []
    if previous_collection is not None:
        operations.append(
            DeleteAliasOperation(
                delete_alias=DeleteAlias(alias_name=QDRANT_COLLECTION)
            )
        )
    operations.append(
        CreateAliasOperation(
            create_alias=CreateAlias(
                collection_name=collection_name,
                alias_name=QDRANT_COLLECTION,
            )
        )
    )
    if not client.update_collection_aliases(operations):
        raise RuntimeError(f"Failed to promote Qdrant collection {collection_name!r}.")

    if previous_collection is not None and previous_collection != collection_name:
        try:
            client.delete_collection(previous_collection)
        except (ApiException, ResponseHandlingException):
            logger.exception(
                "Qdrant alias switched, but old collection %r could not be removed",
                previous_collection,
            )


def delete_active_qdrant_collection(client: QdrantClient) -> None:
    active_collection = active_collection_name(client)
    if active_collection is not None:
        client.update_collection_aliases([
            DeleteAliasOperation(
                delete_alias=DeleteAlias(alias_name=QDRANT_COLLECTION)
            )
        ])
        client.delete_collection(active_collection)
    elif client.collection_exists(QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)


def load_qdrant_index(
    embed_model=None,
    *,
    client: QdrantClient | None = None,
) -> VectorStoreIndex | None:
    client = client or create_qdrant_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        return None

    vector_store = create_qdrant_vector_store(client)
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )
