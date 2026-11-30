import argparse
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ijson
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from qdrant_client import QdrantClient
from app.vector_store import (
    QDRANT_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
    active_collection_name,
    create_qdrant_vector_store,
    prepare_node_for_qdrant,
    promote_qdrant_collection,
    qdrant_node_id,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "storage" / "vector_index"
SOURCE_MANIFEST_NAME = "ingestion_manifest.json"
IMPORT_BATCH_SIZE = 64
SQLITE_COMMIT_BATCH_SIZE = 1000
MIGRATION_COLLECTION = f"{QDRANT_COLLECTION}__migration"


def _stage_docstore(docstore_path: Path, database_path: Path) -> int:
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            "CREATE TABLE nodes (node_id TEXT PRIMARY KEY, node_json TEXT NOT NULL)"
        )
        count = 0
        with docstore_path.open("rb") as docstore_file:
            for node_id, wrapped_node in ijson.kvitems(
                docstore_file,
                "docstore/data",
            ):
                node_data = wrapped_node.get("__data__")
                if not isinstance(node_data, dict) or not isinstance(
                    node_data.get("text"),
                    str,
                ):
                    raise ValueError(
                        f"Invalid or unsupported docstore node: {node_id}"
                    )
                connection.execute(
                    "INSERT INTO nodes (node_id, node_json) VALUES (?, ?)",
                    (
                        node_id,
                        json.dumps(node_data, ensure_ascii=False),
                    ),
                )
                count += 1
                if count % SQLITE_COMMIT_BATCH_SIZE == 0:
                    connection.commit()
                    print(
                        f"Migration checkpoint: staged {count} docstore nodes",
                        flush=True,
                    )
        connection.commit()
        return count
    finally:
        connection.close()


def _embedding_records(path: Path) -> Iterator[tuple[str, list[float]]]:
    with path.open("rb") as vector_file:
        yield from ijson.kvitems(vector_file, "embedding_dict")


def _read_source_manifest(index_dir: Path) -> dict[str, Any] | None:
    manifest_path = index_dir / SOURCE_MANIFEST_NAME
    if not manifest_path.exists():
        return None

    with manifest_path.open("r", encoding="utf-8") as source_file:
        manifest = json.load(source_file)
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("sources"),
        dict,
    ):
        raise ValueError(f"Invalid source manifest: {manifest_path}")
    sources = manifest["sources"]
    if any(
        not isinstance(source_key, str)
        or fingerprint is not None
        and not isinstance(fingerprint, str)
        for source_key, fingerprint in sources.items()
    ):
        raise ValueError(f"Invalid source entry in manifest: {manifest_path}")
    return manifest


def _copy_source_manifest(
    index_dir: Path,
    manifest: dict[str, Any] | None,
) -> None:
    if manifest is None:
        return

    destination = index_dir.parent / SOURCE_MANIFEST_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8") as destination_file:
            json.dump(manifest, destination_file, ensure_ascii=False, indent=2)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def migrate_legacy_index(
    index_dir: Path = DEFAULT_INDEX_DIR,
    *,
    client: QdrantClient,
    batch_size: int = IMPORT_BATCH_SIZE,
    resume: bool = False,
) -> int:
    vector_path = index_dir / "default__vector_store.json"
    docstore_path = index_dir / "docstore.json"
    for path in (vector_path, docstore_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required legacy index file not found: {path}")
    if batch_size <= 0:
        raise ValueError("Migration batch size must be a positive integer.")
    source_manifest = _read_source_manifest(index_dir)

    print("Migration checkpoint: staging docstore to disk", flush=True)
    with tempfile.TemporaryDirectory(
        prefix="pak-rights-qdrant-migration-",
    ) as temporary_directory:
        database_path = Path(temporary_directory) / "nodes.sqlite3"
        docstore_count = _stage_docstore(docstore_path, database_path)
        if docstore_count == 0:
            raise ValueError("Legacy docstore contains no nodes.")

        vector_records = iter(_embedding_records(vector_path))
        try:
            first_node_id, first_embedding = next(vector_records)
        except StopIteration as error:
            raise ValueError("Legacy vector store contains no embeddings.") from error

        vector_dimensions = len(first_embedding)
        if vector_dimensions != QDRANT_VECTOR_SIZE:
            raise ValueError(
                f"Legacy vectors have {vector_dimensions} dimensions, but "
                f"PAK_RIGHTS_VECTOR_SIZE is {QDRANT_VECTOR_SIZE}."
            )

        if active_collection_name(client) is not None:
            raise ValueError(
                f"Qdrant alias {QDRANT_COLLECTION!r} is already active. "
                "The legacy migration must only be run once."
            )
        if client.collection_exists(QDRANT_COLLECTION):
            raise ValueError(
                f"Qdrant collection {QDRANT_COLLECTION!r} already exists. "
                "Rename or remove it before running the migration."
            )

        collection_exists = client.collection_exists(MIGRATION_COLLECTION)
        if collection_exists:
            collection = client.get_collection(MIGRATION_COLLECTION)
            configured_vectors = collection.config.params.vectors
            existing_dimensions = getattr(configured_vectors, "size", None)
            if existing_dimensions != vector_dimensions:
                raise ValueError(
                    f"Qdrant collection {MIGRATION_COLLECTION!r} has "
                    f"{existing_dimensions} dimensions; expected {vector_dimensions}."
                )
            point_count = client.count(
                collection_name=MIGRATION_COLLECTION,
                exact=True,
            ).count
            if point_count and not resume:
                raise ValueError(
                    f"Qdrant collection {MIGRATION_COLLECTION!r} is not empty. "
                    "Use --resume only to continue an interrupted migration."
                )
        elif resume:
            raise ValueError(
                f"Cannot resume: Qdrant collection {MIGRATION_COLLECTION!r} "
                "does not exist."
            )

        vector_store = create_qdrant_vector_store(
            client,
            vector_size=vector_dimensions,
            collection_name=MIGRATION_COLLECTION,
        )
        connection = sqlite3.connect(database_path)
        vectors_imported = 0
        batch: list[TextNode] = []
        try:
            for node_id, embedding in _chain_first(
                (first_node_id, first_embedding),
                vector_records,
            ):
                if len(embedding) != vector_dimensions:
                    raise ValueError(
                        f"Vector {node_id} has {len(embedding)} dimensions; "
                        f"expected {vector_dimensions}."
                    )
                row = connection.execute(
                    "SELECT node_json FROM nodes WHERE node_id = ?",
                    (node_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(
                        f"Vector {node_id} has no matching docstore node."
                    )
                node = TextNode.from_dict(json.loads(row[0]))
                prepare_node_for_qdrant(node, node_id)
                node.embedding = embedding
                batch.append(node)
                if len(batch) >= batch_size:
                    vector_store.add(batch)
                    vectors_imported += len(batch)
                    batch.clear()
                    print(
                        f"Migration checkpoint: imported {vectors_imported} vectors",
                        flush=True,
                    )

            if batch:
                vector_store.add(batch)
                vectors_imported += len(batch)
                batch.clear()
        finally:
            connection.close()

        if vectors_imported != docstore_count:
            raise ValueError(
                f"Legacy vector/docstore counts differ: {vectors_imported} "
                f"vectors and {docstore_count} nodes."
            )

        final_count = client.count(
            collection_name=MIGRATION_COLLECTION,
            exact=True,
        ).count
        if final_count != vectors_imported:
            raise RuntimeError(
                f"Qdrant validation failed: expected {vectors_imported} points, "
                f"found {final_count}."
            )

        sample_point = client.retrieve(
            collection_name=MIGRATION_COLLECTION,
            ids=[qdrant_node_id(first_node_id)],
            with_payload=True,
            with_vectors=False,
        )
        if not sample_point:
            raise RuntimeError("Qdrant validation failed: sample point is missing.")
        sample_node = metadata_dict_to_node(sample_point[0].payload)
        if sample_node.metadata.get("original_node_id") != first_node_id:
            raise RuntimeError(
                "Qdrant validation failed: sample node metadata did not round-trip."
            )

        promote_qdrant_collection(client, MIGRATION_COLLECTION)

    _copy_source_manifest(index_dir, source_manifest)
    print(
        f"Migration complete: {vectors_imported} points imported and validated. "
        "The legacy index was left unchanged.",
        flush=True,
    )
    return vectors_imported


def _chain_first(
    first: tuple[str, list[float]],
    records: Iterator[tuple[str, list[float]]],
) -> Iterator[tuple[str, list[float]]]:
    yield first
    yield from records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stream a LlamaIndex JSON vector index into Qdrant."
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing the existing LlamaIndex JSON files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=IMPORT_BATCH_SIZE,
        help="Maximum number of nodes held for each Qdrant upsert.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted import into the existing collection.",
    )
    args = parser.parse_args(argv)

    client = QdrantClient(url=QDRANT_URL)
    try:
        migrate_legacy_index(
            args.index_dir,
            client=client,
            batch_size=args.batch_size,
            resume=args.resume,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
