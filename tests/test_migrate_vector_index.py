import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from app import migrate_vector_index
from app.vector_store import (
    QDRANT_COLLECTION,
    create_qdrant_vector_store,
    qdrant_node_id,
)


class MigrateVectorIndexTest(unittest.TestCase):
    def _create_legacy_index(self, index_dir: Path) -> dict[str, list[float]]:
        index_dir.mkdir(parents=True)
        embeddings = {
            hashlib.sha256(b"first").hexdigest(): [0.1, 0.2, 0.3],
            hashlib.sha256(b"second").hexdigest(): [0.4, 0.5, 0.6],
        }
        with (index_dir / "default__vector_store.json").open(
            "w",
            encoding="utf-8",
        ) as vector_file:
            json.dump({"embedding_dict": embeddings}, vector_file)

        docstore = {"docstore/data": {}}
        for node_id, text in zip(embeddings, ("first law text", "second law text")):
            node = TextNode(
                id_=node_id,
                text=text,
                metadata={
                    "file_name": f"{text.split()[0]}.pdf",
                    "source_path": f"{text.split()[0]}.pdf",
                    "page": 1,
                },
            )
            docstore["docstore/data"][node_id] = {
                "__type__": "1",
                "__data__": node.to_dict(),
            }
        with (index_dir / "docstore.json").open("w", encoding="utf-8") as file:
            json.dump(docstore, file)
        with (index_dir / "ingestion_manifest.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump({"version": 1, "sources": {"first.pdf": "fingerprint"}}, file)
        return embeddings

    def test_streams_embeddings_and_node_payloads_without_rewriting_legacy_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_dir = Path(temporary_directory) / "vector_index"
            embeddings = self._create_legacy_index(index_dir)
            original_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in index_dir.iterdir()
            }
            client = QdrantClient(":memory:")

            try:
                with patch.object(migrate_vector_index, "QDRANT_VECTOR_SIZE", 3):
                    imported = migrate_vector_index.migrate_legacy_index(
                        index_dir,
                        client=client,
                        batch_size=1,
                    )

                self.assertEqual(imported, len(embeddings))
                self.assertEqual(
                    client.count(QDRANT_COLLECTION, exact=True).count,
                    len(embeddings),
                )
                self.assertEqual(
                    {
                        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in index_dir.iterdir()
                    },
                    original_hashes,
                )
                self.assertTrue((index_dir.parent / "ingestion_manifest.json").exists())

                for original_id, expected_text in zip(
                    embeddings,
                    ("first law text", "second law text"),
                ):
                    point = client.retrieve(
                        QDRANT_COLLECTION,
                        ids=[qdrant_node_id(original_id)],
                        with_payload=True,
                        with_vectors=False,
                    )[0]
                    node = metadata_dict_to_node(point.payload)
                    self.assertEqual(node.text, expected_text)
                    self.assertEqual(node.metadata["original_node_id"], original_id)
                    self.assertEqual(node.metadata["source_path"], f"{expected_text.split()[0]}.pdf")

                first_id = next(iter(embeddings))
                query_result = create_qdrant_vector_store(
                    client,
                    vector_size=3,
                ).query(
                    VectorStoreQuery(
                        query_embedding=embeddings[first_id],
                        similarity_top_k=1,
                    )
                )
                self.assertEqual(query_result.nodes[0].text, "first law text")
            finally:
                client.close()

    def test_nonempty_collection_requires_explicit_resume(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_dir = Path(temporary_directory) / "vector_index"
            self._create_legacy_index(index_dir)
            client = QdrantClient(":memory:")

            try:
                client.create_collection(
                    migrate_vector_index.MIGRATION_COLLECTION,
                    vectors_config=VectorParams(
                        size=3,
                        distance=Distance.COSINE,
                    ),
                )
                client.upsert(
                    migrate_vector_index.MIGRATION_COLLECTION,
                    points=[
                        PointStruct(
                            id="00000000-0000-0000-0000-000000000001",
                            vector=[0.0, 0.0, 0.0],
                            payload={},
                        )
                    ],
                )
                with patch.object(migrate_vector_index, "QDRANT_VECTOR_SIZE", 3):
                    with self.assertRaisesRegex(ValueError, "Use --resume"):
                        migrate_vector_index.migrate_legacy_index(
                            index_dir,
                            client=client,
                        )
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
