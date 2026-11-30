import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llama_index.core import MockEmbedding, Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import Document, TextNode
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from app import ingestion
from app.vector_store import (
    QDRANT_COLLECTION,
    active_collection_name,
    create_qdrant_vector_store,
    load_qdrant_index,
    prepare_node_for_qdrant,
    promote_qdrant_collection,
)


class QdrantVectorStoreTest(unittest.TestCase):
    def test_index_reloads_and_incrementally_replaces_source_nodes(self):
        client = QdrantClient(":memory:")
        embed_model = MockEmbedding(embed_dim=3)

        try:
            first_node = TextNode(
                id_="first-generated-id",
                text="first legal text",
                metadata={"source_path": "law.pdf"},
            )
            prepare_node_for_qdrant(first_node)
            initial_index = VectorStoreIndex(
                [first_node],
                storage_context=StorageContext.from_defaults(
                    vector_store=create_qdrant_vector_store(
                        client,
                        vector_size=3,
                    )
                ),
                embed_model=embed_model,
                show_progress=False,
            )
            self.assertEqual(
                client.count(QDRANT_COLLECTION, exact=True).count,
                1,
            )

            index = load_qdrant_index(embed_model, client=client)
            self.assertIsNotNone(index)
            ingestion._delete_source_vectors(client, {"law.pdf"})

            replacement = TextNode(
                id_="replacement-generated-id",
                text="updated legal text",
                metadata={"source_path": "law.pdf"},
            )
            prepare_node_for_qdrant(replacement)
            index.insert_nodes([replacement], show_progress=False)

            self.assertEqual(
                client.count(QDRANT_COLLECTION, exact=True).count,
                1,
            )
            retrieved = index.as_retriever(similarity_top_k=1).retrieve(
                "updated legal text"
            )
            self.assertEqual(retrieved[0].node.text, "updated legal text")
            self.assertEqual(
                retrieved[0].node.metadata["source_path"],
                "law.pdf",
            )
            self.assertIsNotNone(initial_index)
        finally:
            client.close()

    def test_full_rebuild_promotes_staged_collection_after_indexing(self):
        client = QdrantClient(":memory:")
        previous_embed_model = Settings.__dict__["_embed_model"]
        embed_model = MockEmbedding(embed_dim=4096)

        try:
            old_node = TextNode(id_="old-id", text="old text")
            prepare_node_for_qdrant(old_node)
            VectorStoreIndex(
                [old_node],
                storage_context=StorageContext.from_defaults(
                    vector_store=create_qdrant_vector_store(
                        client,
                        vector_size=4096,
                        collection_name="pak_rights_previous",
                    )
                ),
                embed_model=embed_model,
                show_progress=False,
            )
            promote_qdrant_collection(client, "pak_rights_previous")

            with tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                data_dir = root / "data"
                pdf_path = data_dir / "law.pdf"
                pdf_path.parent.mkdir(parents=True)
                pdf_path.write_bytes(b"law")
                source_path = ingestion._source_path(pdf_path)
                new_node = TextNode(
                    id_="new-id",
                    text="new law text",
                    metadata={"source_path": source_path},
                )
                document = Document(
                    text="new law text",
                    metadata={"source_path": source_path},
                )
                storage_dir = root / "storage" / "vector_index"

                with (
                    patch.object(ingestion, "DATA_DIR", data_dir),
                    patch.object(ingestion, "STORAGE_DIR", storage_dir),
                    patch.object(ingestion, "create_qdrant_client", return_value=client),
                    patch.object(ingestion, "get_embedding_model", return_value=embed_model),
                    patch.object(ingestion, "load_pdfs", return_value=[document]),
                    patch.object(ingestion, "_build_nodes", return_value=[new_node]),
                ):
                    index = ingestion.ingest_documents(full_rebuild=True)

                active_collection = active_collection_name(client)
                self.assertIsNotNone(active_collection)
                self.assertNotEqual(active_collection, "pak_rights_previous")
                self.assertFalse(client.collection_exists("pak_rights_previous"))
                self.assertEqual(
                    client.count(QDRANT_COLLECTION, exact=True).count,
                    1,
                )
                retrieved = index.as_retriever(similarity_top_k=1).retrieve(
                    "new law text"
                )
                self.assertEqual(retrieved[0].node.text, "new law text")
                self.assertTrue(
                    (storage_dir.parent / ingestion.INGESTION_MANIFEST_NAME).exists()
                )
        finally:
            Settings._embed_model = previous_embed_model
            client.close()

    def test_reset_removes_active_alias_and_its_collection(self):
        client = QdrantClient(":memory:")
        collection_name = "pak_rights_reset_test"

        try:
            client.create_collection(
                collection_name,
                vectors_config=VectorParams(size=3, distance=Distance.COSINE),
            )
            promote_qdrant_collection(client, collection_name)
            self.assertEqual(active_collection_name(client), collection_name)

            with patch.object(ingestion, "create_qdrant_client", return_value=client):
                ingestion.reset_index()

            self.assertFalse(client.collection_exists(QDRANT_COLLECTION))
            self.assertFalse(client.collection_exists(collection_name))
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
