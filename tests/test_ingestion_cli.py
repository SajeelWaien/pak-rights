import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llama_index.core.schema import Document, TextNode

from app import ingestion


class FakeClient:
    def __init__(self, collection_exists=True):
        self.has_collection = collection_exists
        self.deleted_collections = []

    def collection_exists(self, collection_name):
        return self.has_collection

    def get_aliases(self):
        return SimpleNamespace(aliases=[])

    def delete_collection(self, collection_name):
        self.deleted_collections.append(collection_name)
        self.has_collection = False


class FakeIndex:
    def __init__(self, nodes):
        self.docstore = SimpleNamespace(
            docs={node.id_: node for node in nodes}
        )
        self.inserted_nodes = []

    def insert_nodes(self, nodes, **kwargs):
        self.inserted_nodes.extend(nodes)
        for node in nodes:
            self.docstore.docs[node.id_] = node


def fake_node(node_id, source_path):
    return TextNode(
        id_=node_id,
        text="test legal text",
        metadata={"source_path": source_path},
    )


class IngestionCliTest(unittest.TestCase):
    def test_validator_expands_folder_recursively(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "nested"
            nested.mkdir()
            (root / "first.PDF").write_bytes(b"one")
            (nested / "second.pdf").write_bytes(b"two")

            paths = ingestion._validate_pdf_paths([root])

            self.assertEqual(len(paths), 2)
            self.assertEqual({path.name for path in paths}, {"first.PDF", "second.pdf"})

    def test_cli_selects_incremental_rebuild_and_reset_modes(self):
        with patch.object(ingestion, "ingest_documents") as ingest:
            ingestion.main(["--incremental", "new.pdf"])
            ingest.assert_called_once_with([Path("new.pdf")])

        with patch.object(ingestion, "ingest_documents") as ingest:
            ingestion.main(["--full-rebuild"])
            ingest.assert_called_once_with(full_rebuild=True)

        with patch.object(ingestion, "reset_index") as reset:
            ingestion.main(["--reset"])
            reset.assert_called_once_with()

    def test_reset_removes_qdrant_collection_but_keeps_legacy_index_and_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            index_dir = root / "storage" / "vector_index"
            index_dir.mkdir(parents=True)
            (index_dir / "docstore.json").touch()
            manifest = index_dir.parent / "ingestion_manifest.json"
            manifest.touch()
            source_pdf = root / "data" / "law.pdf"
            source_pdf.parent.mkdir()
            source_pdf.touch()
            client = FakeClient()

            with (
                patch.object(ingestion, "STORAGE_DIR", index_dir),
                patch.object(
                    ingestion,
                    "create_qdrant_client",
                    return_value=client,
                ),
            ):
                ingestion.reset_index()

            self.assertEqual(client.deleted_collections, [ingestion.QDRANT_COLLECTION])
            self.assertTrue(index_dir.exists())
            self.assertFalse(manifest.exists())
            self.assertTrue(source_pdf.exists())

    def test_incremental_ingestion_replaces_changed_and_adds_new_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            changed_pdf = root / "changed.pdf"
            new_pdf = root / "new.pdf"
            changed_pdf.write_bytes(b"updated content")
            new_pdf.write_bytes(b"new content")

            changed_source = ingestion._source_path(changed_pdf)
            new_source = ingestion._source_path(new_pdf)
            other_source = "other.pdf"
            old_nodes = [
                fake_node("old-changed", changed_source),
                fake_node("unrelated", other_source),
            ]
            index = FakeIndex(old_nodes)
            documents = [
                SimpleNamespace(metadata={"source_path": changed_source}),
                SimpleNamespace(metadata={"source_path": new_source}),
            ]
            new_nodes = [
                fake_node("replacement", changed_source),
                fake_node("added", new_source),
            ]
            existing_fingerprints = {
                changed_source: "old-fingerprint",
                other_source: "other-fingerprint",
            }
            client = FakeClient()
            source_delete = patch.object(
                ingestion,
                "_delete_source_vectors",
            )
            persist = patch.object(ingestion, "_persist_source_fingerprints")

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
                ),
                patch.object(
                    ingestion,
                    "create_qdrant_client",
                    return_value=client,
                ),
                patch.object(ingestion, "get_embedding_model", return_value=object()),
                patch.object(ingestion, "_load_existing_index", return_value=index),
                patch.object(
                    ingestion,
                    "_load_source_fingerprints",
                    return_value=existing_fingerprints.copy(),
                ),
                patch.object(ingestion, "load_pdfs", return_value=documents),
                patch.object(ingestion, "_build_nodes", return_value=new_nodes),
                source_delete as source_delete_mock,
                persist as persist_mock,
            ):
                result = ingestion.ingest_documents([changed_pdf, new_pdf])

            self.assertIs(result, index)
            source_delete_mock.assert_called_once_with(
                client,
                {changed_source, new_source},
            )
            self.assertIn("unrelated", index.docstore.docs)
            self.assertEqual(index.inserted_nodes, new_nodes)
            saved_fingerprints = persist_mock.call_args.args[0]
            self.assertEqual(
                saved_fingerprints[changed_source],
                ingestion._file_fingerprint(changed_pdf),
            )
            self.assertEqual(
                saved_fingerprints[new_source],
                ingestion._file_fingerprint(new_pdf),
            )

    def test_incremental_ingestion_skips_unparsed_pdfs_and_persists_updates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parsed_pdf = root / "parsed.pdf"
            sparse_pdf = root / "sparse.pdf"
            parsed_pdf.write_bytes(b"parsed content")
            sparse_pdf.write_bytes(b"sparse content")

            parsed_source = ingestion._source_path(parsed_pdf)
            sparse_source = ingestion._source_path(sparse_pdf)
            index = FakeIndex([])
            documents = [
                SimpleNamespace(metadata={"source_path": parsed_source}),
            ]
            new_nodes = [
                fake_node("parsed-node", parsed_source),
            ]
            client = FakeClient()

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
                ),
                patch.object(
                    ingestion,
                    "create_qdrant_client",
                    return_value=client,
                ),
                patch.object(ingestion, "get_embedding_model", return_value=object()),
                patch.object(ingestion, "_load_existing_index", return_value=index),
                patch.object(
                    ingestion,
                    "_load_source_fingerprints",
                    return_value={},
                ),
                patch.object(ingestion, "load_pdfs", return_value=documents),
                patch.object(ingestion, "_build_nodes", return_value=new_nodes),
                patch.object(
                    ingestion,
                    "_delete_source_vectors",
                ),
                patch.object(
                    ingestion,
                    "_persist_source_fingerprints",
                ) as persist,
            ):
                ingestion.ingest_documents([parsed_pdf, sparse_pdf])

            saved_fingerprints = persist.call_args.args[0]
            self.assertIn(parsed_source, saved_fingerprints)
            self.assertIn(sparse_source, saved_fingerprints)

    def test_unchanged_incremental_input_does_not_reparse_or_persist(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "same.pdf"
            pdf_path.write_bytes(b"unchanged content")
            source_path = ingestion._source_path(pdf_path)
            index = FakeIndex([])
            fingerprints = {
                source_path: ingestion._file_fingerprint(pdf_path),
            }
            client = FakeClient()

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
                ),
                patch.object(
                    ingestion,
                    "create_qdrant_client",
                    return_value=client,
                ),
                patch.object(ingestion, "get_embedding_model", return_value=object()),
                patch.object(ingestion, "_load_existing_index", return_value=index),
                patch.object(
                    ingestion,
                    "_load_source_fingerprints",
                    return_value=fingerprints,
                ),
                patch.object(ingestion, "load_pdfs") as load_pdfs,
                patch.object(
                    ingestion,
                    "_persist_source_fingerprints",
                ) as persist,
            ):
                result = ingestion.ingest_documents([pdf_path])

            self.assertIs(result, index)
            load_pdfs.assert_not_called()
            persist.assert_not_called()

    def test_incremental_ingestion_requires_an_existing_index(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "new.pdf"
            pdf_path.write_bytes(b"new content")

            with (
                patch.object(
                    ingestion,
                    "STORAGE_DIR",
                    Path(temporary_directory) / "missing-index",
                ),
                patch.object(
                    ingestion,
                    "create_qdrant_client",
                    return_value=FakeClient(collection_exists=False),
                ),
                patch.object(ingestion, "get_embedding_model") as get_embedding_model,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError,
                    "Run the legacy migration or --full-rebuild first",
                ):
                    ingestion.ingest_documents([pdf_path])

            get_embedding_model.assert_not_called()

if __name__ == "__main__":
    unittest.main()
