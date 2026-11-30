import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llama_index.core import (
    MockEmbedding,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.schema import Document, TextNode

from app import ingestion


class FakeIndex:
    def __init__(self, nodes):
        self.docstore = SimpleNamespace(
            docs={node.id_: node for node in nodes}
        )
        self.deleted_node_ids = []
        self.inserted_nodes = []

    def delete_nodes(self, node_ids, delete_from_docstore=False):
        self.deleted_node_ids.extend(node_ids)
        for node_id in node_ids:
            self.docstore.docs.pop(node_id, None)

    def insert_nodes(self, nodes, **kwargs):
        self.inserted_nodes.extend(nodes)
        for node in nodes:
            self.docstore.docs[node.id_] = node


def fake_node(node_id, source_path):
    return SimpleNamespace(
        id_=node_id,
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

    def test_reset_removes_index_but_leaves_source_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            index_dir = root / "storage" / "vector_index"
            index_dir.mkdir(parents=True)
            (index_dir / "docstore.json").touch()
            source_pdf = root / "data" / "law.pdf"
            source_pdf.parent.mkdir()
            source_pdf.touch()

            with patch.object(ingestion, "STORAGE_DIR", index_dir):
                ingestion.reset_index()

            self.assertFalse(index_dir.exists())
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

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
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
                patch.object(ingestion, "_persist_index") as persist,
            ):
                result = ingestion.ingest_documents([changed_pdf, new_pdf])

            self.assertIs(result, index)
            self.assertEqual(index.deleted_node_ids, ["old-changed"])
            self.assertIn("unrelated", index.docstore.docs)
            self.assertEqual(index.inserted_nodes, new_nodes)
            saved_fingerprints = persist.call_args.args[1]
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

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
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
                patch.object(ingestion, "_persist_index") as persist,
            ):
                ingestion.ingest_documents([parsed_pdf, sparse_pdf])

            saved_fingerprints = persist.call_args.args[1]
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

            with (
                patch.object(
                    ingestion,
                    "Settings",
                    SimpleNamespace(embed_model=None),
                ),
                patch.object(ingestion, "get_embedding_model", return_value=object()),
                patch.object(ingestion, "_load_existing_index", return_value=index),
                patch.object(
                    ingestion,
                    "_load_source_fingerprints",
                    return_value=fingerprints,
                ),
                patch.object(ingestion, "load_pdfs") as load_pdfs,
                patch.object(ingestion, "_persist_index") as persist,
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
                patch.object(ingestion, "get_embedding_model") as get_embedding_model,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError,
                    "Run --full-rebuild first",
                ):
                    ingestion.ingest_documents([pdf_path])

            get_embedding_model.assert_not_called()

    def test_incremental_replacement_persists_index_and_fingerprint(self):
        previous_embed_model = Settings.__dict__["_embed_model"]
        embed_model = MockEmbedding(embed_dim=4)
        Settings.embed_model = embed_model

        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                storage_dir = root / "vector_index"
                pdf_path = root / "updated.pdf"
                pdf_path.write_bytes(b"updated PDF content")
                source_path = ingestion._source_path(pdf_path)

                old_node = TextNode(
                    id_="old-node",
                    text="old legal text",
                    metadata={"source_path": source_path},
                )
                old_index = VectorStoreIndex([old_node], show_progress=False)
                old_index.storage_context.persist(persist_dir=str(storage_dir))
                (storage_dir / ingestion.INGESTION_MANIFEST_NAME).write_text(
                    json.dumps({
                        "version": 1,
                        "sources": {source_path: "old-fingerprint"},
                    }),
                    encoding="utf-8",
                )

                parsed_document = Document(
                    text="updated legal text",
                    metadata={"source_path": source_path},
                )
                new_node = TextNode(
                    id_="new-node",
                    text="updated legal text",
                    metadata={"source_path": source_path},
                )

                with (
                    patch.object(ingestion, "STORAGE_DIR", storage_dir),
                    patch.object(
                        ingestion,
                        "get_embedding_model",
                        return_value=embed_model,
                    ),
                    patch.object(
                        ingestion,
                        "load_pdfs",
                        return_value=[parsed_document],
                    ),
                    patch.object(
                        ingestion,
                        "_build_nodes",
                        return_value=[new_node],
                    ),
                ):
                    ingestion.ingest_documents([pdf_path])

                updated_index = load_index_from_storage(
                    StorageContext.from_defaults(persist_dir=str(storage_dir))
                )
                self.assertEqual(set(updated_index.docstore.docs), {"new-node"})
                manifest = json.loads(
                    (storage_dir / ingestion.INGESTION_MANIFEST_NAME).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(
                    manifest["sources"][source_path],
                    ingestion._file_fingerprint(pdf_path),
                )
        finally:
            Settings._embed_model = previous_embed_model


if __name__ == "__main__":
    unittest.main()
