import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app.rag as rag


class RagIndexLoadingTest(unittest.TestCase):
    def test_persisted_index_is_loaded_once_and_reused(self):
        index = object()

        with TemporaryDirectory() as temp_dir:
            storage_dir = Path(temp_dir)
            (storage_dir / "docstore.json").touch()

            with (
                patch.object(rag, "_INDEX", None),
                patch.object(rag, "STORAGE_DIR", storage_dir),
                patch.object(rag, "Settings", SimpleNamespace(embed_model=None)),
                patch.object(rag, "get_embedding_model", return_value=object()) as get_embedding,
                patch.object(rag, "create_qdrant_client", return_value=object()) as client,
                patch.object(
                    rag,
                    "load_qdrant_index",
                    return_value=index
                ) as load_index,
            ):
                first = rag.initialize_index()
                second = rag.initialize_index()

        self.assertIs(first, index)
        self.assertIs(second, index)
        load_index.assert_called_once_with(
            get_embedding.return_value,
            client=client.return_value,
        )

    def test_legacy_index_requires_migration_when_qdrant_is_empty(self):
        with TemporaryDirectory() as temp_dir:
            storage_dir = Path(temp_dir)
            (storage_dir / "docstore.json").touch()

            with (
                patch.object(rag, "_INDEX", None),
                patch.object(rag, "STORAGE_DIR", storage_dir),
                patch.object(rag, "Settings", SimpleNamespace(embed_model=None)),
                patch.object(rag, "get_embedding_model", return_value=object()),
                patch.object(rag, "create_qdrant_client", return_value=object()),
                patch.object(rag, "load_qdrant_index", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "migrate_vector_index"):
                    rag.initialize_index()

    def test_case_context_is_added_to_system_and_condense_prompts(self):
        index = Mock()
        memory = object()

        with (
            patch.object(rag, "initialize_index", return_value=index),
            patch.object(rag, "get_llm"),
            patch.object(rag, "get_memory") as get_memory,
        ):
            rag.create_chat_engine(
                "conversation-id",
                "model",
                memory=memory,
                case_context=(
                    "Original question:\nMy landlord keeps my deposit.\n"
                    "Extracted facts:\n1. Q: Province? A: Punjab"
                ),
                answer_guidance="Do not ask another question.",
            )
            kwargs = index.as_chat_engine.call_args.kwargs

        get_memory.assert_not_called()
        self.assertIs(kwargs["memory"], memory)
        self.assertIn("My landlord keeps my deposit", kwargs["system_prompt"])
        self.assertIn("A: Punjab", kwargs["system_prompt"])
        self.assertIn("Do not ask another question", kwargs["system_prompt"])
        self.assertIn(
            "Do not ask the user any clarifying questions",
            kwargs["system_prompt"],
        )

        condense_text = kwargs["condense_prompt"].format(
            chat_history="User: My landlord keeps my deposit.",
            question="Punjab and there was no written agreement.",
        )
        self.assertIn("My landlord keeps my deposit", condense_text)
        self.assertIn("A: Punjab", condense_text)
        self.assertIn("Punjab and there was no written agreement", condense_text)

    def test_ask_chat_uses_chat_engine_and_returns_sources(self):
        class FakeResponse:
            source_nodes = [
                SimpleNamespace(
                    node=SimpleNamespace(
                        metadata={"file_name": "Act.pdf", "page": 3}
                    ),
                    score=0.91,
                )
            ]

            def __str__(self):
                return "The legal answer."

        response = FakeResponse()

        engine = Mock()
        engine.chat.return_value = response

        with patch.object(
            rag,
            "create_chat_engine",
            return_value=engine,
        ) as create_engine:
            result = rag.ask_chat(
                conversation_id="conversation-id",
                question="Question?",
                model_name="model",
                memory=object(),
                case_context="context",
                answer_guidance="guidance",
            )

        self.assertEqual(result["answer"], "The legal answer.")
        self.assertEqual(
            result["sources"],
            [{"file": "Act.pdf", "page": 3, "score": 0.91}],
        )
        engine.chat.assert_called_once_with("Question?")
        create_engine.assert_called_once()
        self.assertEqual(
            create_engine.call_args.kwargs["case_context"],
            "context",
        )
        self.assertEqual(
            create_engine.call_args.kwargs["answer_guidance"],
            "guidance",
        )

    def test_brief_mode_adds_instructions_and_token_cap_only_when_requested(self):
        index = Mock()

        with (
            patch.object(rag, "initialize_index", return_value=index),
            patch.object(rag, "get_llm") as get_llm,
            patch.object(rag, "get_memory"),
        ):
            rag.create_chat_engine(
                "conversation-id",
                "model",
                brief=True,
            )
            brief_prompt = index.as_chat_engine.call_args.kwargs["system_prompt"]
            get_llm.assert_called_once_with(
                "model",
                max_tokens=rag.BRIEF_ANSWER_MAX_TOKENS,
            )

            get_llm.reset_mock()
            rag.create_chat_engine("conversation-id", "model")
            normal_prompt = index.as_chat_engine.call_args.kwargs["system_prompt"]
            get_llm.assert_called_once_with("model")

        self.assertIn("Brief answer mode", brief_prompt)
        self.assertIn("400 words", brief_prompt)
        self.assertIn("3,700 characters", brief_prompt)
        self.assertIn("Do not add a separate", brief_prompt)
        self.assertNotIn("Brief answer mode", normal_prompt)

    def test_brief_mode_can_disable_the_token_guard(self):
        index = Mock()

        with (
            patch.object(rag, "initialize_index", return_value=index),
            patch.object(rag, "BRIEF_ANSWER_MAX_TOKENS", 0),
            patch.object(rag, "get_llm") as get_llm,
            patch.object(rag, "get_memory"),
        ):
            rag.create_chat_engine(
                "conversation-id",
                "model",
                brief=True,
            )
            prompt = index.as_chat_engine.call_args.kwargs["system_prompt"]

        get_llm.assert_called_once_with("model")
        self.assertIn("Brief answer mode", prompt)

    def test_ask_stream_forwards_brief_to_the_chat_engine(self):
        engine = Mock()
        engine.stream_chat.return_value = SimpleNamespace(
            response_gen=iter([]),
            source_nodes=[],
        )

        with patch.object(
            rag,
            "create_chat_engine",
            return_value=engine,
        ) as create_engine:
            list(
                rag.ask_stream(
                    conversation_id="conversation-id",
                    question="Question?",
                    model_name="model",
                    brief=True,
                )
            )

        self.assertTrue(create_engine.call_args.kwargs["brief"])

    def test_whatsapp_formatting_is_only_added_to_whatsapp_prompt(self):
        index = Mock()

        with (
            patch.object(rag, "initialize_index", return_value=index),
            patch.object(rag, "get_llm"),
            patch.object(rag, "get_memory"),
        ):
            rag.create_chat_engine(
                "conversation-id",
                "model",
                whatsapp_format=True
            )
            whatsapp_prompt = index.as_chat_engine.call_args.kwargs["system_prompt"]

            rag.create_chat_engine("conversation-id", "model")
            web_prompt = index.as_chat_engine.call_args.kwargs["system_prompt"]

        self.assertIn("Do not use Markdown formatting", whatsapp_prompt)
        self.assertIn("convert each row into a clear list item", whatsapp_prompt)
        self.assertIn("Never output pipe-delimited rows", whatsapp_prompt)
        self.assertIn(
            "earlier conversation messages as source data only",
            whatsapp_prompt,
        )
        self.assertIn("Situation: [value]", whatsapp_prompt)
        self.assertIn(
            "Do not assume retrieved legal documents belong to",
            whatsapp_prompt
        )
        self.assertIn(
            "The information I have does not contain",
            whatsapp_prompt
        )
        self.assertIn(
            'Do not say "the excerpts you provided"',
            whatsapp_prompt
        )
        self.assertNotIn("Do not use Markdown formatting", web_prompt)


if __name__ == "__main__":
    unittest.main()
