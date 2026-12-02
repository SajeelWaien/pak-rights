import json
import os
import unittest

from unittest.mock import patch

os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test-token")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "test-verify")
os.environ.setdefault("WHATSAPP_APP_SECRET", "test-secret")

from fastapi.testclient import TestClient

from app import main
from app.clarification import PreparedTurn


class ChatApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.ready_patcher = patch.object(
            main,
            "is_index_ready",
            return_value=True,
        )
        self.ready_patcher.start()
        self.addCleanup(self.ready_patcher.stop)
        self.addCleanup(self.client.close)

    def test_non_streaming_clarification_does_not_call_rag(self):
        prepared = PreparedTurn(
            status="clarification",
            original_question="My landlord keeps my deposit.",
            questions=(
                "Which province is the property in?",
                "Was there a written tenancy agreement?",
            ),
            message="To give you a focused answer, I need a few details: ...",
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared) as prepare,
            patch.object(main, "search_legal_docs") as ask_chat,
        ):
            response = self.client.post(
                "/chat",
                json={
                    "conversation_id": "conversation-1",
                    "question": "My landlord keeps my deposit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "clarification")
        self.assertEqual(
            body["clarification_questions"],
            [
                "Which province is the property in?",
                "Was there a written tenancy agreement?",
            ],
        )
        self.assertEqual(body["conversation_id"], "conversation-1")
        self.assertEqual(body["sources"], [])
        self.assertIn("To give you a focused answer", body["answer"])
        prepare.assert_called_once()
        ask_chat.assert_not_called()

    def test_non_streaming_answer_passes_context_and_clears_state(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            case_context="Original question: ...\nA: Punjab",
            answer_guidance="Do not ask another question.",
        )
        rag_result = {
            "answer": "Here is the legal information.",
            "sources": [
                {
                    "file": "Act.pdf",
                    "page": 2,
                    "score": 0.88,
                }
            ],
        }

        with (
            patch.object(main, "get_memory", return_value=object()) as get_memory,
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs",
                return_value=rag_result,
            ) as ask_chat,
            patch.object(main, "delete_clarification_state") as delete_state,
        ):
            response = self.client.post(
                "/chat",
                json={
                    "conversation_id": "conversation-2",
                    "question": "Punjab and there was no agreement.",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "answer")
        self.assertEqual(body["answer"], "Here is the legal information.")
        self.assertEqual(body["clarification_questions"], [])
        self.assertEqual(body["conversation_id"], "conversation-2")
        self.assertEqual(len(body["sources"]), 1)

        get_memory.assert_called_once_with("conversation-2")
        ask_chat.assert_called_once()
        self.assertEqual(
            ask_chat.call_args.kwargs["case_context"],
            prepared.case_context,
        )
        self.assertEqual(
            ask_chat.call_args.kwargs["answer_guidance"],
            prepared.answer_guidance,
        )
        self.assertIs(
            ask_chat.call_args.kwargs["memory"],
            get_memory.return_value,
        )
        delete_state.assert_called_once_with("conversation-2")

    def test_new_conversation_id_is_returned_when_not_supplied(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="Question?",
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs",
                return_value={"answer": "Answer.", "sources": []},
            ),
            patch.object(main, "delete_clarification_state"),
        ):
            response = self.client.post(
                "/chat",
                json={"question": "What is the law?"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["conversation_id"])
        self.assertEqual(body["status"], "answer")

    def test_accepts_single_character_question(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="?",
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs",
                return_value={"answer": "Please clarify your question.", "sources": []},
            ),
            patch.object(main, "delete_clarification_state"),
        ):
            response = self.client.post(
                "/chat",
                json={"question": "?"},
            )

        self.assertEqual(response.status_code, 200)

    def test_failed_answer_does_not_clear_pending_state(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            case_context="Original question: ...",
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs",
                side_effect=RuntimeError("RAG failed"),
            ),
            patch.object(main, "delete_clarification_state") as delete_state,
            self.assertLogs("app.main", level="ERROR"),
        ):
            response = self.client.post(
                "/chat",
                json={
                    "conversation_id": "conversation-3",
                    "question": "Punjab and there was no agreement.",
                },
            )

        self.assertEqual(response.status_code, 500)
        delete_state.assert_not_called()

    def test_streaming_clarification_event_order_and_backward_compatible_token(self):
        message = (
            "To give you a focused answer, I need one detail:\n\n"
            "Which province is the property in?"
        )
        prepared = PreparedTurn(
            status="clarification",
            original_question="My landlord keeps my deposit.",
            questions=("Which province is the property in?",),
            message=message,
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs_stream",
            ) as ask_stream,
        ):
            response = self.client.post(
                "/chat/stream",
                json={
                    "conversation_id": "conversation-4",
                    "question": "My landlord keeps my deposit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = self._events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            ["conversation", "clarification", "token", "sources", "done"],
        )
        self.assertEqual(
            events[1]["questions"],
            ["Which province is the property in?"],
        )
        self.assertEqual(events[2]["text"], message)
        self.assertEqual(events[3]["sources"], [])
        ask_stream.assert_not_called()

    def test_streaming_answer_clears_state_after_sources(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            case_context="Original question: ...",
            answer_guidance="Do not ask another question.",
        )

        def fake_stream(**kwargs):
            self.assertEqual(kwargs["case_context"], prepared.case_context)
            self.assertEqual(
                kwargs["answer_guidance"],
                prepared.answer_guidance,
            )
            yield {"type": "token", "text": "Legal "}
            yield {"type": "token", "text": "answer."}
            yield {
                "type": "sources",
                "sources": [{"file": "Act.pdf", "page": 1, "score": 0.9}],
            }

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared),
            patch.object(
                main,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(main, "delete_clarification_state") as delete_state,
        ):
            response = self.client.post(
                "/chat/stream",
                json={
                    "conversation_id": "conversation-5",
                    "question": "Punjab and there was no agreement.",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = self._events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            ["conversation", "token", "token", "sources", "done"],
        )
        self.assertEqual(events[1]["text"] + events[2]["text"], "Legal answer.")
        delete_state.assert_called_once_with("conversation-5")

    def test_brief_prefix_is_stripped_and_forwarded_to_rag(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            brief=True,
        )

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(
                main,
                "prepare_turn",
                return_value=prepared,
            ) as prepare,
            patch.object(
                main,
                "search_legal_docs",
                return_value={"answer": "Brief answer.", "sources": []},
            ) as ask_chat,
            patch.object(main, "delete_clarification_state"),
        ):
            response = self.client.post(
                "/chat",
                json={
                    "conversation_id": "conversation-brief",
                    "question": "/brief My landlord keeps my deposit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Brief answer.")
        self.assertEqual(
            prepare.call_args.kwargs["message"],
            "My landlord keeps my deposit.",
        )
        self.assertTrue(prepare.call_args.kwargs["brief"])
        self.assertEqual(
            ask_chat.call_args.kwargs["question"],
            "My landlord keeps my deposit.",
        )
        self.assertTrue(ask_chat.call_args.kwargs["brief"])

    def test_brief_without_a_question_returns_bad_request(self):
        with (
            patch.object(main, "prepare_turn") as prepare,
            patch.object(main, "search_legal_docs") as ask_chat,
        ):
            response = self.client.post(
                "/chat",
                json={"question": "/brief"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("/brief", response.json()["detail"])
        prepare.assert_not_called()
        ask_chat.assert_not_called()

    def test_streaming_brief_without_a_question_returns_bad_request(self):
        with (
            patch.object(main, "prepare_turn") as prepare,
            patch.object(
                main,
                "search_legal_docs_stream",
            ) as ask_stream,
        ):
            response = self.client.post(
                "/chat/stream",
                json={"question": "  /BRIEF  "},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("/brief", response.json()["detail"])
        prepare.assert_not_called()
        ask_stream.assert_not_called()

    def test_streaming_brief_prefix_is_stripped_and_forwarded_to_rag(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            brief=True,
        )

        def fake_stream(**kwargs):
            self.assertEqual(kwargs["question"], "My landlord keeps my deposit.")
            self.assertTrue(kwargs["brief"])
            yield {"type": "token", "text": "Brief answer."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(main, "get_memory", return_value=object()),
            patch.object(main, "prepare_turn", return_value=prepared) as prepare,
            patch.object(
                main,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(main, "delete_clarification_state"),
        ):
            response = self.client.post(
                "/chat/stream",
                json={
                    "conversation_id": "conversation-brief-stream",
                    "question": "/brief My landlord keeps my deposit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            prepare.call_args.kwargs["message"],
            "My landlord keeps my deposit.",
        )
        self.assertTrue(prepare.call_args.kwargs["brief"])
        events = self._events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            ["conversation", "token", "sources", "done"],
        )

    @staticmethod
    def _events(body):
        return [
            json.loads(line[len("data: "):])
            for line in body.splitlines()
            if line.startswith("data: ")
        ]


if __name__ == "__main__":
    unittest.main()
