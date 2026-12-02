import os
from types import SimpleNamespace
import unittest

from unittest.mock import patch

os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test-token")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "test-verify")
os.environ.setdefault("WHATSAPP_APP_SECRET", "test-secret")

from app.clarification import PreparedTurn
from app import whatsapp_handler


class WhatsAppClarificationTest(unittest.TestCase):
    def setUp(self):
        self.pending_patch = patch.object(
            whatsapp_handler,
            "has_pending_clarification",
            return_value=False,
        )
        self.classifier_patch = patch.object(
            whatsapp_handler,
            "classify_intent",
            return_value="legal_query",
        )
        self.pending_patch.start()
        self.classifier_patch.start()
        self.addCleanup(self.pending_patch.stop)
        self.addCleanup(self.classifier_patch.stop)

    def test_history_command_lists_recent_conversations_with_preview(self):
        memory = SimpleNamespace(
            get_all=lambda: [
                SimpleNamespace(
                    role=SimpleNamespace(value="user"),
                    content="My landlord kept my deposit.",
                )
            ]
        )

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "list_conversations",
                return_value=[{
                    "conversation_id": "conversation-1",
                    "created_at": "2026-01-02T03:04:05+00:00",
                }],
            ) as list_conversations,
            patch.object(
                whatsapp_handler,
                "get_memory",
                return_value=memory,
            ),
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
            patch.object(whatsapp_handler, "prepare_turn") as prepare,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "history-message",
                "/history",
            )

        list_conversations.assert_called_once_with(
            "phone-id",
            "wa-id",
            limit=whatsapp_handler.HISTORY_LIMIT,
        )
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            "Your recent conversations:\n"
            "1. 2026-01-02 - My landlord kept my deposit.\n"
            "To continue one, send /resume followed by its number.",
        )
        prepare.assert_not_called()

    def test_history_preview_is_truncated(self):
        memory = SimpleNamespace(
            get_all=lambda: [
                SimpleNamespace(
                    role=SimpleNamespace(value="user"),
                    content="x" * (whatsapp_handler.HISTORY_PREVIEW_LENGTH + 10),
                )
            ]
        )

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "list_conversations",
                return_value=[{
                    "conversation_id": "conversation-1",
                    "created_at": "2026-01-02T03:04:05+00:00",
                }],
            ),
            patch.object(whatsapp_handler, "get_memory", return_value=memory),
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "history-message",
                "/history",
            )

        preview = send.call_args.args[2].splitlines()[1].split(" - ", 1)[1]
        self.assertEqual(len(preview), whatsapp_handler.HISTORY_PREVIEW_LENGTH)
        self.assertTrue(preview.endswith("..."))

    def test_resume_command_switches_to_selected_conversation(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "list_conversations",
                return_value=[
                    {
                        "conversation_id": "conversation-1",
                        "created_at": "2026-01-02T03:04:05+00:00",
                    },
                    {
                        "conversation_id": "conversation-2",
                        "created_at": "2026-01-03T03:04:05+00:00",
                    },
                ],
            ),
            patch.object(
                whatsapp_handler,
                "set_current_conversation",
                return_value=True,
            ) as set_current,
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
            patch.object(whatsapp_handler, "prepare_turn") as prepare,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "resume-message",
                "/resume 2",
            )

        set_current.assert_called_once_with(
            "phone-id",
            "wa-id",
            "conversation-2",
        )
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            "Resumed conversation from 2026-01-03. "
            "Send your next question to continue.",
        )
        prepare.assert_not_called()

    def test_invalid_resume_selection_does_not_change_active_conversation(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "list_conversations",
                return_value=[{
                    "conversation_id": "conversation-1",
                    "created_at": "2026-01-02T03:04:05+00:00",
                }],
            ),
            patch.object(
                whatsapp_handler,
                "set_current_conversation",
            ) as set_current,
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "resume-message",
                "/resume 2",
            )

        set_current.assert_not_called()
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            "That number isn't in your recent history. "
            "Send /history to see the available conversations.",
        )

    def test_clarification_sends_waiting_notice_then_question_without_rag(self):
        prepared = PreparedTurn(
            status="clarification",
            original_question="My landlord keeps my deposit.",
            questions=("Which province is the property in?",),
            message="To give you a focused answer, I need one detail: ...",
        )

        def fake_prepare(**kwargs):
            self.assertEqual(
                send.call_args.args[2],
                whatsapp_handler.PROCESSING_MESSAGE,
            )
            return prepared

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-conversation-1",
            ),
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                side_effect=fake_prepare,
            ) as prepare,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
            ) as ask_stream,
            patch.object(
                whatsapp_handler,
                "delete_clarification_state",
            ) as delete_state,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-1",
                "My landlord keeps my deposit.",
            )

        self.assertEqual(send.call_count, 2)
        self.assertEqual(
            send.call_args_list[0].args[2],
            whatsapp_handler.PROCESSING_MESSAGE,
        )
        send.assert_called_with("phone-id", "wa-id", prepared.message)
        ask_stream.assert_not_called()
        delete_state.assert_not_called()
        prepare.assert_called_once()

    def test_final_answer_uses_case_context_and_appends_sources(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            case_context="Original question: ...\nA: Punjab",
            answer_guidance="Do not ask another question.",
        )

        def fake_stream(**kwargs):
            self.assertEqual(kwargs["case_context"], prepared.case_context)
            self.assertEqual(
                kwargs["answer_guidance"],
                prepared.answer_guidance,
            )
            self.assertTrue(kwargs["whatsapp_format"])
            self.assertIs(kwargs["memory"], memory)
            yield {"type": "token", "text": "Here is "}
            yield {"type": "token", "text": "the answer."}
            yield {
                "type": "sources",
                "sources": [
                    {"file": "Act.pdf", "page": 4},
                    {"file": "Rules.PDF", "page": 7},
                ],
            }

        memory = object()

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-conversation-2",
            ),
            patch.object(
                whatsapp_handler,
                "get_memory",
                return_value=memory,
            ),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ),
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
            patch.object(
                whatsapp_handler,
                "delete_clarification_state",
            ) as delete_state,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-2",
                "Punjab and there was no agreement.",
            )

        self.assertEqual(send.call_count, 2)
        self.assertIn("reviewing your question", send.call_args_list[0].args[2])
        final_message = send.call_args_list[1].args[2]
        self.assertIn("Here is the answer.", final_message)
        self.assertIn("• Act (Page 4)", final_message)
        self.assertIn("• Rules (Page 7)", final_message)
        self.assertNotIn(".pdf", final_message.lower())
        self.assertIn("Page 4", final_message)
        delete_state.assert_called_once_with("wa-conversation-2")

    def test_brief_prefix_is_stripped_and_forwarded_to_rag(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            brief=True,
        )

        def fake_stream(**kwargs):
            self.assertEqual(
                kwargs["question"],
                "My landlord keeps my deposit.",
            )
            self.assertTrue(kwargs["brief"])
            yield {"type": "token", "text": "Brief answer."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-conversation-brief",
            ),
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ) as prepare,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(whatsapp_handler, "send_whatsapp_message"),
            patch.object(whatsapp_handler, "delete_clarification_state"),
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-brief",
                "/brief My landlord keeps my deposit.",
            )

        self.assertEqual(
            prepare.call_args.kwargs["message"],
            "My landlord keeps my deposit.",
        )
        self.assertTrue(prepare.call_args.kwargs["brief"])

    def test_brief_without_a_question_sends_usage_and_skips_rag(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
            ) as get_conversation,
            patch.object(whatsapp_handler, "prepare_turn") as prepare,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
            ) as ask_stream,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-brief-empty",
                "/brief",
            )

        get_conversation.assert_not_called()
        prepare.assert_not_called()
        ask_stream.assert_not_called()
        send.assert_called_once_with(
            "phone-id",
            "wa-id",
            whatsapp_handler.BRIEF_USAGE_MESSAGE,
        )

    def test_final_answer_uses_brief_from_the_pending_round(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="My landlord keeps my deposit.",
            case_context="Original question: ...",
            answer_guidance="Do not ask another question.",
            brief=True,
        )

        def fake_stream(**kwargs):
            self.assertTrue(kwargs["brief"])
            yield {"type": "token", "text": "Brief answer."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-conversation-brief-reply",
            ),
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ),
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(whatsapp_handler, "send_whatsapp_message"),
            patch.object(whatsapp_handler, "delete_clarification_state"),
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-brief-reply",
                "Punjab and there was no agreement.",
            )

    def test_pending_clarification_reply_bypasses_intent_classifier(self):
        prepared = PreparedTurn(
            status="answer",
            original_question="I had an accident, what are my rights?",
            case_context="Original question: I had an accident.",
            answer_guidance="Answer using the clarification reply.",
        )

        def fake_stream(**kwargs):
            self.assertEqual(kwargs["question"], "yes it was")
            self.assertEqual(kwargs["case_context"], prepared.case_context)
            self.assertEqual(kwargs["intent"], "legal_query")
            yield {"type": "token", "text": "Here is your legal answer."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-clarification",
            ),
            patch.object(
                whatsapp_handler,
                "has_pending_clarification",
                return_value=True,
            ),
            patch.object(whatsapp_handler, "classify_intent") as classify,
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ),
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
            patch.object(whatsapp_handler, "delete_clarification_state"),
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "clarification-reply",
                "yes it was",
            )

        classify.assert_not_called()
        self.assertIn(
            "Here is your legal answer.",
            send.call_args_list[-1].args[2],
        )

    def test_new_command_clears_pending_state_for_old_conversation(self):
        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="old-conversation",
            ) as get_conversation,
            patch.object(
                whatsapp_handler,
                "create_new_conversation",
                return_value="new-conversation",
            ) as create_conversation,
            patch.object(
                whatsapp_handler,
                "delete_clarification_state",
            ) as delete_state,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
            patch.object(whatsapp_handler, "prepare_turn") as prepare,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
            ) as ask_stream,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-3",
                "/new",
            )

        get_conversation.assert_called_once_with("phone-id", "wa-id")
        delete_state.assert_called_once_with("old-conversation")
        create_conversation.assert_called_once_with("phone-id", "wa-id")
        send.assert_called_once()
        prepare.assert_not_called()
        ask_stream.assert_not_called()

    def test_new_prefix_starts_fresh_conversation_and_processes_question(self):
        prepared = PreparedTurn(
            status="clarification",
            original_question="My landlord keeps my deposit.",
            questions=("Which province is the property in?",),
            message="Which province is the property in?",
        )
        memory = object()

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="old-conversation",
            ),
            patch.object(
                whatsapp_handler,
                "create_new_conversation",
                return_value="new-conversation",
            ) as create_conversation,
            patch.object(
                whatsapp_handler,
                "delete_clarification_state",
            ) as delete_state,
            patch.object(
                whatsapp_handler,
                "get_memory",
                return_value=memory,
            ) as get_memory,
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                return_value=prepared,
            ) as prepare,
            patch.object(whatsapp_handler, "send_whatsapp_message") as send,
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
            ) as ask_stream,
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-5",
                "/new My landlord keeps my deposit.",
            )

        delete_state.assert_called_once_with("old-conversation")
        create_conversation.assert_called_once_with("phone-id", "wa-id")
        get_memory.assert_called_once_with("new-conversation")
        prepare.assert_called_once()
        self.assertEqual(
            prepare.call_args.kwargs["conversation_id"],
            "new-conversation",
        )
        self.assertEqual(
            prepare.call_args.kwargs["message"],
            "My landlord keeps my deposit.",
        )
        self.assertEqual(send.call_count, 2)
        self.assertEqual(
            send.call_args_list[0].args[2],
            whatsapp_handler.PROCESSING_MESSAGE,
        )
        send.assert_called_with("phone-id", "wa-id", prepared.message)
        ask_stream.assert_not_called()

    def test_prepare_failure_falls_back_to_a_normal_answer(self):
        def fake_stream(**kwargs):
            self.assertIsNone(kwargs["case_context"])
            self.assertIsNone(kwargs["answer_guidance"])
            yield {"type": "token", "text": "Fallback answer."}
            yield {"type": "sources", "sources": []}

        with (
            patch.object(whatsapp_handler, "claim_message", return_value=True),
            patch.object(
                whatsapp_handler,
                "get_or_create_conversation",
                return_value="wa-conversation-4",
            ),
            patch.object(whatsapp_handler, "get_memory", return_value=object()),
            patch.object(
                whatsapp_handler,
                "prepare_turn",
                side_effect=RuntimeError("state unavailable"),
            ),
            patch.object(
                whatsapp_handler,
                "search_legal_docs_stream",
                side_effect=fake_stream,
            ),
            patch.object(
                whatsapp_handler,
                "send_whatsapp_message",
            ) as send,
            patch.object(
                whatsapp_handler,
                "delete_clarification_state",
            ) as delete_state,
            self.assertLogs("app.whatsapp_handler", level="ERROR"),
        ):
            whatsapp_handler.process_whatsapp_message(
                "phone-id",
                "wa-id",
                "message-4",
                "My landlord keeps my deposit.",
            )

        self.assertEqual(send.call_count, 2)
        self.assertEqual(
            send.call_args_list[1].args[2],
            "Fallback answer.",
        )
        delete_state.assert_called_once_with("wa-conversation-4")


if __name__ == "__main__":
    unittest.main()
