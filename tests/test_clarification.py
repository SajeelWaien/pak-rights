import json
import sqlite3
import unittest

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from app.clarification import (
    ClarificationStore,
    delete_clarification_state,
    extract_brief_modifier,
    prepare_turn,
    render_clarification_message,
)


STORE_PATH = "state.sqlite3"
CONVERSATION_ID = "conversation-1"


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("No fake LLM response left")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            text = response
        else:
            text = json.dumps(response)
        return SimpleNamespace(text=text)


class FakeMemory:
    def __init__(self):
        self.messages = []

    def put(self, message):
        self.messages.append(message)

    def get_all(self):
        return list(self.messages)


class FailingMemory(FakeMemory):
    def put(self, message):
        raise RuntimeError("memory unavailable")


class FailingStore(ClarificationStore):
    def get(self, conversation_id, now=None):
        raise RuntimeError("store unavailable")


class ClarificationFlowTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.store = ClarificationStore(
            Path(self.temp_dir.name) / STORE_PATH,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save_pending(self, questions=None, brief=False):
        questions = questions or [
            "Which province is the rented property in?",
            "Was there a written tenancy agreement?",
        ]
        self.store.save(
            CONVERSATION_ID,
            "My landlord is refusing to return my security deposit.",
            questions,
            brief=brief,
        )
        return questions

    def test_gate_asks_all_questions_in_one_message_and_remembers_turn(self):
        memory = FakeMemory()
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": [
                        "Which province is the rented property in?",
                        "Was there a written tenancy agreement?",
                    ],
                    "urgent": False,
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "My landlord is refusing to return my security deposit.",
            "model",
            memory=memory,
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "clarification")
        self.assertTrue(prepared.needs_clarification)
        self.assertEqual(len(prepared.questions), 2)
        self.assertIn("1. Which province", prepared.message)
        self.assertIn("2. Was there a written", prepared.message)
        self.assertIn("one message", prepared.message)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("Latest user message", llm.prompts[0])
        self.assertEqual(len(memory.messages), 2)
        self.assertEqual(memory.messages[0].role.value, "user")
        self.assertEqual(memory.messages[1].role.value, "assistant")

        state = self.store.get(CONVERSATION_ID)
        self.assertIsNotNone(state)
        self.assertEqual(state.questions, tuple(prepared.questions))

    def test_gate_prompt_prioritizes_material_case_specific_ambiguity(self):
        llm = FakeLLM(
            [
                {
                    "needs_clarification": False,
                    "questions": [],
                    "urgent": False,
                }
            ]
        )

        prepare_turn(
            CONVERSATION_ID,
            "My employer says I cannot leave my job. What should I do?",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        prompt = " ".join(llm.prompts[0].split())
        self.assertIn("Use a clarify-first default for case-specific questions", prompt)
        self.assertIn(
            "Answer directly only when the request is already specific enough",
            prompt,
        )
        self.assertIn(
            "even when a broad overview could be given without it",
            prompt,
        )
        self.assertIn(
            "when a missing fact is likely to make the answer meaningfully more specific, ask",
            prompt,
        )

    def test_pending_reply_is_always_answered_and_never_asks_again(self):
        questions = self._save_pending()
        memory = FakeMemory()
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": ["A second batch that must be ignored?"],
                    "topic": "same",
                    "user_declined": False,
                    "answers": [
                        {
                            "question": questions[0],
                            "answer": "Punjab",
                        }
                    ],
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "1. Punjab",
            "model",
            memory=memory,
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertIsNotNone(prepared.case_context)
        self.assertIn("Original question:", prepared.case_context)
        self.assertIn("A: Punjab", prepared.case_context)
        self.assertIn("not clearly answered", prepared.answer_guidance)
        self.assertIn(
            "Was there a written tenancy agreement?",
            prepared.answer_guidance,
        )
        self.assertIn("Do not ask any further", prepared.answer_guidance)

        state = self.store.get(CONVERSATION_ID)
        self.assertEqual(state.questions, tuple(questions))

    def test_decline_skips_extraction_and_keeps_state_for_answer(self):
        self._save_pending()
        llm = FakeLLM([])

        prepared = prepare_turn(
            CONVERSATION_ID,
            "Just answer.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertEqual(len(llm.prompts), 0)
        self.assertIn("chose not to provide", prepared.answer_guidance)
        self.assertIn("best-effort", prepared.answer_guidance)
        self.assertIsNotNone(self.store.get(CONVERSATION_ID))

    def test_llm_can_mark_a_reply_as_declined(self):
        self._save_pending()
        llm = FakeLLM(
            [
                {
                    "topic": "same",
                    "user_declined": True,
                    "answers": [],
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "I would rather not go into those details.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertIn("chose not to provide", prepared.answer_guidance)

    def test_answer_command_without_pending_state_skips_the_gate(self):
        llm = FakeLLM([])

        prepared = prepare_turn(
            CONVERSATION_ID,
            "/answer",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertEqual(len(llm.prompts), 0)
        self.assertIn("without further clarification", prepared.answer_guidance)

    def test_new_topic_discards_old_batch_and_can_start_a_new_round(self):
        self._save_pending()
        llm = FakeLLM(
            [
                {
                    "topic": "new",
                    "user_declined": False,
                    "answers": [],
                },
                {
                    "needs_clarification": True,
                    "questions": ["Is this a criminal or civil matter?"],
                    "urgent": False,
                },
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "Someone forged my signature on a property document.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "clarification")
        self.assertEqual(
            prepared.questions,
            ("Is this a criminal or civil matter?",),
        )
        self.assertEqual(len(llm.prompts), 2)
        state = self.store.get(CONVERSATION_ID)
        self.assertEqual(
            state.original_question,
            "Someone forged my signature on a property document.",
        )

    def test_new_topic_can_answer_without_another_batch(self):
        self._save_pending()
        llm = FakeLLM(
            [
                {
                    "topic": "new",
                    "user_declined": False,
                    "answers": [],
                },
                {
                    "needs_clarification": False,
                    "questions": [],
                    "urgent": False,
                },
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "What is the punishment for theft?",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertIsNone(prepared.case_context)
        self.assertIsNone(self.store.get(CONVERSATION_ID))

    def test_question_validation_filters_pii_duplicates_multiples_and_cap(self):
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": [
                        "What is your CNIC number?",
                        "What is your father's name?",
                        "Which province is the property in?",
                        "Which province is the property in?",
                        "When did this happen? Was it recent?",
                        "Was there a written tenancy agreement?",
                        "What outcome are you seeking?",
                    ],
                    "urgent": False,
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "My tenant stopped paying rent.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            max_questions=2,
            llm=llm,
        )

        self.assertEqual(prepared.status, "clarification")
        self.assertEqual(
            prepared.questions,
            (
                "Which province is the property in?",
                "Was there a written tenancy agreement?",
            ),
        )
        self.assertNotIn("CNIC", prepared.message)
        self.assertNotIn("When did this happen", prepared.message)

    def test_invalid_llm_output_falls_back_to_answering(self):
        llm = FakeLLM(["not json", "still not json"])

        with self.assertLogs("app.clarification", level="ERROR"):
            prepared = prepare_turn(
                CONVERSATION_ID,
                "My landlord is refusing to return my security deposit.",
                "model",
                memory=FakeMemory(),
                store=self.store,
                llm=llm,
            )

        self.assertEqual(prepared.status, "answer")
        self.assertEqual(len(llm.prompts), 2)
        self.assertIsNone(self.store.get(CONVERSATION_ID))

    def test_reply_extraction_failure_answers_with_the_raw_reply(self):
        self._save_pending()
        llm = FakeLLM(
            [
                RuntimeError("provider unavailable"),
                RuntimeError("provider unavailable"),
            ]
        )

        with self.assertLogs("app.clarification", level="ERROR"):
            prepared = prepare_turn(
                CONVERSATION_ID,
                "Punjab and there was no written agreement.",
                "model",
                memory=FakeMemory(),
                store=self.store,
                llm=llm,
            )

        self.assertEqual(prepared.status, "answer")
        self.assertIn("Punjab and there was no written", prepared.case_context)
        self.assertIn("could not be structured", prepared.answer_guidance)
        self.assertEqual(len(llm.prompts), 2)

    def test_urgent_message_bypasses_clarification(self):
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": ["Which police station is involved?"],
                    "urgent": False,
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "My brother has been arrested and is in police custody.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertIn("urgent", prepared.answer_guidance)
        self.assertIsNone(self.store.get(CONVERSATION_ID))

    def test_max_questions_zero_disables_the_gate(self):
        llm = FakeLLM([])

        prepared = prepare_turn(
            CONVERSATION_ID,
            "My landlord is refusing to return my security deposit.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            max_questions=0,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertEqual(len(llm.prompts), 0)
        self.assertIsNone(self.store.get(CONVERSATION_ID))

    def test_memory_failure_rolls_back_pending_state(self):
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": ["Which province is the property in?"],
                    "urgent": False,
                }
            ]
        )

        with self.assertLogs("app.clarification", level="ERROR"):
            prepared = prepare_turn(
                CONVERSATION_ID,
                "My tenant stopped paying rent.",
                "model",
                memory=FailingMemory(),
                store=self.store,
                llm=llm,
            )

        self.assertEqual(prepared.status, "answer")
        self.assertIsNone(self.store.get(CONVERSATION_ID))

    def test_store_read_failure_answers_normally(self):
        llm = FakeLLM([])
        store = FailingStore(Path(self.temp_dir.name) / "failing.sqlite3")

        with self.assertLogs("app.clarification", level="ERROR"):
            prepared = prepare_turn(
                CONVERSATION_ID,
                "My landlord is refusing to return my security deposit.",
                "model",
                memory=FakeMemory(),
                store=store,
                llm=llm,
            )

        self.assertEqual(prepared.status, "answer")
        self.assertEqual(len(llm.prompts), 0)

    def test_brief_modifier_is_detected_and_stripped(self):
        brief, message = extract_brief_modifier(
            "  /BRIEF My landlord keeps my deposit."
        )
        self.assertTrue(brief)
        self.assertEqual(message, "My landlord keeps my deposit.")

        brief, message = extract_brief_modifier("/briefly explain the law")
        self.assertFalse(brief)
        self.assertEqual(message, "/briefly explain the law")

        brief, message = extract_brief_modifier("/brief")
        self.assertTrue(brief)
        self.assertEqual(message, "")

    def test_prepare_turn_parses_brief_prefix_and_saves_it(self):
        llm = FakeLLM(
            [
                {
                    "needs_clarification": True,
                    "questions": ["Which province is the property in?"],
                    "urgent": False,
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "/brief My landlord keeps my deposit.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "clarification")
        self.assertTrue(prepared.brief)
        self.assertEqual(
            prepared.original_question,
            "My landlord keeps my deposit.",
        )
        self.assertTrue(self.store.get(CONVERSATION_ID).brief)

    def test_brief_flag_persists_to_the_answer_turn(self):
        questions = self._save_pending(brief=True)
        llm = FakeLLM(
            [
                {
                    "topic": "same",
                    "user_declined": False,
                    "answers": [
                        {
                            "question": questions[0],
                            "answer": "Punjab",
                        }
                    ],
                }
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "1. Punjab",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "answer")
        self.assertTrue(prepared.brief)

    def test_brief_flag_applies_when_user_declines(self):
        self._save_pending(brief=True)

        prepared = prepare_turn(
            CONVERSATION_ID,
            "/answer",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=FakeLLM([]),
        )

        self.assertEqual(prepared.status, "answer")
        self.assertTrue(prepared.brief)

    def test_new_topic_does_not_inherit_brief_without_modifier(self):
        self._save_pending(brief=True)
        llm = FakeLLM(
            [
                {
                    "topic": "new",
                    "user_declined": False,
                    "answers": [],
                },
                {
                    "needs_clarification": True,
                    "questions": ["Is this a criminal or civil matter?"],
                    "urgent": False,
                },
            ]
        )

        prepared = prepare_turn(
            CONVERSATION_ID,
            "Someone forged my signature on a property document.",
            "model",
            memory=FakeMemory(),
            store=self.store,
            llm=llm,
        )

        self.assertEqual(prepared.status, "clarification")
        self.assertFalse(prepared.brief)
        self.assertFalse(self.store.get(CONVERSATION_ID).brief)

    def test_store_expires_pending_state_after_ttl(self):
        store = ClarificationStore(
            Path(self.temp_dir.name) / "ttl.sqlite3",
            ttl_hours=1,
        )
        old_time = datetime.now(timezone.utc) - timedelta(hours=2)
        store.save(
            "old-conversation",
            "Old question",
            ["Which province is the property in?"],
            now=old_time,
        )

        self.assertIsNone(store.get("old-conversation"))

    def test_store_is_isolated_per_conversation(self):
        self.store.save(
            "conversation-a",
            "Question A",
            ["Which province is the property in?"],
        )
        self.store.save(
            "conversation-b",
            "Question B",
            ["Was there a written agreement?"],
        )

        self.assertEqual(
            self.store.get("conversation-a").original_question,
            "Question A",
        )
        self.assertEqual(
            self.store.get("conversation-b").original_question,
            "Question B",
        )

        delete_clarification_state("conversation-a", store=self.store)

        self.assertIsNone(self.store.get("conversation-a"))
        self.assertIsNotNone(self.store.get("conversation-b"))

    def test_store_migrates_an_existing_database_without_the_brief_column(self):
        path = Path(self.temp_dir.name) / "old.sqlite3"
        timestamp = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(path)) as conn:
            conn.execute(
                """
                CREATE TABLE clarification_sessions (
                    conversation_id TEXT PRIMARY KEY,
                    original_question TEXT NOT NULL,
                    questions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO clarification_sessions (
                    conversation_id, original_question, questions_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "old-conversation",
                    "Old question",
                    json.dumps(["Which province is the property in?"]),
                    timestamp,
                    timestamp,
                ),
            )
            conn.commit()

        store = ClarificationStore(path)

        self.assertFalse(store.get("old-conversation").brief)
        store.save(
            "old-conversation",
            "Old question",
            ["Which province is the property in?"],
            brief=True,
        )
        self.assertTrue(store.get("old-conversation").brief)

    def test_single_question_is_rendered_without_a_numbered_list(self):
        message = render_clarification_message(
            ["Which province is the property in?"]
        )

        self.assertIn("one detail", message)
        self.assertNotIn("1. Which province", message)
        self.assertNotIn("using the numbers", message)


if __name__ == "__main__":
    unittest.main()
