import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from app import whatsapp_store


class WhatsAppStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "whatsapp.sqlite3"
        self.db_path_patch = patch.object(
            whatsapp_store,
            "DB_PATH",
            self.db_path,
        )
        self.db_path_patch.start()

    def tearDown(self):
        self.db_path_patch.stop()
        self.temp_dir.cleanup()

    def test_new_conversations_are_retained_with_active_first(self):
        whatsapp_store.init_whatsapp_db()
        first = whatsapp_store.get_or_create_conversation("phone-1", "user-1")
        second = whatsapp_store.create_new_conversation("phone-1", "user-1")

        conversations = whatsapp_store.list_conversations("phone-1", "user-1")

        self.assertEqual(
            [item["conversation_id"] for item in conversations],
            [second, first],
        )
        self.assertEqual(
            whatsapp_store.get_or_create_conversation("phone-1", "user-1"),
            second,
        )

    def test_history_is_scoped_to_whatsapp_identity(self):
        whatsapp_store.init_whatsapp_db()
        whatsapp_store.get_or_create_conversation("phone-1", "user-1")
        other_user = whatsapp_store.get_or_create_conversation(
            "phone-1",
            "user-2",
        )

        conversations = whatsapp_store.list_conversations("phone-1", "user-1")

        self.assertEqual(len(conversations), 1)
        self.assertNotEqual(
            conversations[0]["conversation_id"],
            other_user,
        )

    def test_history_is_limited_to_five_and_keeps_active_conversation(self):
        whatsapp_store.init_whatsapp_db()
        conversation_ids = [
            whatsapp_store.get_or_create_conversation("phone-1", "user-1")
        ]
        for _ in range(5):
            conversation_ids.append(
                whatsapp_store.create_new_conversation("phone-1", "user-1")
            )

        conversations = whatsapp_store.list_conversations("phone-1", "user-1")
        listed_ids = [item["conversation_id"] for item in conversations]

        self.assertEqual(len(conversations), 5)
        self.assertEqual(listed_ids[0], conversation_ids[-1])

    def test_resume_only_accepts_conversations_owned_by_user(self):
        whatsapp_store.init_whatsapp_db()
        first = whatsapp_store.get_or_create_conversation("phone-1", "user-1")
        second = whatsapp_store.create_new_conversation("phone-1", "user-1")
        foreign = whatsapp_store.get_or_create_conversation("phone-1", "user-2")

        self.assertTrue(
            whatsapp_store.set_current_conversation(
                "phone-1",
                "user-1",
                first,
            )
        )
        self.assertFalse(
            whatsapp_store.set_current_conversation(
                "phone-1",
                "user-1",
                foreign,
            )
        )
        self.assertEqual(
            whatsapp_store.get_or_create_conversation("phone-1", "user-1"),
            first,
        )

    def test_init_backfills_existing_active_conversation(self):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE whatsapp_sessions (
                    phone_number_id TEXT NOT NULL,
                    wa_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    PRIMARY KEY (phone_number_id, wa_id)
                )
            """)
            conn.execute(
                """
                INSERT INTO whatsapp_sessions
                (phone_number_id, wa_id, conversation_id)
                VALUES (?, ?, ?)
                """,
                ("phone-1", "user-1", "legacy-current"),
            )

        whatsapp_store.init_whatsapp_db()

        conversations = whatsapp_store.list_conversations("phone-1", "user-1")
        self.assertEqual(
            [item["conversation_id"] for item in conversations],
            ["legacy-current"],
        )

    def test_whatsapp_language_defaults_to_urdu_and_is_scoped_per_sender(self):
        whatsapp_store.init_whatsapp_db()

        self.assertEqual(
            whatsapp_store.get_whatsapp_language("phone-1", "user-1"),
            "ur",
        )
        self.assertEqual(
            whatsapp_store.get_whatsapp_language("phone-1", "user-2"),
            "ur",
        )

        whatsapp_store.set_whatsapp_language("phone-1", "user-1", "en")

        self.assertEqual(
            whatsapp_store.get_whatsapp_language("phone-1", "user-1"),
            "en",
        )
        self.assertEqual(
            whatsapp_store.get_whatsapp_language("phone-1", "user-2"),
            "ur",
        )

    def test_whatsapp_language_can_be_changed_and_rejects_invalid_values(self):
        whatsapp_store.init_whatsapp_db()
        whatsapp_store.set_whatsapp_language("phone-1", "user-1", "en")
        whatsapp_store.set_whatsapp_language("phone-1", "user-1", "ur")

        self.assertEqual(
            whatsapp_store.get_whatsapp_language("phone-1", "user-1"),
            "ur",
        )
        with self.assertRaises(ValueError):
            whatsapp_store.set_whatsapp_language(
                "phone-1",
                "user-1",
                "auto",
            )


if __name__ == "__main__":
    unittest.main()
