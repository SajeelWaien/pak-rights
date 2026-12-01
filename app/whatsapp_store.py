import sqlite3

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

DB_PATH = Path("./storage/whatsapp.sqlite3")


def init_whatsapp_db():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS whatsapp_sessions (
                phone_number_id TEXT NOT NULL,
                wa_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                PRIMARY KEY (phone_number_id, wa_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS whatsapp_conversations (
                phone_number_id TEXT NOT NULL,
                wa_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (phone_number_id, wa_id, conversation_id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS whatsapp_conversations_recent
            ON whatsapp_conversations (
                phone_number_id, wa_id, created_at DESC
            )
        """)

        conn.execute("""
            INSERT OR IGNORE INTO whatsapp_conversations
            (phone_number_id, wa_id, conversation_id)
            SELECT phone_number_id, wa_id, conversation_id
            FROM whatsapp_sessions
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS processed_messages (
                message_id TEXT PRIMARY KEY
            )
        """)


def get_or_create_conversation(phone_number_id, wa_id):

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        conn.execute(
            """
            INSERT OR IGNORE INTO whatsapp_sessions
            (phone_number_id, wa_id, conversation_id)
            VALUES (?, ?, ?)
            """,
            (phone_number_id, wa_id, str(uuid4()))
        )

        row = conn.execute(
            """
            SELECT conversation_id
            FROM whatsapp_sessions
            WHERE phone_number_id = ? AND wa_id = ?
            """,
            (phone_number_id, wa_id)
        ).fetchone()

        conversation_id = row[0]
        conn.execute(
            """
            INSERT OR IGNORE INTO whatsapp_conversations
            (phone_number_id, wa_id, conversation_id, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                phone_number_id,
                wa_id,
                conversation_id,
                datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            )
        )

        return conversation_id


def create_new_conversation(phone_number_id, wa_id):

    new_id = str(uuid4())

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        conn.execute(
            """
            INSERT INTO whatsapp_sessions
            (phone_number_id, wa_id, conversation_id)
            VALUES (?, ?, ?)
            ON CONFLICT(phone_number_id, wa_id)
            DO UPDATE SET conversation_id = excluded.conversation_id
            """,
            (phone_number_id, wa_id, new_id)
        )

        conn.execute(
            """
            INSERT OR IGNORE INTO whatsapp_conversations
            (phone_number_id, wa_id, conversation_id, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                phone_number_id,
                wa_id,
                new_id,
                datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            )
        )

    return new_id


def list_conversations(phone_number_id, wa_id, limit=5):

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT conversation_id, created_at
            FROM whatsapp_conversations
            WHERE phone_number_id = ? AND wa_id = ?
            ORDER BY
                conversation_id = (
                    SELECT conversation_id
                    FROM whatsapp_sessions
                    WHERE phone_number_id = ? AND wa_id = ?
                ) DESC,
                created_at DESC,
                conversation_id DESC
            LIMIT ?
            """,
            (phone_number_id, wa_id, phone_number_id, wa_id, limit)
        ).fetchall()

        return [dict(row) for row in rows]


def set_current_conversation(phone_number_id, wa_id, conversation_id):

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        cursor = conn.execute(
            """
            UPDATE whatsapp_sessions
            SET conversation_id = ?
            WHERE phone_number_id = ? AND wa_id = ?
              AND EXISTS (
                  SELECT 1
                  FROM whatsapp_conversations
                  WHERE phone_number_id = ?
                    AND wa_id = ?
                    AND conversation_id = ?
              )
            """,
            (
                conversation_id,
                phone_number_id,
                wa_id,
                phone_number_id,
                wa_id,
                conversation_id,
            )
        )

        return cursor.rowcount == 1


def claim_message(message_id):

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO processed_messages
            (message_id) VALUES (?)
            """,
            (message_id,)
        )

        return cursor.rowcount == 1