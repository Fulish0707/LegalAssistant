"""SQLite schema, connection setup, and chat/conversation persistence helpers."""

import json
import sqlite3


def open_connection(db_file):
    conn = sqlite3.connect(db_file, timeout=5)
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.row_factory = sqlite3.Row
    return conn


def ensure_database_schema(conn):
    cursor = conn.cursor()
    chat_columns = {row[1] for row in cursor.execute("PRAGMA table_info(chat_history)")}
    if chat_columns and "user_id" not in chat_columns:
        cursor.execute("ALTER TABLE chat_history RENAME TO chat_history_legacy")
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS chat_history "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, role TEXT NOT NULL, "
        "content TEXT NOT NULL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)"
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_user_id_id ON chat_history(user_id, id)")
    # One browser holds several consultations; rows written before 2026-10-13 belong to the first.
    chat_columns = {row[1] for row in cursor.execute("PRAGMA table_info(chat_history)")}
    if "conversation" not in chat_columns:
        cursor.execute("ALTER TABLE chat_history ADD COLUMN conversation INTEGER NOT NULL DEFAULT 0")
    # The source cards of an answer, as JSON, so a reopened consultation shows them again.
    if "sources" not in chat_columns:
        cursor.execute("ALTER TABLE chat_history ADD COLUMN sources TEXT")
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS chat_requests "
        "(user_id TEXT NOT NULL, request_id TEXT NOT NULL, PRIMARY KEY(user_id, request_id))"
    )
    # The Google-era users table is no longer created. Existing installs keep theirs untouched;
    # daily_ai_quota keeps the legacy 'user' kind so old rows stay valid while only 'guest_ip' is reserved.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_ai_quota (
            identity_kind TEXT NOT NULL CHECK(identity_kind IN ('user', 'guest_ip')),
            identity_value TEXT NOT NULL,
            quota_day TEXT NOT NULL,
            request_count INTEGER NOT NULL DEFAULT 0 CHECK(request_count >= 0),
            PRIMARY KEY (identity_kind, identity_value, quota_day)
        )
    """)
    if cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chat_history_legacy'").fetchone():
        cursor.execute(
            "INSERT INTO chat_history (user_id, role, content, timestamp) "
            "SELECT 'legacy-unassigned', role, content, timestamp FROM chat_history_legacy"
        )
        cursor.execute("DROP TABLE chat_history_legacy")
    conn.commit()


def get_chat_history(conn, user_id, conversation=0):
    rows = conn.execute(
        "SELECT role, content FROM chat_history WHERE user_id=? AND conversation=? ORDER BY id ASC",
        (user_id, conversation),
    ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def add_chat_message(conn, user_id, role, content, conversation=0, sources=None):
    """`sources` are an answer's source cards; a message that is not an answer has none."""
    conn.execute(
        "INSERT INTO chat_history (user_id, role, content, conversation, sources) VALUES (?, ?, ?, ?, ?)",
        (user_id, role, content, conversation, None if sources is None else json.dumps(sources, ensure_ascii=False)),
    )
    conn.commit()


def get_latest_sources(conn, user_id, conversation=0):
    """The source cards of the consultation's last answer, as the chat page showed them."""
    row = conn.execute(
        "SELECT sources FROM chat_history WHERE user_id=? AND conversation=? AND sources IS NOT NULL "
        "ORDER BY id DESC LIMIT 1",
        (user_id, conversation),
    ).fetchone()
    return json.loads(row["sources"]) if row else []


def get_conversations(conn, user_id):
    """This browser's consultations that hold a question, newest first: {id, title, started}."""
    rows = conn.execute(
        "SELECT conversation, content, timestamp FROM chat_history WHERE id IN "
        "(SELECT MIN(id) FROM chat_history WHERE user_id=? AND role='user' GROUP BY conversation) "
        "ORDER BY conversation DESC",
        (user_id,),
    ).fetchall()
    return [
        {"id": row["conversation"], "title": row["content"].strip().split("\n")[0][:80], "started": row["timestamp"]}
        for row in rows
    ]


def count_user_rows(conn, user_id):
    return conn.execute("SELECT COUNT(*) FROM chat_history WHERE user_id=?", (user_id,)).fetchone()[0]


def claim_chat_request(conn, user_id, request_id):
    inserted = conn.execute("INSERT OR IGNORE INTO chat_requests VALUES (?, ?)", (user_id, request_id))
    if inserted.rowcount != 1:
        conn.rollback()
        return False
    conn.commit()
    return True


def delete_conversation_rows(conn, user_id, conversation):
    conn.execute("DELETE FROM chat_history WHERE user_id=? AND conversation=?", (user_id, conversation))
    conn.commit()


def clear_all_history(conn):
    conn.execute("DELETE FROM chat_history")
    conn.commit()


def clear_user_history(conn, user_id):
    conn.execute("DELETE FROM chat_history WHERE user_id=?", (user_id,))
    conn.execute("DELETE FROM chat_requests WHERE user_id=?", (user_id,))
    conn.commit()
