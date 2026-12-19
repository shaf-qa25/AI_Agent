import os
import threading
import uuid

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb


def _serialize_timestamp(value):
    return value.isoformat() if value is not None else None


def _derive_title(text, max_length=60):
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "New chat"
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[:max_length].rstrip() + "..."


class ChatStore:
    """Persistent conversation and message storage backed by PostgreSQL.

    Reuses an existing VectorStore's thread-safe PostgreSQL connection when
    provided (no second connection pool or extra RAM overhead on Render Free).
    """

    CONNECT_TIMEOUT_SECONDS = 10

    def __init__(self, vector_store=None, database_url=None):
        self._vector_store = vector_store
        self._owns_connection = vector_store is None
        self._conn = None
        self._lock = threading.Lock()

        if self._owns_connection:
            load_dotenv()
            self.database_url = database_url or os.getenv("DATABASE_URL")
            if not self.database_url:
                raise ValueError(
                    "DATABASE_URL environment variable is missing."
                )
        else:
            self.database_url = None

        self._initialize_schema()

    def _open_connection(self):
        return psycopg.connect(
            self.database_url,
            connect_timeout=self.CONNECT_TIMEOUT_SECONDS
        )

    def _get_connection(self):
        if self._conn is None or self._conn.closed or self._conn.broken:
            self._close_connection_unlocked()
            self._conn = self._open_connection()
        return self._conn

    def _close_connection_unlocked(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self):
        if self._owns_connection:
            with self._lock:
                self._close_connection_unlocked()

    def _run_in_transaction(self, operation):
        if not self._owns_connection:
            return self._vector_store._run_in_transaction(operation)

        with self._lock:
            last_error = None
            for attempt in range(2):
                try:
                    conn = self._get_connection()
                    with conn.transaction():
                        return operation(conn)
                except (
                    psycopg.OperationalError,
                    psycopg.InterfaceError
                ) as error:
                    last_error = error
                    self._close_connection_unlocked()
                    if attempt == 1:
                        raise
            raise last_error

    def _initialize_schema(self):
        def _init(conn):
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New chat',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    seq BIGSERIAL NOT NULL,
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    status TEXT NOT NULL DEFAULT 'complete'
                        CHECK (status IN ('complete', 'error')),
                    client_request_id TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_conversation_messages_conv_seq
                ON conversation_messages (conversation_id, seq);
            """)

            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                idx_conversation_messages_idempotency
                ON conversation_messages (
                    conversation_id,
                    role,
                    client_request_id
                )
                WHERE client_request_id IS NOT NULL;
            """)

        self._run_in_transaction(_init)

    @staticmethod
    def _row_to_conversation(row):
        return {
            "id": row[0],
            "session_id": row[0],
            "title": row[1],
            "created_at": _serialize_timestamp(row[2]),
            "updated_at": _serialize_timestamp(row[3]),
            "message_count": int(row[4]) if len(row) > 4 else 0
        }

    @staticmethod
    def _row_to_message(row):
        return {
            "id": row[0],
            "conversation_id": row[1],
            "role": row[2],
            "content": row[3],
            "sources": row[4] if isinstance(row[4], list) else [],
            "status": row[5],
            "client_request_id": row[6],
            "created_at": _serialize_timestamp(row[7])
        }

    def create_conversation(self, title="New chat", conversation_id=None):
        conv_id = (conversation_id or str(uuid.uuid4())).strip()
        if not conv_id:
            raise ValueError("Conversation ID cannot be empty.")

        clean_title = _derive_title(title) if title else "New chat"

        def _create(conn):
            row = conn.execute("""
                INSERT INTO conversations (id, title)
                VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE
                    SET updated_at = conversations.updated_at
                RETURNING id, title, created_at, updated_at,
                          (
                              SELECT COUNT(*)
                              FROM conversation_messages m
                              WHERE m.conversation_id = conversations.id
                          ) AS message_count;
            """, (conv_id, clean_title)).fetchone()
            return self._row_to_conversation(row)

        return self._run_in_transaction(_create)

    def ensure_conversation(self, conversation_id, initial_title="New chat"):
        return self.create_conversation(
            title=initial_title or "New chat",
            conversation_id=conversation_id
        )

    def list_conversations(self):
        def _list(conn):
            rows = conn.execute("""
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN conversation_messages m
                    ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.created_at DESC;
            """).fetchall()
            return [self._row_to_conversation(row) for row in rows]

        return self._run_in_transaction(_list)

    def get_conversation(self, conversation_id):
        def _get(conn):
            row = conn.execute("""
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN conversation_messages m
                    ON m.conversation_id = c.id
                WHERE c.id = %s
                GROUP BY c.id;
            """, (conversation_id,)).fetchone()
            return self._row_to_conversation(row) if row else None

        return self._run_in_transaction(_get)

    def get_messages(self, conversation_id):
        def _fetch(conn):
            exists = conn.execute("""
                SELECT 1 FROM conversations WHERE id = %s;
            """, (conversation_id,)).fetchone()
            if not exists:
                return None

            rows = conn.execute("""
                SELECT
                    id,
                    conversation_id,
                    role,
                    content,
                    sources,
                    status,
                    client_request_id,
                    created_at
                FROM conversation_messages
                WHERE conversation_id = %s
                ORDER BY seq ASC;
            """, (conversation_id,)).fetchall()
            return [self._row_to_message(row) for row in rows]

        return self._run_in_transaction(_fetch)

    def save_message(
        self,
        conversation_id,
        role,
        content,
        sources=None,
        status="complete",
        client_request_id=None,
        message_id=None,
        auto_create=False
    ):
        if role not in ("user", "assistant"):
            raise ValueError("Role must be 'user' or 'assistant'.")
        if status not in ("complete", "error"):
            raise ValueError("Status must be 'complete' or 'error'.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        clean_sources = list(sources) if sources else []
        clean_req_id = (
            client_request_id.strip()
            if isinstance(client_request_id, str) and client_request_id.strip()
            else None
        )
        msg_id = (message_id or str(uuid.uuid4())).strip()

        def _save(conn):
            conv = conn.execute("""
                SELECT id, title FROM conversations WHERE id = %s;
            """, (conversation_id,)).fetchone()

            if conv is None:
                if not auto_create:
                    return None
                initial_title = (
                    _derive_title(content) if role == "user" else "New chat"
                )
                conn.execute("""
                    INSERT INTO conversations (id, title)
                    VALUES (%s, %s)
                    ON CONFLICT (id) DO NOTHING;
                """, (conversation_id, initial_title))
                conv_title = initial_title
            else:
                conv_title = conv[1]

            inserted = None
            if clean_req_id is not None:
                existing = conn.execute("""
                    SELECT
                        id,
                        conversation_id,
                        role,
                        content,
                        sources,
                        status,
                        client_request_id,
                        created_at
                    FROM conversation_messages
                    WHERE conversation_id = %s
                      AND role = %s
                      AND client_request_id = %s;
                """, (conversation_id, role, clean_req_id)).fetchone()
                if existing is not None:
                    return self._row_to_message(existing)

                inserted = conn.execute("""
                    INSERT INTO conversation_messages (
                        id,
                        conversation_id,
                        role,
                        content,
                        sources,
                        status,
                        client_request_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (conversation_id, role, client_request_id)
                        WHERE client_request_id IS NOT NULL
                    DO NOTHING
                    RETURNING
                        id,
                        conversation_id,
                        role,
                        content,
                        sources,
                        status,
                        client_request_id,
                        created_at;
                """, (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    Jsonb(clean_sources),
                    status,
                    clean_req_id
                )).fetchone()

                if inserted is None:
                    existing = conn.execute("""
                        SELECT
                            id,
                            conversation_id,
                            role,
                            content,
                            sources,
                            status,
                            client_request_id,
                            created_at
                        FROM conversation_messages
                        WHERE conversation_id = %s
                          AND role = %s
                          AND client_request_id = %s;
                    """, (conversation_id, role, clean_req_id)).fetchone()
                    return (
                        self._row_to_message(existing)
                        if existing is not None
                        else None
                    )
            else:
                inserted = conn.execute("""
                    INSERT INTO conversation_messages (
                        id,
                        conversation_id,
                        role,
                        content,
                        sources,
                        status,
                        client_request_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING
                        id,
                        conversation_id,
                        role,
                        content,
                        sources,
                        status,
                        client_request_id,
                        created_at;
                """, (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    Jsonb(clean_sources),
                    status,
                    None
                )).fetchone()

            if role == "user" and conv_title == "New chat":
                conn.execute("""
                    UPDATE conversations
                    SET title = %s, updated_at = NOW()
                    WHERE id = %s;
                """, (_derive_title(content), conversation_id))
            else:
                conn.execute("""
                    UPDATE conversations
                    SET updated_at = NOW()
                    WHERE id = %s;
                """, (conversation_id,))

            return self._row_to_message(inserted)

        return self._run_in_transaction(_save)

    def delete_conversation(self, conversation_id):
        def _delete(conn):
            result = conn.execute("""
                DELETE FROM conversations WHERE id = %s;
            """, (conversation_id,))
            return result.rowcount > 0

        return self._run_in_transaction(_delete)

    def get_agent_history(self, conversation_id, limit=10):
        messages = self.get_messages(conversation_id)
        if not messages:
            return []
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("status") == "complete"
        ]
        return history[-limit:]
