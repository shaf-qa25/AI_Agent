
import hashlib
import os
import threading

import psycopg
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from embeddings import LIGHTWEIGHT_MODEL_ID


class VectorStore:

    EMBEDDING_DIM = 384
    CONNECT_TIMEOUT_SECONDS = 10
    SPARSE_ZERO_THRESHOLD = 50
    DENSE_LEGACY_MODEL_ID = "dense-384"

    def __init__(
        self,
        collection_name="company_documents",
        embedding_model=None
    ):

        load_dotenv()

        self.database_url = os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError(
                "DATABASE_URL environment variable is missing."
            )

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self._conn = None
        self._lock = threading.Lock()

        self._initialize_database()

    def _open_connection(self):
        conn = psycopg.connect(
            self.database_url,
            connect_timeout=self.CONNECT_TIMEOUT_SECONDS
        )
        register_vector(conn)
        return conn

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
        with self._lock:
            self._close_connection_unlocked()

    def _run_in_transaction(self, operation):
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

    @staticmethod
    def _is_sparse_embedding(embedding):
        if hasattr(embedding, "to_list"):
            values = embedding.to_list()
        elif hasattr(embedding, "tolist"):
            values = embedding.tolist()
        else:
            values = embedding
        zero_count = sum(1 for value in values if value == 0.0)
        return zero_count > VectorStore.SPARSE_ZERO_THRESHOLD

    @staticmethod
    def _models_compatible(recorded_model, requested_model):
        if recorded_model == requested_model:
            return True
        if recorded_model == VectorStore.DENSE_LEGACY_MODEL_ID:
            return requested_model != LIGHTWEIGHT_MODEL_ID
        if requested_model == VectorStore.DENSE_LEGACY_MODEL_ID:
            return recorded_model != LIGHTWEIGHT_MODEL_ID
        return False

    def _detect_existing_embedding_model(self, conn):
        rows = conn.execute("""
            SELECT embedding, metadata ->> 'embedding_model'
            FROM company_document_chunks
            WHERE collection_name = %s;
        """, (
            self.collection_name,
        )).fetchall()

        if not rows:
            return None

        detected_kinds = set()
        recorded_models = set()

        for embedding, meta_model in rows:
            if meta_model:
                recorded_models.add(meta_model)
            kind = (
                LIGHTWEIGHT_MODEL_ID
                if self._is_sparse_embedding(embedding)
                else self.DENSE_LEGACY_MODEL_ID
            )
            detected_kinds.add(kind)

        if len(detected_kinds) > 1:
            raise ValueError(
                f"Collection '{self.collection_name}' already contains mixed "
                f"embedding spaces ({sorted(detected_kinds)}). "
                "Refusing to read or write incompatible vectors."
            )

        if len(recorded_models) > 1:
            raise ValueError(
                f"Collection '{self.collection_name}' already contains mixed "
                f"embedding models ({sorted(recorded_models)}). "
                "Refusing to read or write incompatible vectors."
            )

        if recorded_models:
            return next(iter(recorded_models))

        return next(iter(detected_kinds))

    def _ensure_embedding_compatibility(self, conn, embedding_model=None):
        requested = embedding_model or self.embedding_model

        record = conn.execute("""
            SELECT embedding_model, embedding_dim
            FROM vector_store_collections
            WHERE collection_name = %s;
        """, (
            self.collection_name,
        )).fetchone()

        if record is None:
            detected = self._detect_existing_embedding_model(conn)
            model_to_record = detected or requested
            if model_to_record is not None:
                conn.execute("""
                    INSERT INTO vector_store_collections
                    (collection_name, embedding_model, embedding_dim)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (collection_name) DO NOTHING;
                """, (
                    self.collection_name,
                    model_to_record,
                    self.EMBEDDING_DIM
                ))
            recorded_model = model_to_record
            recorded_dim = self.EMBEDDING_DIM
        else:
            recorded_model, recorded_dim = record

        if recorded_dim != self.EMBEDDING_DIM:
            raise ValueError(
                f"Embedding dimension mismatch for collection "
                f"'{self.collection_name}': expected {recorded_dim}, "
                f"got {self.EMBEDDING_DIM}."
            )

        if requested and recorded_model and not self._models_compatible(
            recorded_model, requested
        ):
            raise ValueError(
                f"Embedding model mismatch for collection "
                f"'{self.collection_name}': stored vectors use "
                f"'{recorded_model}', but current runtime is using "
                f"'{requested}'. Set AI_LIGHTWEIGHT_MODE consistently or "
                "use a separate collection name. Refusing to mix dense and "
                "feature-hashing embeddings."
            )

        return recorded_model

    def get_embedding_model(self):
        return self._run_in_transaction(
            lambda conn: self._ensure_embedding_compatibility(
                conn, self.embedding_model
            )
        )

    def _initialize_database(self):

        def _init(conn):
            conn.execute("""
                CREATE EXTENSION IF NOT EXISTS vector;
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS company_document_chunks (
                    collection_name TEXT NOT NULL,
                    id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    embedding VECTOR(384) NOT NULL,
                    metadata JSONB DEFAULT '{}'::jsonb,
                    PRIMARY KEY (collection_name, id)
                );
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_company_chunks_source
                ON company_document_chunks
                ((metadata ->> 'source'));
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS vector_store_collections (
                    collection_name TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL
                );
            """)

            self._ensure_embedding_compatibility(
                conn, self.embedding_model
            )

        self._run_in_transaction(_init)

        print("Neon PostgreSQL Vector Store initialized!")

    def _generate_ids(self, chunks, metadatas):

        ids = []

        for chunk, metadata in zip(chunks, metadatas):

            source = metadata.get("source", "unknown")
            page = metadata.get("page", 0)
            chunk_index = metadata.get("chunk_index", 0)

            unique_text = (
                f"{source}|{page}|{chunk_index}|{chunk}"
            )

            document_hash = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(f"chunk_{document_hash}")

        return ids

    def _validate_documents(self, chunks, embeddings, metadatas):

        if not chunks:
            raise ValueError("Chunks cannot be empty.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings count must match."
            )

        if len(chunks) != len(metadatas):
            raise ValueError(
                "Chunks and metadata count must match."
            )

        for embedding in embeddings:
            if len(embedding) != 384:
                raise ValueError(
                    "Embedding dimension must be 384."
                )

    def _insert_rows(self, conn, rows):

        if not rows:
            return

        with conn.cursor() as cur:

            cur.executemany("""
                INSERT INTO company_document_chunks
                (collection_name, id, document, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s)

                ON CONFLICT (collection_name, id)
                DO UPDATE SET
                    document = EXCLUDED.document,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata;
            """, rows)

    def _with_embedding_metadata(self, metadatas, embedding_model):
        if not embedding_model:
            return metadatas
        enriched = []
        for metadata in metadatas:
            copy = dict(metadata)
            copy["embedding_model"] = embedding_model
            enriched.append(copy)
        return enriched

    def add_documents(
        self,
        chunks,
        embeddings,
        metadatas=None,
        embedding_model=None
    ):

        if metadatas is None:
            metadatas = [{} for _ in chunks]

        self._validate_documents(
            chunks,
            embeddings,
            metadatas
        )

        effective_model = embedding_model or self.embedding_model
        stored_metadatas = self._with_embedding_metadata(
            metadatas, effective_model
        )
        ids = self._generate_ids(chunks, metadatas)

        rows = [
            (
                self.collection_name,
                doc_id,
                chunk,
                Vector(embedding),
                Jsonb(metadata)
            )
            for doc_id, chunk, embedding, metadata
            in zip(ids, chunks, embeddings, stored_metadatas)
        ]

        def _write(conn):
            self._ensure_embedding_compatibility(conn, effective_model)
            self._insert_rows(conn, rows)

        self._run_in_transaction(_write)

        print(
            f"Successfully stored {len(chunks)} chunks in Neon!"
        )

    def replace_source_documents(
        self,
        source,
        chunks,
        embeddings,
        metadatas,
        embedding_model=None
    ):

        if not source:
            raise ValueError("Source cannot be empty.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings count must match."
            )

        if len(chunks) != len(metadatas):
            raise ValueError(
                "Chunks and metadata count must match."
            )

        if chunks:
            self._validate_documents(
                chunks,
                embeddings,
                metadatas
            )

        if any(
            metadata.get("source") != source
            for metadata in metadatas
        ):
            raise ValueError(
                "All metadata sources must match the target source."
            )

        effective_model = embedding_model or self.embedding_model
        stored_metadatas = self._with_embedding_metadata(
            metadatas, effective_model
        )
        new_ids = self._generate_ids(chunks, metadatas)
        new_id_set = set(new_ids)

        rows = [
            (
                self.collection_name,
                doc_id,
                chunk,
                Vector(embedding),
                Jsonb(metadata)
            )
            for doc_id, chunk, embedding, metadata
            in zip(new_ids, chunks, embeddings, stored_metadatas)
        ]

        def _replace(conn):
            self._ensure_embedding_compatibility(conn, effective_model)

            existing = conn.execute("""
                SELECT id
                FROM company_document_chunks
                WHERE collection_name = %s
                AND metadata ->> 'source' = %s;
            """, (
                self.collection_name,
                source
            )).fetchall()

            old_ids = {row[0] for row in existing}
            stale_ids = list(old_ids - new_id_set)

            self._insert_rows(conn, rows)

            if stale_ids:
                conn.execute("""
                    DELETE FROM company_document_chunks
                    WHERE collection_name = %s
                    AND id = ANY(%s);
                """, (
                    self.collection_name,
                    stale_ids
                ))

            return stale_ids

        stale_ids = self._run_in_transaction(_replace)

        print(
            f"Document '{source}' replaced successfully. "
            f"{len(chunks)} chunks stored; "
            f"{len(stale_ids)} stale chunks removed."
        )

    def delete_by_source(self, source):

        if not source:
            raise ValueError("Source cannot be empty.")

        def _delete(conn):
            result = conn.execute("""
                DELETE FROM company_document_chunks
                WHERE collection_name = %s
                AND metadata ->> 'source' = %s;
            """, (
                self.collection_name,
                source
            ))
            return result.rowcount

        return self._run_in_transaction(_delete)

    def search(
        self,
        query_embedding,
        top_k=3,
        source=None,
        embedding_model=None
    ):

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if len(query_embedding) != self.EMBEDDING_DIM:
            raise ValueError(
                f"Query embedding dimension must be {self.EMBEDDING_DIM}."
            )

        effective_model = embedding_model or self.embedding_model

        def _query(conn):
            self._ensure_embedding_compatibility(conn, effective_model)

            if source:
                return conn.execute("""
                    SELECT id, document, metadata,
                           embedding <=> %s AS distance
                    FROM company_document_chunks
                    WHERE collection_name = %s
                    AND metadata ->> 'source' = %s
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                """, (
                    Vector(query_embedding),
                    self.collection_name,
                    source,
                    Vector(query_embedding),
                    top_k
                )).fetchall()

            return conn.execute("""
                SELECT id, document, metadata,
                       embedding <=> %s AS distance
                FROM company_document_chunks
                WHERE collection_name = %s
                ORDER BY embedding <=> %s
                LIMIT %s;
            """, (
                Vector(query_embedding),
                self.collection_name,
                Vector(query_embedding),
                top_k
            )).fetchall()

        rows = self._run_in_transaction(_query)

        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [
                [float(row[3]) for row in rows]
            ]
        }

    def get_all_documents(self, source=None):

        def _fetch(conn):
            if source:
                return conn.execute("""
                    SELECT id, document, metadata
                    FROM company_document_chunks
                    WHERE collection_name = %s
                    AND metadata ->> 'source' = %s;
                """, (
                    self.collection_name,
                    source
                )).fetchall()

            return conn.execute("""
                SELECT id, document, metadata
                FROM company_document_chunks
                WHERE collection_name = %s;
            """, (
                self.collection_name,
            )).fetchall()

        rows = self._run_in_transaction(_fetch)

        return {
            "ids": [row[0] for row in rows],
            "documents": [row[1] for row in rows],
            "metadatas": [row[2] for row in rows]
        }

    def get_collection_count(self):

        def _count(conn):
            result = conn.execute("""
                SELECT COUNT(*)
                FROM company_document_chunks
                WHERE collection_name = %s;
            """, (
                self.collection_name,
            )).fetchone()
            return result[0]

        return self._run_in_transaction(_count)
