
import hashlib
import os

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb


class VectorStore:

    def __init__(self, collection_name="company_documents"):

        self.database_url = os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError(
                "DATABASE_URL environment variable is missing."
            )

        self.collection_name = collection_name

        self._initialize_database()

    def _connect(self):
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def _initialize_database(self):

        with self._connect() as conn:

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

    def add_documents(self, chunks, embeddings, metadatas=None):

        if metadatas is None:
            metadatas = [{} for _ in chunks]

        self._validate_documents(
            chunks,
            embeddings,
            metadatas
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
            in zip(ids, chunks, embeddings, metadatas)
        ]

        with self._connect() as conn:
            self._insert_rows(conn, rows)

        print(
            f"Successfully stored {len(chunks)} chunks in Neon!"
        )

    def replace_source_documents(
        self,
        source,
        chunks,
        embeddings,
        metadatas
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
            in zip(new_ids, chunks, embeddings, metadatas)
        ]

        with self._connect() as conn:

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

        print(
            f"Document '{source}' replaced successfully. "
            f"{len(chunks)} chunks stored; "
            f"{len(stale_ids)} stale chunks removed."
        )

    def delete_by_source(self, source):

        if not source:
            raise ValueError("Source cannot be empty.")

        with self._connect() as conn:

            result = conn.execute("""
                DELETE FROM company_document_chunks
                WHERE collection_name = %s
                AND metadata ->> 'source' = %s;
            """, (
                self.collection_name,
                source
            ))

            deleted_count = result.rowcount

        return deleted_count

    def search(self, query_embedding, top_k=3, source=None):

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if len(query_embedding) != 384:
            raise ValueError(
                "Query embedding dimension must be 384."
            )

        with self._connect() as conn:

            if source:

                rows = conn.execute("""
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

            else:

                rows = conn.execute("""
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

        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [
                [float(row[3]) for row in rows]
            ]
        }

    def get_all_documents(self, source=None):

        with self._connect() as conn:

            if source:

                rows = conn.execute("""
                    SELECT id, document, metadata
                    FROM company_document_chunks
                    WHERE collection_name = %s
                    AND metadata ->> 'source' = %s;
                """, (
                    self.collection_name,
                    source
                )).fetchall()

            else:

                rows = conn.execute("""
                    SELECT id, document, metadata
                    FROM company_document_chunks
                    WHERE collection_name = %s;
                """, (
                    self.collection_name,
                )).fetchall()

        return {
            "ids": [row[0] for row in rows],
            "documents": [row[1] for row in rows],
            "metadatas": [row[2] for row in rows]
        }

    def get_collection_count(self):

        with self._connect() as conn:

            result = conn.execute("""
                SELECT COUNT(*)
                FROM company_document_chunks
                WHERE collection_name = %s;
            """, (
                self.collection_name,
            )).fetchone()

        return result[0]
