
import hashlib
import uuid

import chromadb


class VectorStore:

    def __init__(self, collection_name="company_documents"):

        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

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

    def add_documents(self, chunks, embeddings, metadatas=None):

        if metadatas is None:
            metadatas = [{} for _ in chunks]

        self._validate_documents(
            chunks,
            embeddings,
            metadatas
        )

        ids = self._generate_ids(chunks, metadatas)

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks!")

    def replace_source_documents(
        self,
        source,
        chunks,
        embeddings,
        metadatas
    ):

        if not source:
            raise ValueError("Source cannot be empty.")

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

        existing = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        old_ids = set(existing["ids"])
        new_id_set = set(new_ids)

        # First insert/update all new chunks.
        self.collection.upsert(
            ids=new_ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Delete stale chunks only after successful upsert.
        stale_ids = list(old_ids - new_id_set)

        if stale_ids:
            self.collection.delete(ids=stale_ids)

        print(
            f"Document '{source}' replaced successfully. "
            f"{len(chunks)} chunks stored; "
            f"{len(stale_ids)} stale chunks removed."
        )

    def delete_by_source(self, source):

        if not source:
            raise ValueError("Source cannot be empty.")

        existing = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])

        return len(existing["ids"])

    def search(self, query_embedding, top_k=3, source=None):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.collection.count() == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]]
            }

        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": min(
                top_k,
                self.collection.count()
            )
        }

        if source:
            query_params["where"] = {"source": source}

        return self.collection.query(**query_params)

    def get_all_documents(self, source=None):

        query_params = {
            "include": ["documents", "metadatas"]
        }

        if source:
            query_params["where"] = {"source": source}

        return self.collection.get(**query_params)

    def get_collection_count(self):
        return self.collection.count()
