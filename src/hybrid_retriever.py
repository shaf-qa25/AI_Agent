
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from embeddings import EmbeddingGenerator, extract_tokens
from vector_store import VectorStore
from reranker import CrossEncoderReranker


class HybridRetriever:

    POLICY_KEYWORDS = {
        "leave",
        "leaves",
        "attendance",
        "salary",
        "compensation",
        "payroll",
        "remote",
        "hybrid",
        "holiday",
        "holidays",
        "sick",
        "employee",
        "employees",
        "benefits",
        "harassment",
        "retaliation",
        "termination",
        "notice",
        "working",
        "workplace",
        "policy"
    }

    GENERIC_SOURCE_WORDS = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "document",
        "file",
        "pdf",
        "internship",
        "intern",
        "details",
        "report",
        "at"
    }

    def __init__(self, source=None):

        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore(
            embedding_model=self.embedding_generator.model_id
        )
        self.reranker = CrossEncoderReranker()

        self.lightweight = self.embedding_generator.lightweight

        # Explicit source overrides automatic source detection.
        self.source = source

        if self.lightweight:
            # Sparse feature-hashing cosine distances exceed 0.80 even for
            # exact keyword matches (e.g. "Who is Shafqa?"), and lexical
            # rerank scores are in [0.0, 1.0]. Filter by meaningful lexical
            # overlap instead of neural logits/distances.
            self.max_cosine_distance = None
            self.min_rerank_score = 0.25
        else:
            self.max_cosine_distance = 0.80
            self.min_rerank_score = -6.0

        self.documents = []
        self.metadatas = []
        self.ids = []
        self.document_lookup = {}
        self.bm25 = None

        self.available_sources = set()
        self.last_selected_source = None

        self.refresh_index()

    def _tokenize(self, text):

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def _bm25_tokenize(self, text):

        return extract_tokens(
            text,
            remove_stopwords=self.lightweight
        )

    def refresh_index(self):

        data = self.vector_store.get_all_documents(
            source=self.source
        )

        self.documents = data["documents"] or []
        self.metadatas = data["metadatas"] or []
        self.ids = data["ids"] or []

        self.document_lookup = {
            document_id: {
                "document": document,
                "metadata": metadata
            }
            for document_id, document, metadata in zip(
                self.ids,
                self.documents,
                self.metadatas
            )
        }

        self.available_sources = {
            metadata.get("source")
            for metadata in self.metadatas
            if metadata.get("source")
        }

        tokenized_corpus = [
            self._bm25_tokenize(document)
            for document in self.documents
        ]

        self.bm25 = (
            BM25Okapi(tokenized_corpus)
            if tokenized_corpus
            else None
        )

        print(
            f"Hybrid Retriever initialized with "
            f"{len(self.documents)} chunks."
        )

        print("Available sources:")

        for source_name in sorted(self.available_sources):
            print(f"  - {source_name}")

    def _infer_source_filter(self, query):

        # Explicit source always has priority.
        if self.source:
            return self.source

        query_tokens = set(self._tokenize(query))

        # STEP 1: Match meaningful query words with filenames.

        direct_matches = []

        for source_name in self.available_sources:

            filename = Path(source_name).stem.lower()

            source_tokens = set(
                re.findall(r"\b\w+\b", filename)
            )

            meaningful_tokens = (
                source_tokens - self.GENERIC_SOURCE_WORDS
            )

            if query_tokens.intersection(meaningful_tokens):
                direct_matches.append(source_name)

        # Only select a source when there is one clear match.
        if len(direct_matches) == 1:
            return direct_matches[0]

        # Multiple matching sources = ambiguous query.
        if len(direct_matches) > 1:
            return None

        # STEP 2: Detect employee-policy-related questions.

        if query_tokens.intersection(self.POLICY_KEYWORDS):

            policy_sources = [
                source_name
                for source_name in self.available_sources
                if (
                    "policy" in source_name.lower()
                    or "handbook" in source_name.lower()
                )
            ]

            if len(policy_sources) == 1:
                return policy_sources[0]

        # STEP 3: No reliable source match.
        # Fall back to searching across all documents.

        return None

    def search(
        self,
        query,
        top_k=3,
        candidate_k=10,
        diagnostics=False
    ):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or not isinstance(candidate_k, int)
            or top_k <= 0
            or candidate_k <= 0
        ):
            raise ValueError(
                "top_k and candidate_k must be positive integers."
            )

        if not self.documents:
            return []

        # STEP 1: Determine relevant source.

        selected_source = self._infer_source_filter(query)

        self.last_selected_source = selected_source

        if selected_source:
            print(f"\nSource filter applied: {selected_source}")
        else:
            print("\nSource filter: All documents")

        # STEP 2: Semantic Retrieval.

        query_embedding = (
            self.embedding_generator.generate_query_embedding(query)
        )

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=min(candidate_k, len(self.documents)),
            source=selected_source,
            embedding_model=self.embedding_generator.model_id
        )

        semantic_ids = (
            semantic_results["ids"][0]
            if semantic_results["ids"]
            else []
        )

        semantic_distances = (
            semantic_results["distances"][0]
            if semantic_results["distances"]
            else []
        )

        semantic_distance_lookup = dict(
            zip(semantic_ids, semantic_distances)
        )

        semantic_rank_lookup = {
            document_id: rank
            for rank, document_id in enumerate(
                semantic_ids,
                start=1
            )
        }

        # STEP 3: BM25 Retrieval.

        query_tokens = self._bm25_tokenize(query)

        bm25_scores = (
            self.bm25.get_scores(query_tokens)
            if self.bm25 is not None and query_tokens
            else [0.0] * len(self.documents)
        )

        eligible_indices = [
            index
            for index, metadata in enumerate(self.metadatas)
            if (
                selected_source is None
                or metadata.get("source") == selected_source
            )
        ]

        bm25_indices = sorted(
            [
                index
                for index in eligible_indices
                if bm25_scores[index] > 0
            ],
            key=lambda index: bm25_scores[index],
            reverse=True
        )[:candidate_k]

        bm25_ids = [
            self.ids[index]
            for index in bm25_indices
        ]

        bm25_score_lookup = {
            self.ids[index]: float(bm25_scores[index])
            for index in bm25_indices
        }

        bm25_rank_lookup = {
            document_id: rank
            for rank, document_id in enumerate(
                bm25_ids,
                start=1
            )
        }

        # STEP 4: Reciprocal Rank Fusion.

        rrf_scores = {}
        rrf_constant = 60

        for rank, document_id in enumerate(
            semantic_ids,
            start=1
        ):

            rrf_scores[document_id] = (
                rrf_scores.get(document_id, 0)
                + 1 / (rrf_constant + rank)
            )

        for rank, document_id in enumerate(
            bm25_ids,
            start=1
        ):

            rrf_scores[document_id] = (
                rrf_scores.get(document_id, 0)
                + 1 / (rrf_constant + rank)
            )

        combined_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True
        )

        # STEP 5: Candidate Preparation.

        candidates = []

        for document_id in combined_ids:

            cosine_distance = semantic_distance_lookup.get(
                document_id
            )

            if (
                not diagnostics
                and self.max_cosine_distance is not None
                and cosine_distance is not None
                and cosine_distance > self.max_cosine_distance
            ):
                continue

            original = self.document_lookup.get(document_id)

            if not original:
                continue

            candidates.append({
                "id": document_id,
                "document": original["document"],
                "metadata": original["metadata"],
                "cosine_distance": cosine_distance,
                "semantic_rank": semantic_rank_lookup.get(
                    document_id
                ),
                "bm25_score": bm25_score_lookup.get(
                    document_id
                ),
                "bm25_rank": bm25_rank_lookup.get(
                    document_id
                ),
                "rrf_score": rrf_scores[document_id]
            })

        if not candidates:
            return []

        # STEP 6: Cross-Encoder Reranking.

        reranked_results = self.reranker.rerank(
            query=query,
            documents=[
                item["document"]
                for item in candidates
            ],
            metadatas=[
                item["metadata"]
                for item in candidates
            ],
            ids=[
                item["id"]
                for item in candidates
            ],
            top_k=len(candidates)
        )

        candidate_lookup = {
            item["id"]: item
            for item in candidates
        }

        # STEP 7: Final Relevance Filtering.

        final_results = []

        for result in reranked_results:

            original = candidate_lookup.get(result["id"])

            if original is None:
                continue

            result.update({
                "cosine_distance": original["cosine_distance"],
                "semantic_rank": original["semantic_rank"],
                "bm25_score": original["bm25_score"],
                "bm25_rank": original["bm25_rank"],
                "rrf_score": original["rrf_score"]
            })

            if (
                not diagnostics
                and result["rerank_score"] < self.min_rerank_score
            ):
                continue

            final_results.append(result)

            if not diagnostics and len(final_results) >= top_k:
                break

        return final_results


if __name__ == "__main__":

    retriever = HybridRetriever()

    test_queries = [
        "How many annual leave days do employees get?",
        "Who is Shafqa?",
        "Who is Sanyam?",
        "What is Sanyam's CGPA?",
        "Explain Sanyam's CDC-Pipeline project.",
        "Tell me about UIDAI internship."
    ]

    for query in test_queries:

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        results = retriever.search(
            query=query,
            top_k=5,
            candidate_k=10,
            diagnostics=False
        )

        if not results:
            print("No sufficiently relevant documents found.")
            continue

        for index, result in enumerate(results, start=1):

            metadata = result.get("metadata") or {}

            print(f"\nResult: {index}")
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Chunk:", metadata.get("chunk_index"))
            print("Semantic Rank:", result.get("semantic_rank"))
            print("Cosine Distance:", result.get("cosine_distance"))
            print("BM25 Rank:", result.get("bm25_rank"))
            print("BM25 Score:", result.get("bm25_score"))
            print("RRF Score:", result.get("rrf_score"))
            print("Cross-Encoder Score:", result.get("rerank_score"))
            print("Content:", result["document"][:700])
            print("-" * 80)
