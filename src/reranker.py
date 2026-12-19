
import os

from embeddings import extract_tokens


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        self.lightweight = (
            os.getenv("AI_LIGHTWEIGHT_MODE", "false").lower() == "true"
        )

        self.model = None

        if self.lightweight:
            print("Using lightweight lexical reranker.")
        else:
            from sentence_transformers import CrossEncoder

            print("Loading Cross-Encoder model...")

            self.model = CrossEncoder(
                model_name,
                max_length=512
            )

            print("Cross-Encoder model loaded successfully!")

    def _lexical_score(self, query, document):

        query_tokens = set(
            extract_tokens(query, remove_stopwords=True)
        )

        document_tokens = set(
            extract_tokens(document, remove_stopwords=True)
        )

        if not query_tokens or not document_tokens:
            return 0.0

        overlap = len(query_tokens.intersection(document_tokens))

        return overlap / len(query_tokens)

    def rerank(
        self,
        query,
        documents,
        metadatas,
        ids,
        top_k=3
    ):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not documents:
            return []

        if not (
            len(documents) == len(metadatas) == len(ids)
        ):
            raise ValueError(
                "Documents, metadata and IDs must have equal lengths."
            )

        if self.lightweight:

            scores = [
                self._lexical_score(query, document)
                for document in documents
            ]

        else:

            pairs = [
                [query, document]
                for document in documents
            ]

            scores = self.model.predict(
                pairs,
                show_progress_bar=False
            )

        results = []

        for document, metadata, document_id, score in zip(
            documents,
            metadatas,
            ids,
            scores
        ):

            results.append({
                "id": document_id,
                "document": document,
                "metadata": metadata,
                "rerank_score": float(score)
            })

        results.sort(
            key=lambda result: result["rerank_score"],
            reverse=True
        )

        return results[:top_k]


if __name__ == "__main__":

    from vector_store import VectorStore

    vector_store = VectorStore()

    data = vector_store.get_all_documents(
        source="AICompany_Employee_Policy.pdf"
    )

    documents = data["documents"]
    metadatas = data["metadatas"]
    ids = data["ids"]

    if not documents:

        print("No documents found in the vector database.")

    else:

        reranker = CrossEncoderReranker()

        query = input("\nAsk a question: ").strip()

        if query:

            results = reranker.rerank(
                query=query,
                documents=documents,
                metadatas=metadatas,
                ids=ids,
                top_k=3
            )

            for index, result in enumerate(results, start=1):

                print(f"\nRank: {index}")
                print("Source:", result["metadata"].get("source"))
                print("Score:", result["rerank_score"])
                print("Content:", result["document"])
