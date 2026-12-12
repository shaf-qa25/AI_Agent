
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        print("Loading Cross-Encoder model...")

        self.model = CrossEncoder(
            model_name,
            max_length=512
        )

        print("Cross-Encoder model loaded successfully!")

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

        # STEP 1: Create query-document pairs

        pairs = [
            [query, document]
            for document in documents
        ]

        # STEP 2: Calculate relevance scores

        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # STEP 3: Combine documents with scores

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

        # STEP 4: Sort by relevance

        results.sort(
            key=lambda result: result["rerank_score"],
            reverse=True
        )

        # STEP 5: Return top-K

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

        if not query:

            print("Please enter a question.")

        else:

            results = reranker.rerank(
                query=query,
                documents=documents,
                metadatas=metadatas,
                ids=ids,
                top_k=3
            )

            print("\n--- Cross-Encoder Reranked Results ---\n")

            for index, result in enumerate(results, start=1):

                print(f"Rank: {index}")
                print("ID:", result["id"])
                print("Source:", result["metadata"].get("source"))
                print("Page:", result["metadata"].get("page"))
                print(
                    "Rerank Score:",
                    round(result["rerank_score"], 5)
                )
                print("Content:", result["document"])
                print("-" * 60)
