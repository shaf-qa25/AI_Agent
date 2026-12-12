
class CompanyKnowledgeTools:

    def __init__(self, retriever, compressor):

        self.retriever = retriever
        self.compressor = compressor

    def search_company_policies_with_evidence(self, query):

        # STEP 1: Retrieve relevant documents

        results = self.retriever.search(
            query=query,
            top_k=3,
            candidate_k=5
        )

        if not results:
            return {
                "status": "empty",
                "results": []
            }

        # STEP 2: Compress retrieved context

        compressed_results = self.compressor.compress(
            query=query,
            results=results,
            max_sentences=5
        )

        if not compressed_results:
            return {
                "status": "empty",
                "results": []
            }

        # STEP 3: Preserve evidence and metadata

        return {
            "status": "success",
            "results": compressed_results
        }

    def search_company_policies(self, query):

        # Backward-compatible string response.
        # Useful for MCP and existing callers.

        evidence = self.search_company_policies_with_evidence(query)

        if evidence["status"] != "success":
            return "No relevant information found in company documents."

        output = []

        for result in evidence["results"]:

            metadata = result["metadata"]

            output.append(
                f"Source: {metadata.get('source', 'Unknown')}\n"
                f"Page: {metadata.get('page', 'Unknown')}\n"
                f"Content: {result['document']}"
            )

        return "\n\n".join(output)

    def list_available_documents(self):

        documents = self.retriever.metadatas

        if not documents:
            return "No documents are currently available."

        unique_documents = {}

        for metadata in documents:

            source = metadata.get("source", "Unknown")

            if source not in unique_documents:
                unique_documents[source] = set()

            unique_documents[source].add(
                metadata.get("page")
            )

        output = []

        for source, pages in unique_documents.items():

            valid_pages = sorted(
                page for page in pages
                if page is not None
            )

            output.append(
                f"Document: {source}\n"
                f"Pages indexed: {len(valid_pages)}"
            )

        return "\n\n".join(output)
