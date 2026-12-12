
from langchain.tools import tool

from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor




retriever = HybridRetriever(
    source="AICompany_Employee_Policy.pdf"
)

compressor = ContextCompressor(
    cross_encoder_model=retriever.reranker.model
)


@tool
def search_company_policies(query: str) -> str:
    """
    Search company policy documents for information
    about leaves, holidays, remote work and HR rules.
    """

    results = retriever.search(
        query=query,
        top_k=3,
        candidate_k=5
    )

    if not results:
        return "No relevant information found in company documents."

    compressed_results = compressor.compress(
        query=query,
        results=results,
        max_sentences=5
    )

    if not compressed_results:
        return "No relevant information found in company documents."

    output = []

    for result in compressed_results:

        metadata = result["metadata"]

        output.append(
            f"Source: {metadata['source']}\n"
            f"Page: {metadata['page']}\n"
            f"Content: {result['document']}"
        )

    return "\n\n".join(output)


@tool
def list_available_documents() -> str:
    """
    List the documents available in the company knowledge base.
    """

    documents = retriever.metadatas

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


if __name__ == "__main__":

    print("\nAvailable LangChain Tools:\n")

    for company_tool in [
        search_company_policies,
        list_available_documents
    ]:

        print("Tool Name:", company_tool.name)
        print("Description:", company_tool.description)
        print("Input Schema:", company_tool.args_schema.model_json_schema())
        print("-" * 60)
