
from pathlib import Path

from dotenv import load_dotenv

from document_loader import DocumentLoader
from text_splitter import TextSplitter
from embeddings import EmbeddingGenerator
from vector_store import VectorStore


def ingest_pdf(
    file_path,
    embedding_generator=None,
    vector_store=None
):

    load_dotenv()

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )

    source = file_path.name

    print(f"\nStarting ingestion: {source}")

    # STEP 1: Extract PDF pages
    loader = DocumentLoader()

    pages = loader.load_pdf(str(file_path))

    if not pages:
        raise ValueError("No pages extracted from PDF.")

    # STEP 2: Split pages into chunks
    splitter = TextSplitter(
        chunk_size=200,
        chunk_overlap=40
    )

    chunks = []
    metadatas = []

    for page_data in pages:

        page_chunks = splitter.split_text(
            page_data["text"]
        )

        for chunk_index, chunk in enumerate(page_chunks):

            chunks.append(chunk)

            metadatas.append({
                "source": source,
                "page": page_data["page"],
                "chunk_index": chunk_index
            })

    if not chunks:
        raise ValueError(
            "No text chunks generated. "
            "The PDF may be scanned or empty."
        )

    print(f"Extracted {len(chunks)} chunks.")

    # STEP 3: Generate embeddings in batches
    if embedding_generator is None:
        embedding_generator = EmbeddingGenerator()

    embeddings = embedding_generator.generate_embeddings(
        chunks,
        batch_size=32
    )

    print(f"Generated {len(embeddings)} embeddings.")

    # STEP 4: Replace existing document chunks
    owns_vector_store = vector_store is None
    if owns_vector_store:
        vector_store = VectorStore(
            embedding_model=embedding_generator.model_id
        )

    try:
        vector_store.replace_source_documents(
            source=source,
            chunks=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            embedding_model=embedding_generator.model_id
        )
    finally:
        if owns_vector_store:
            vector_store.close()

    print(f"\nIngestion completed: {source}")

    return {
        "source": source,
        "pages": len(pages),
        "chunks": len(chunks),
        "status": "success"
    }


if __name__ == "__main__":

    pdf_path = input(
        "Enter PDF path: "
    ).strip().strip('"')

    result = ingest_pdf(pdf_path)

    print("\nIngestion Summary:")
    print(result)
