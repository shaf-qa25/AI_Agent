
from embeddings import EmbeddingGenerator
from vector_store import VectorStore


# Initialize embedding model
embedding_generator = EmbeddingGenerator()

# Initialize vector database
vector_store = VectorStore()

# Sample chunks
chunks = [
    "Employees receive 20 annual leaves every year.",
    "The company provides health insurance to all full-time employees.",
    "Employees can work remotely for two days every week."
]

# Generate embeddings
embeddings = [
    embedding_generator.generate_embedding(chunk)
    for chunk in chunks
]

# Metadata
metadatas = [
    {"source": "hr_policy.pdf", "page": 1},
    {"source": "hr_policy.pdf", "page": 2},
    {"source": "hr_policy.pdf", "page": 3}
]

# Store documents
vector_store.add_documents(
    chunks=chunks,
    embeddings=embeddings,
    metadatas=metadatas
)

# Check total stored chunks
print("Total chunks:", vector_store.get_collection_count())

# Search
query = "How many annual leaves do employees get?"

query_embedding = embedding_generator.generate_embedding(query)

results = vector_store.search(
    query_embedding=query_embedding,
    top_k=2
)

print("\nSearch Results:")

for document in results["documents"][0]:
    print("-", document)
