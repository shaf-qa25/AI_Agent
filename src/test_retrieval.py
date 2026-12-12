# Ye file actual PDF ke against retrieval test karegi.


from embeddings import EmbeddingGenerator
from vector_store import VectorStore


# Initialize components
embedding_generator = EmbeddingGenerator()
vector_store = VectorStore()

# User question
query = input("Ask a question about company policy: ")

# Convert question into embedding
query_embedding = embedding_generator.generate_embedding(query)

# Retrieve relevant chunks
results = vector_store.search(
    query_embedding=query_embedding,
    top_k=3,
    source="AICompany_Employee_Policy.pdf"
)

# Display retrieved information
print("\nRelevant information:\n")

if not results["documents"][0]:

    print("No relevant information found.")

else:

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"Result {i + 1}")
        print("Source:", metadata["source"])
        print("Page:", metadata["page"])
        print("Distance:", round(distance, 4))
        print("Content:", document)
        print("-" * 50)
