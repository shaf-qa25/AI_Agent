# embedding ko test krna h yha se


from embeddings import EmbeddingGenerator

generator = EmbeddingGenerator()

text = "Employees can apply for annual leave."

embedding = generator.generate_embedding(text)

print("Embedding generated successfully!")
print("Dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
