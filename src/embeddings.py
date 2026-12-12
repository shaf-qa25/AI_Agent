
import hashlib
import math
import os
import re


class EmbeddingGenerator:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.lightweight = (
            os.getenv("AI_LIGHTWEIGHT_MODE", "false").lower() == "true"
        )

        self.dimensions = 384
        self.model = None

        if self.lightweight:
            print("Using lightweight feature-hashing embeddings.")
        else:
            from sentence_transformers import SentenceTransformer

            print("Loading embedding model...")
            self.model = SentenceTransformer(model_name)
            print("Embedding model loaded successfully!")

    def _hash_embedding(self, text):

        vector = [0.0] * self.dimensions

        tokens = re.findall(r"\b\w+\b", text.lower())

        for token in tokens:

            digest = hashlib.sha256(
                token.encode("utf-8")
            ).digest()

            index = int.from_bytes(digest[:4], "big") % self.dimensions

            sign = 1.0 if digest[4] % 2 == 0 else -1.0

            vector[index] += sign

        magnitude = math.sqrt(sum(value * value for value in vector))

        if magnitude:
            vector = [value / magnitude for value in vector]

        return vector

    def generate_embedding(self, text):

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        if self.lightweight:
            return self._hash_embedding(text)

        embedding = self.model.encode(
            text,
            show_progress_bar=False
        )

        return embedding.tolist()

    def generate_embeddings(self, texts, batch_size=32):

        if not texts:
            return []

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values.")

        if self.lightweight:
            return [
                self._hash_embedding(text)
                for text in texts
            ]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings.tolist()
