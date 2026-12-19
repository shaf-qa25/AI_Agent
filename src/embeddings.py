
import hashlib
import math
import os
import re


LIGHTWEIGHT_MODEL_ID = "hash-v1-384"

STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "am", "do", "does", "did", "have", "has", "had", "will", "would",
    "shall", "should", "may", "might", "can", "could", "must",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "about",
    "as", "into", "like", "through", "after", "over", "between", "out",
    "against", "during", "without", "before", "under", "around", "among",
    "and", "or", "but", "if", "while", "then", "so", "than", "too", "very",
    "what", "who", "whom", "whose", "which", "when", "where", "why", "how",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "us", "our", "you", "your", "he", "him", "his", "she", "her",
    "me", "my", "i", "any", "some", "many", "much", "tell", "give", "s", "t"
})


def extract_tokens(text, remove_stopwords=False):

    tokens = re.findall(r"\b\w+\b", text.lower())

    if remove_stopwords:
        filtered = [token for token in tokens if token not in STOPWORDS]
        return filtered if filtered else tokens

    return tokens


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
        self.model_name = model_name
        self.model_id = (
            LIGHTWEIGHT_MODEL_ID if self.lightweight else model_name
        )

        if self.lightweight:
            print("Using lightweight feature-hashing embeddings.")
        else:
            from sentence_transformers import SentenceTransformer

            print("Loading embedding model...")
            self.model = SentenceTransformer(model_name)
            print("Embedding model loaded successfully!")

    def _hash_embedding(self, text, remove_stopwords=False):

        vector = [0.0] * self.dimensions

        tokens = extract_tokens(text, remove_stopwords=remove_stopwords)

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
            return self._hash_embedding(text, remove_stopwords=False)

        embedding = self.model.encode(
            text,
            show_progress_bar=False
        )

        return embedding.tolist()

    def generate_query_embedding(self, text):

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        if self.lightweight:
            return self._hash_embedding(text, remove_stopwords=True)

        return self.generate_embedding(text)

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
