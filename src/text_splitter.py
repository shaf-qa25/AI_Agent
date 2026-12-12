
import re


class TextSplitter:

    def __init__(self, chunk_size=200, chunk_overlap=40):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_long_sentence(self, sentence):

        words = sentence.split()

        if len(words) <= self.chunk_size:
            return [sentence]

        segments = []

        for start in range(0, len(words), self.chunk_size):
            segment = " ".join(
                words[start:start + self.chunk_size]
            )
            segments.append(segment)

        return segments

    def split_text(self, text):

        if not text or not text.strip():
            return []

        paragraphs = [
            paragraph.strip()
            for paragraph in text.splitlines()
            if paragraph.strip()
        ]

        sentences = []

        for paragraph in paragraphs:

            parts = re.split(
                r"(?<=[.!?])\s+",
                paragraph
            )

            for part in parts:

                part = part.strip()

                if part:
                    sentences.extend(
                        self._split_long_sentence(part)
                    )

        chunks = []
        current_words = []

        for sentence in sentences:

            sentence_words = sentence.split()

            if (
                current_words
                and len(current_words) + len(sentence_words)
                > self.chunk_size
            ):

                chunks.append(" ".join(current_words))

                if self.chunk_overlap > 0:
                    current_words = current_words[
                        -self.chunk_overlap:
                    ]
                else:
                    current_words = []

            current_words.extend(sentence_words)

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks


if __name__ == "__main__":

    splitter = TextSplitter()

    sample = """
    Employees receive annual leave every year.
    Employees must submit foreseeable leave requests
    at least five working days in advance.

    Remote work requires manager approval.
    """

    chunks = splitter.split_text(sample)

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print(chunk)
        print("Word count:", len(chunk.split()))
