
import re


class ContextCompressor:

    def __init__(self, cross_encoder_model):

        self.model = cross_encoder_model

        # Number of top-ranked sentences to preserve per chunk.
        self.max_sentences_per_result = 5

        # Important terms that may indicate requirements or criteria.
        self.requirement_patterns = [
            r"\beligib\w*\b",
            r"\bqualif\w*\b",
            r"\bminimum\b",
            r"\bmaximum\b",
            r"\bmarks?\b",
            r"\bpercentage\b",
            r"\bgpa\b",
            r"\bcgpa\b",
            r"\bgrade\b",
            r"\bsemester\b",
            r"\brecognized\b",
            r"\brecognised\b",
            r"\buniversity\b",
            r"\binstitution\b",
            r"\bstudents?\b",
            r"\bgraduates?\b",
            r"\bpost.?graduates?\b",
            r"\bcompleted\b",
            r"\bappeared\b",
            r"\bapply\b",
            r"\bapplication\b",
            r"\bapplicant\b",
            r"\bsubmit\b",
            r"\brequired\b",
            r"\bdocuments?\b",
            r"\bcriteria\b",
            r"\bconditions?\b",
            r"\bmust\b",
            r"\bshould\b"
        ]

        self.requirement_query_patterns = [
            r"\brequirements?\b",
            r"\beligib\w*\b",
            r"\bqualif\w*\b",
            r"\bcriteria\b",
            r"\bconditions?\b",
            r"\bhow to apply\b",
            r"\bapplication process\b",
            r"\bapply\b",
            r"\bdocuments?\b"
        ]

    def _split_sentences(self, text):

        sentences = re.split(
            r'(?<=[.!?])\s+',
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def _is_requirement_query(self, query):

        query = query.lower()

        return any(
            re.search(pattern, query)
            for pattern in self.requirement_query_patterns
        )

    def _contains_requirement_information(self, sentence):

        sentence = sentence.lower()

        return any(
            re.search(pattern, sentence)
            for pattern in self.requirement_patterns
        )

    def compress(self, query, results, max_sentences=5):

        if not results:
            return []

        if max_sentences <= 0:
            raise ValueError(
                "max_sentences must be greater than zero."
            )

        requirement_query = self._is_requirement_query(query)

        sentence_candidates = []

        # STEP 1: Split every retrieved chunk into sentences.

        for result_index, result in enumerate(results):

            sentences = self._split_sentences(
                result["document"]
            )

            for sentence_index, sentence in enumerate(sentences):

                sentence_candidates.append({
                    "result_index": result_index,
                    "sentence_index": sentence_index,
                    "sentence": sentence
                })

        if not sentence_candidates:
            return []

        # STEP 2: Create query-sentence pairs.

        pairs = [
            [query, item["sentence"]]
            for item in sentence_candidates
        ]

        # STEP 3: Calculate CrossEncoder relevance scores.

        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        for item, score in zip(sentence_candidates, scores):

            item["score"] = float(score)

        # STEP 4: Group sentences by their original chunks.

        grouped_candidates = {}

        for item in sentence_candidates:

            result_index = item["result_index"]

            grouped_candidates.setdefault(
                result_index, []
            ).append(item)

        # STEP 5: Select relevant sentences from each chunk.

        selected_lookup = {}

        for result_index, candidates in grouped_candidates.items():

            ranked_sentences = sorted(
                candidates,
                key=lambda item: item["score"],
                reverse=True
            )

            # Keep top-ranked sentences from every retrieved chunk.
            top_sentences = ranked_sentences[:max_sentences]

            for item in top_sentences:

                key = (
                    item["result_index"],
                    item["sentence_index"]
                )

                selected_lookup[key] = item["sentence"]

            # Preserve important requirement-related sentences.
            # These may have low CrossEncoder scores but contain
            # essential eligibility or application information.

            if requirement_query:

                for item in candidates:

                    if self._contains_requirement_information(
                        item["sentence"]
                    ):

                        key = (
                            item["result_index"],
                            item["sentence_index"]
                        )

                        selected_lookup[key] = item["sentence"]

        # STEP 6: Reconstruct compressed chunks in original order.

        compressed_results = []

        for result_index, result in enumerate(results):

            sentences = self._split_sentences(
                result["document"]
            )

            compressed_text = []

            for sentence_index, sentence in enumerate(sentences):

                key = (result_index, sentence_index)

                if key in selected_lookup:

                    compressed_text.append(
                        selected_lookup[key]
                    )

            if compressed_text:

                compressed_result = result.copy()

                compressed_result["document"] = " ".join(
                    compressed_text
                )

                compressed_results.append(compressed_result)

        # STEP 7: Print compression statistics.

        selected_count = sum(
            len(self._split_sentences(result["document"]))
            for result in compressed_results
        )

        print("\n--- Context Compression Summary ---")

        print(
            f"Original sentences: {len(sentence_candidates)}"
        )

        print(
            f"Preserved sentences: {selected_count}"
        )

        print(
            f"Original chunks: {len(results)}"
        )

        print(
            f"Compressed chunks: {len(compressed_results)}"
        )

        if requirement_query:

            print(
                "Requirement preservation: Enabled"
            )

        return compressed_results


if __name__ == "__main__":

    from hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(source=None)

    query = input("\nAsk a question: ").strip()

    if query:

        results = retriever.search(
            query=query,
            top_k=3,
            candidate_k=5
        )

        compressor = ContextCompressor(
            cross_encoder_model=retriever.reranker.model
        )

        compressed_results = compressor.compress(
            query=query,
            results=results,
            max_sentences=5
        )

        print("\n--- Compressed Context ---\n")

        if not compressed_results:

            print("No relevant context found.")

        for result in compressed_results:

            print("Source:", result["metadata"]["source"])
            print("Page:", result["metadata"]["page"])
            print("Content:", result["document"])
            print("-" * 50)
