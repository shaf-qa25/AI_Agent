
import os
import re

from embeddings import extract_tokens


class ContextCompressor:

    def __init__(self, cross_encoder_model=None):

        self.model = cross_encoder_model

        self.lightweight = (
            os.getenv("AI_LIGHTWEIGHT_MODE", "false").lower() == "true"
        )

        self.max_sentences_per_result = 5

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

    def _lexical_score(self, query, sentence):

        query_tokens = set(
            extract_tokens(query, remove_stopwords=True)
        )

        sentence_tokens = set(
            extract_tokens(sentence, remove_stopwords=True)
        )

        if not query_tokens or not sentence_tokens:
            return 0.0

        return (
            len(query_tokens.intersection(sentence_tokens))
            / len(query_tokens)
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

        if self.lightweight or self.model is None:

            scores = [
                self._lexical_score(
                    query,
                    item["sentence"]
                )
                for item in sentence_candidates
            ]

        else:

            pairs = [
                [query, item["sentence"]]
                for item in sentence_candidates
            ]

            scores = self.model.predict(
                pairs,
                show_progress_bar=False
            )

        for item, score in zip(sentence_candidates, scores):
            item["score"] = float(score)

        grouped_candidates = {}

        for item in sentence_candidates:

            result_index = item["result_index"]

            grouped_candidates.setdefault(
                result_index, []
            ).append(item)

        selected_lookup = {}

        for result_index, candidates in grouped_candidates.items():

            ranked_sentences = sorted(
                candidates,
                key=lambda item: item["score"],
                reverse=True
            )

            top_sentences = ranked_sentences[:max_sentences]

            for item in top_sentences:

                key = (
                    item["result_index"],
                    item["sentence_index"]
                )

                selected_lookup[key] = item["sentence"]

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

        selected_count = sum(
            len(self._split_sentences(result["document"]))
            for result in compressed_results
        )

        print("\n--- Context Compression Summary ---")
        print(f"Original sentences: {len(sentence_candidates)}")
        print(f"Preserved sentences: {selected_count}")
        print(f"Original chunks: {len(results)}")
        print(f"Compressed chunks: {len(compressed_results)}")

        if requirement_query:
            print("Requirement preservation: Enabled")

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

        for result in compressed_results:

            print("\nSource:", result["metadata"]["source"])
            print("Page:", result["metadata"]["page"])
            print("Content:", result["document"])
