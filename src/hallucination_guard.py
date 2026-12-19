    
class HallucinationGuard:

    def __init__(
        self,
        min_rerank_score=-1.0,
        max_cosine_distance=0.80,
        min_relevant_chunks=1
    ):

        self.min_rerank_score = min_rerank_score
        self.max_cosine_distance = max_cosine_distance
        self.min_relevant_chunks = min_relevant_chunks

        self.fallback_response = (
            "I couldn't find sufficient relevant information "
            "in the available company documents to answer "
            "this question reliably."
        )

    def validate_retrieval(self, results):

        if not results:
            return {
                "is_sufficient": False,
                "reason": "No documents retrieved.",
                "relevant_chunks": 0
            }

        relevant_results = []

        for result in results:

            rerank_score = result.get("rerank_score")
            cosine_distance = result.get("cosine_distance")

            # Rerank score must be available.
            if rerank_score is None:
                continue

            # Reject results below the configured threshold.
            if rerank_score < self.min_rerank_score:
                continue

            # Reject results outside the semantic distance limit
            # when cosine distance and threshold are available.
            if (
                self.max_cosine_distance is not None
                and cosine_distance is not None
                and cosine_distance > self.max_cosine_distance
            ):
                continue

            relevant_results.append(result)

        is_sufficient = (
            len(relevant_results) >= self.min_relevant_chunks
        )

        return {
            "is_sufficient": is_sufficient,
            "reason": (
                "Relevant evidence found."
                if is_sufficient
                else "Insufficient relevant evidence."
            ),
            "relevant_chunks": len(relevant_results),
            "results": relevant_results
        }

    def get_fallback_response(self):

        return self.fallback_response

if __name__ == "__main__":

    guard = HallucinationGuard(
        min_rerank_score=-1.0
    )

    # Test 1: Relevant evidence
    relevant_results = [
        {
            "rerank_score": 2.5,
            "cosine_distance": 0.25,
            "document": "Employees receive 18 days of annual leave."
        }
    ]

    # Test 2: Irrelevant evidence
    irrelevant_results = [
        {
            "rerank_score": -3.5,
            "cosine_distance": 0.90,
            "document": "Company office location details."
        }
    ]

    # Test 3: Empty evidence
    empty_results = []

    for name, results in [
        ("Relevant", relevant_results),
        ("Irrelevant", irrelevant_results),
        ("Empty", empty_results)
    ]:

        validation = guard.validate_retrieval(results)

        print(f"\n--- {name} Test ---")
        print("Sufficient:", validation["is_sufficient"])
        print("Reason:", validation["reason"])
