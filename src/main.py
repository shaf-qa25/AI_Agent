
from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor
from llm import GroqLLM


class CompanyKnowledgeAssistant:

    def __init__(self):

        print("Initializing Company Knowledge Assistant...")

        # STEP 1: Initialize hybrid retrieval
        self.retriever = HybridRetriever(
            source="AICompany_Employee_Policy.pdf"
        )

        # STEP 2: Reuse the already loaded Cross-Encoder
        self.compressor = ContextCompressor(
            cross_encoder_model=self.retriever.reranker.model
        )

        # STEP 3: Initialize Groq LLM
        self.llm = GroqLLM()

        print("Assistant is ready!\n")

    def ask_question(self, question):

        # STEP 1: Retrieve and rerank documents

        results = self.retriever.search(
            query=question,
            top_k=3,
            candidate_k=5
        )

        if not results:

            return (
                "I could not find sufficiently relevant "
                "information in the company documents."
            )

        # STEP 2: Compress retrieved context

        compressed_results = self.compressor.compress(
            query=question,
            results=results,
            max_sentences=5
        )

        if not compressed_results:

            return (
                "I could not find sufficiently relevant "
                "information in the company documents."
            )

        # STEP 3: Construct compressed context

        context_parts = []

        for result in compressed_results:

            metadata = result["metadata"]

            context_parts.append(
                f"""
Source: {metadata['source']}
Page: {metadata['page']}
Content: {result['document']}
"""
            )

        context = "\n".join(context_parts)

        # STEP 4: Generate answer

        answer = self.llm.generate_response(
            question=question,
            context=context
        )

        return answer


if __name__ == "__main__":

    assistant = CompanyKnowledgeAssistant()

    print("Company Knowledge Assistant")
    print("Ask questions about company policies.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Ask your question: ").strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:

            print("Please enter a question.\n")
            continue

        try:

            answer = assistant.ask_question(question)

            print("\nAI Answer:\n")
            print(answer)

            print("\n" + "-" * 60 + "\n")

        except Exception as error:

            print(f"Something went wrong: {error}\n")
