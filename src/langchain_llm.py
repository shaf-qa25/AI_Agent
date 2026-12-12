
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os


class LangChainLLM:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env file."
            )

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=api_key,
            temperature=0.2,
            max_tokens=1024
        )

    def generate_response(self, question):

        response = self.llm.invoke(question)

        return response.content


if __name__ == "__main__":

    llm = LangChainLLM()

    response = llm.generate_response(
        "Explain RAG in simple words."
    )

    print("\nLangChain + Groq Response:\n")
    print(response)
