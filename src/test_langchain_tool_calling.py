
from langchain_llm import LangChainLLM
from langchain_tools import (
    search_company_policies,
    list_available_documents
)


class LangChainToolCaller:

    def __init__(self):

        self.llm = LangChainLLM().llm

        self.tools = [
            search_company_policies,
            list_available_documents
        ]

        self.llm_with_tools = self.llm.bind_tools(
            self.tools
        )

    def test_tool_call(self, question):

        response = self.llm_with_tools.invoke(question)

        if response.tool_calls:

            print("\nLLM requested tool calls:\n")

            for tool_call in response.tool_calls:

                print("Tool Name:", tool_call["name"])
                print("Arguments:", tool_call["args"])
                print("Tool Call ID:", tool_call["id"])

        else:

            print("\nNo tool call requested.")
            print("LLM Response:", response.content)


if __name__ == "__main__":

    caller = LangChainToolCaller()

    while True:

        question = input("\nAsk something: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        caller.test_tool_call(question)
