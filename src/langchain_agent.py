
from langchain_llm import LangChainLLM

from langchain_tools import (
    search_company_policies,
    list_available_documents
)

from langchain.messages import HumanMessage, ToolMessage


class LangChainAgent:

    def __init__(self):

        self.llm = LangChainLLM().llm

        self.tools = [
            search_company_policies,
            list_available_documents
        ]

        self.tool_map = {
            company_tool.name: company_tool
            for company_tool in self.tools
        }

        self.llm_with_tools = self.llm.bind_tools(
            self.tools
        )

    def run(self, question):

        messages = [
            HumanMessage(content=question)
        ]

        max_iterations = 5

        for iteration in range(max_iterations):

            print(f"\n--- Iteration {iteration + 1} ---")

            response = self.llm_with_tools.invoke(messages)

            messages.append(response)

            if not response.tool_calls:

                print("\nAgent completed successfully.")

                return response.content

            for tool_call in response.tool_calls:

                tool_name = tool_call["name"]
                arguments = tool_call["args"]
                tool_call_id = tool_call["id"]

                print(f"\nExecuting tool: {tool_name}")
                print("Arguments:", arguments)

                selected_tool = self.tool_map.get(tool_name)

                if selected_tool is None:

                    tool_result = (
                        f"Error: Unknown tool {tool_name}"
                    )

                else:

                    try:

                        tool_result = selected_tool.invoke(
                            arguments
                        )

                    except Exception as error:

                        tool_result = (
                            f"Tool execution failed: {str(error)}"
                        )

                print("Tool execution completed.")

                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call_id
                    )
                )

        return (
            "Maximum agent iterations reached. "
            "Unable to complete the request."
        )


if __name__ == "__main__":

    print("Initializing LangChain Agent...\n")

    agent = LangChainAgent()

    print("\nLangChain Agent is ready!")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Ask something: ").strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:
            continue

        try:

            answer = agent.run(question)

            print("\nFinal Answer:\n")
            print(answer)

            print("\n" + "-" * 60)

        except Exception as error:

            print(f"\nAgent failed: {error}")
