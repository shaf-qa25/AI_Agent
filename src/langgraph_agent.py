
import sqlite3
from pathlib import Path
from typing import Annotated
from typing_extensions import TypedDict

from langchain.messages import HumanMessage
from langchain_core.messages import BaseMessage

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_llm import LangChainLLM

from langchain_tools import (
    search_company_policies,
    list_available_documents
)


# 1. Define graph state

class AgentState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]


# 2. Initialize LLM and tools

llm = LangChainLLM().llm

tools = [
    search_company_policies,
    list_available_documents
]

llm_with_tools = llm.bind_tools(tools)


# 3. Define LLM node

def chatbot(state: AgentState):

    system_message = {
        "role": "system",
        "content": (
            "You are a company knowledge assistant. "

            "Use conversation history only to understand "
            "follow-up questions and references. "

            "For every question about company policies, "
            "you MUST use the search_company_policies tool, "
            "including follow-up questions. "

            "Use retrieved document content as the only "
            "source of company policy facts. "

            "Never add assumptions, examples, requirements "
            "or permissions that are not explicitly supported "
            "by retrieved documents. "

            "Preserve qualifiers such as may, must, "
            "preferably and normally. "

            "If information is unavailable, clearly say so. "
            "For general conversation, answer directly."
        )
    }

    messages = [
        system_message,
        *state["messages"]
    ]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


# 4. Build graph

graph_builder = StateGraph(AgentState)

graph_builder.add_node("chatbot", chatbot)

graph_builder.add_node(
    "tools",
    ToolNode(tools)
)

graph_builder.add_edge(
    START,
    "chatbot"
)

graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition
)

graph_builder.add_edge(
    "tools",
    "chatbot"
)


# 5. Setup SQLite persistent memory

database_path = (
    Path(__file__).resolve().parent.parent
    / "agent_memory.sqlite"
)

connection = sqlite3.connect(
    str(database_path),
    check_same_thread=False
)

memory = SqliteSaver(connection)

memory.setup()


# 6. Compile graph with persistent memory

agent = graph_builder.compile(
    checkpointer=memory
)


# 7. Run agent

if __name__ == "__main__":

    print("\nLangGraph Agent with SQLite Memory Ready!")
    print("Type 'exit' to quit.\n")

    config = {
        "configurable": {
            "thread_id": "company_assistant_session_1"
        }
    }

    try:

        while True:

            question = input("Ask something: ").strip()

            if question.lower() == "exit":
                print("Goodbye!")
                break

            if not question:
                continue

            try:

                result = agent.invoke(
                    {
                        "messages": [
                            HumanMessage(content=question)
                        ]
                    },
                    config=config
                )

                final_message = result["messages"][-1]

                print("\nFinal Answer:\n")
                print(final_message.content)

                print("\n" + "-" * 60)

            except Exception as error:

                print(f"\nAgent failed: {error}")

    finally:

        connection.close()
