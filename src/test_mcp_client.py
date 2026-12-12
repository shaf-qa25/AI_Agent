
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(PROJECT_ROOT / "src" / "mcp_server.py")],
    env=None,
)


async def main():

    print("\nConnecting to MCP Server...")

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            print("\nMCP Connection Successful!")

            # 1. Discover Tools
            tools = await session.list_tools()

            print("\nAvailable Tools:")
            for tool in tools.tools:
                print("-", tool.name)

            # 2. Discover Resources
            resources = await session.list_resources()

            print("\nAvailable Resources:")
            for resource in resources.resources:
                print("-", resource.uri)

            # 3. Discover Prompts
            prompts = await session.list_prompts()

            print("\nAvailable Prompts:")
            for prompt in prompts.prompts:
                print("-", prompt.name)

            # 4. Get Employee Policy Prompt
            print("\nTesting Employee Policy Prompt...")

            result = await session.get_prompt(
                "employee_policy_assistant",
                arguments={
                    "question": "How many annual leaves do employees get?"
                }
            )

            for message in result.messages:
                print("\nPrompt Role:", message.role)
                print("Prompt Content:", message.content.text)

            print("\nMCP Prompt Test Completed!")


if __name__ == "__main__":
    asyncio.run(main())
