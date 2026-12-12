
import sys
from pathlib import Path
from contextlib import redirect_stdout

import pymupdf
from mcp.server.fastmcp import FastMCP

with redirect_stdout(sys.stderr):
    from langchain_tools import (
        search_company_policies,
        list_available_documents
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent

POLICY_PDF = (
    PROJECT_ROOT / "data" / "AICompany_Employee_Policy.pdf"
)

mcp = FastMCP("Company Knowledge Assistant")


# MCP Tool 1
@mcp.tool()
def search_company_policies_mcp(query: str) -> str:
    """Search company policy documents."""

    with redirect_stdout(sys.stderr):
        return search_company_policies.invoke(
            {"query": query}
        )


# MCP Tool 2
@mcp.tool()
def list_available_documents_mcp() -> str:
    """List available company documents."""

    with redirect_stdout(sys.stderr):
        return list_available_documents.invoke({})


# MCP Resource
@mcp.resource("company://policies/employee-handbook")
def get_employee_handbook() -> str:
    """Read the complete employee policy handbook."""

    if not POLICY_PDF.exists():
        return "Employee policy document not found."

    with pymupdf.open(POLICY_PDF) as document:
        pages = []

        for page_number, page in enumerate(document, start=1):
            pages.append(
                f"Page {page_number}\n{page.get_text()}"
            )

    return "\n\n".join(pages)


# MCP Prompt
@mcp.prompt()
def employee_policy_assistant(question: str) -> str:
    """
    Generate a reusable prompt for answering employee policy questions.
    """

    return f"""
You are an AI Company Employee Policy Assistant.

Answer the employee's question using only the
company policy context provided to you.

Rules:
1. Give accurate and concise answers.
2. Do not invent company policies.
3. If information is unavailable, clearly say so.
4. Mention relevant policy details when available.

Employee Question:
{question}

Company Policy Context:
Retrieve relevant information using the available
company policy resources or tools before answering.
"""


if __name__ == "__main__":
    mcp.run(transport="stdio")
