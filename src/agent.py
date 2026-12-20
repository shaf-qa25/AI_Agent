
import json
import os
import re
import threading

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    Groq,
    RateLimitError
)

from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor
from agent_tools import CompanyKnowledgeTools

from hallucination_guard import HallucinationGuard
from answer_verifier import AnswerVerifier


class AgentToolCaller:

    def __init__(
        self,
        model=None,
        max_tool_rounds=2,
        max_tool_retries=3,
        retriever=None,
        compressor=None,
        company_tools=None
    ):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env file."
            )

        self.client = Groq(
            api_key=api_key,
            timeout=30.0,
            max_retries=0
        )

        self.model = (
            model
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-20b"
        )

        print("Initializing Hybrid Retriever...")

        self.retriever = (
            retriever
            if retriever is not None
            else HybridRetriever(source=None)
        )

        print("Initializing Context Compressor...")

        self.compressor = (
            compressor
            if compressor is not None
            else ContextCompressor(
                cross_encoder_model=self.retriever.reranker.model
            )
        )

        print("Initializing Company Knowledge Tools...")

        self.company_tools = (
            company_tools
            if company_tools is not None
            else CompanyKnowledgeTools(
                retriever=self.retriever,
                compressor=self.compressor
            )
        )

        self.max_tool_rounds = max_tool_rounds
        self.max_tool_retries = max_tool_retries

        self.conversation_histories = {}
        self.last_sources_by_session = {}
        self.last_sources = []

        self._session_locks = {}
        self._session_locks_guard = threading.Lock()

        is_lightweight = (
            getattr(self.retriever.reranker, "lightweight", False)
            or getattr(self.retriever, "lightweight", False)
        )

        if is_lightweight:
            self.hallucination_guard = HallucinationGuard(
                min_rerank_score=0.25,
                max_cosine_distance=None,
                min_relevant_chunks=1
            )
        else:
            self.hallucination_guard = HallucinationGuard(
                min_rerank_score=-5.0,
                max_cosine_distance=0.80,
                min_relevant_chunks=1
            )

        self.answer_verifier = AnswerVerifier(
            model=self.model
        )

        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_company_policies",
                    "description": (
                        "Search company documents and policies "
                        "to find relevant information."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "Question or search query "
                                    "for company documents."
                                )
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        ]

    # ==================================================
    # 1. SESSION LOCK
    # ==================================================

    def _get_session_lock(self, session_id):

        with self._session_locks_guard:

            if session_id not in self._session_locks:

                self._session_locks[session_id] = (
                    threading.Lock()
                )

            return self._session_locks[session_id]

    # ==================================================
    # 2. SOURCE EXTRACTION
    # ==================================================

    def _extract_sources(self, context):

        sources = []

        pattern = (
            r"Source:\s*(.+?)\s*\n"
            r"Page:\s*(\d+)"
        )

        matches = re.findall(pattern, context)

        for source, page in matches:

            item = {
                "source": source.strip(),
                "page": int(page)
            }

            if item not in sources:
                sources.append(item)

        self.last_sources = sources

        return sources

    # ==================================================
    # 3. FILTER SOURCES USED IN FINAL ANSWER
    # ==================================================

    def _filter_sources_used_in_answer(self, answer):

        used_sources = []

        pattern = (
            r"\[Source:\s*(.+?),\s*page\s*(\d+)\]"
        )

        citations = re.findall(
            pattern,
            answer,
            flags=re.IGNORECASE
        )

        for source, page in citations:

            item = {
                "source": source.strip(),
                "page": int(page)
            }

            if item not in used_sources:
                used_sources.append(item)

        return used_sources

    # ==================================================
    # 4. FORMAT EVIDENCE
    # ==================================================

    def _format_evidence(self, results):

        evidence_blocks = []

        for index, result in enumerate(results):

            metadata = result.get("metadata", {})

            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")

            document = result.get("document", "")

            if not document:
                continue

            block = (
                f"Evidence ID: E{index + 1}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {document}"
            )

            evidence_blocks.append(block)

        return "\n\n".join(evidence_blocks)

    # ==================================================
    # 5. SEARCH COMPANY DOCUMENTS
    # ==================================================

    def search_company_policies(self, query):

        last_error = None

        for attempt in range(self.max_tool_retries):

            try:

                result = (
                    self.company_tools
                    .search_company_policies_with_evidence(query)
                )

                if not isinstance(result, dict):

                    raise ValueError(
                        "Invalid response from company search tool."
                    )

                return result

            except Exception as error:

                last_error = error

                print(
                    f"Search attempt {attempt + 1} failed: {error}"
                )

        return {
            "status": "error",
            "message": str(last_error),
            "results": []
        }

    # ==================================================
    # 6. GENERATE GROUNDED ANSWER
    # ==================================================

    def generate_final_answer(self, question, context):

        system_prompt = """
You are an AI Company Knowledge Assistant.

Your task is to answer questions using ONLY the
provided document evidence.

STRICT RULES:

1. Never use outside knowledge.
2. Never invent company policies, dates, numbers,
   eligibility rules, or other facts.
3. Every factual statement must be supported by evidence.
4. If the documents do not contain the requested
   information, clearly say so.
5. Use clear and concise language.
6. Use headings, bullets, or tables when useful.
7. Do not generate source citations yourself.
   The verification system will attach citations.
8. If documents contain different values for the same
   policy, report both values without choosing one.
9. Do not assume one document is more authoritative
   unless the evidence explicitly establishes that.
10. Do not add conclusions that are not directly
    supported by the evidence.
"""

        user_prompt = f"""
Question:
{question}

Retrieved Evidence:
{context}

Answer the question using only the retrieved evidence.
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0
        )

        return (
            response.choices[0].message.content
            or ""
        )

    # ==================================================
    # 7. VERIFY ANSWER + CONFLICT DETECTION
    # ==================================================

    def verify_generated_answer(self, answer, evidence):

        verification = self.answer_verifier.verify(
            answer=answer,
            evidence=evidence
        )

        print("\nAnswer Verification:")

        print(
            "Supported claims:",
            verification.get("supported_count", 0)
        )

        print(
            "Unsupported claims:",
            verification.get("unsupported_count", 0)
        )

        print(
            "Detected conflicts:",
            verification.get("conflict_count", 0)
        )

        # Print unsupported claims for debugging.

        unsupported_claims = verification.get(
            "unsupported_claims",
            []
        )

        if unsupported_claims:

            print("\nUnsupported Claims:")

            for claim in unsupported_claims:
                print(f"- {claim}")

        # Print detected conflicts.

        conflicts = verification.get("conflicts", [])

        if conflicts:

            print("\nDetected Policy Conflicts:")

            for conflict in conflicts:

                print(
                    f"\nTopic: {conflict.get('topic')}"
                )

                for statement in conflict.get("statements", []):

                    print(
                        f"- {statement['source']} "
                        f"(Page {statement['page']}): "
                        f"{statement['quote']}"
                    )

        # Print claim-level attribution.

        attributions = verification.get(
            "claim_attributions",
            []
        )

        if attributions:

            print("\nClaim-level source attribution:")

            for attribution in attributions:

                print(
                    f"- {attribution.get('claim')} "
                    f"-> {attribution.get('evidence_ids')}"
                )

        return verification.get(
            "verified_answer",
            "I couldn't verify sufficient information "
            "in the available documents to answer reliably."
        )

    # ==================================================
    # 8. HALLUCINATION GUARD + GROUNDED GENERATION
    # ==================================================

    def _generate_grounded_answer(
        self,
        question,
        retrieved_results
    ):

        validation = (
            self.hallucination_guard
            .validate_retrieval(retrieved_results)
        )

        if not validation.get("is_sufficient"):

            print("\nHallucination Guard:")
            print(validation.get("reason"))

            return (
                "I couldn't find sufficient relevant information "
                "in the available company documents to answer "
                "this question reliably."
            )

        validated_results = validation.get("results", [])

        if not validated_results:

            return (
                "I couldn't find sufficient relevant information "
                "in the available company documents to answer "
                "this question reliably."
            )

        context = self._format_evidence(validated_results)

        if not context.strip():

            return (
                "I couldn't find sufficient relevant information "
                "in the available company documents to answer "
                "this question reliably."
            )

        self._extract_sources(context)

        print("\nGenerating grounded answer...")

        answer = self.generate_final_answer(
            question=question,
            context=context
        )

        if not answer.strip():

            return (
                "I couldn't generate a reliable answer "
                "from the available documents."
            )

        print("\nVerifying generated answer...")

        verified_answer = self.verify_generated_answer(
            answer=answer,
            evidence=validated_results
        )

        return verified_answer

    # ==================================================
    # 9. EXECUTE AGENT TOOLS
    # ==================================================

    def _execute_tool(self, tool_name, arguments):

        if tool_name == "search_company_policies":

            query = arguments.get("query", "").strip()

            if not query:

                return {
                    "status": "error",
                    "message": "Search query cannot be empty.",
                    "results": []
                }

            return self.search_company_policies(query)

        return {
            "status": "error",
            "message": f"Unknown tool: {tool_name}",
            "results": []
        }

    # ==================================================
    # 10. NORMAL RUN METHOD
    # ==================================================

    def run(self, question, session_id="default"):

        result = self.run_with_metadata(
            question=question,
            session_id=session_id
        )

        return result["answer"]

    # ==================================================
    # 11. RUN AND RETURN ANSWER + SOURCES ATOMICALLY
    # ==================================================

    def run_with_metadata(self, question, session_id="default"):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        question = question.strip()
        session_id = session_id.strip()

        session_lock = self._get_session_lock(session_id)

        with session_lock:

            previous_last_sources = list(self.last_sources)
            previous_session_sources = [
                dict(source)
                for source in self.last_sources_by_session.get(
                    session_id,
                    []
                )
            ]

            try:
                answer = self._run_session(
                    question=question,
                    session_id=session_id
                )
            except (RateLimitError, APITimeoutError, APIConnectionError):
                # Preserve previously completed source metadata on transient
                # upstream Groq failures.
                self.last_sources = previous_last_sources
                self.last_sources_by_session[session_id] = (
                    previous_session_sources
                )
                raise

            sources = [
                dict(source)
                for source in self.last_sources_by_session.get(
                    session_id,
                    []
                )
            ]

            return {
                "answer": answer,
                "sources": sources,
                "session_id": session_id
            }

    # ==================================================
    # 12. SESSION EXECUTION
    # ==================================================

    def _run_session(self, question, session_id):

        self.last_sources = []
        self.last_sources_by_session[session_id] = []

        retrieved_results = []
        search_attempted = False

        conversation_history = (
            self.conversation_histories.setdefault(
                session_id,
                []
            )
        )

        messages = [
            {
                "role": "system",
                "content": """
You are an AI Company Knowledge Agent.

You have access to the search_company_policies tool.

Instructions:

1. Use the search tool for company-related questions.
2. Do not answer company-policy questions using
   your own knowledge.
3. Search the documents when relevant.
4. After receiving search results, use them to
   formulate the answer.
5. Never invent information if evidence is missing.
6. Search the documents at most once per user question.
"""
            }
        ]

        messages.extend(conversation_history[-6:])

        messages.append({
            "role": "user",
            "content": question
        })

        # ------------------------------------------
        # TOOL CALLING ROUNDS
        # ------------------------------------------

        for round_number in range(self.max_tool_rounds):

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                    temperature=0
                )
            except BadRequestError as error:
                if "tool_use_failed" in str(error):
                    print(
                        "\nTool call validation failed; "
                        "falling back to direct document search."
                    )
                    break
                raise

            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls

            if not tool_calls:
                break

            messages.append(
                assistant_message.model_dump(
                    exclude_none=True
                )
            )

            for tool_call in tool_calls:

                tool_name = tool_call.function.name

                try:

                    arguments = json.loads(
                        tool_call.function.arguments
                    )

                except (json.JSONDecodeError, TypeError):

                    tool_result = {
                        "status": "error",
                        "message": "Invalid tool arguments.",
                        "results": []
                    }

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result)
                    })

                    continue

                # ----------------------------------
                # PREVENT DUPLICATE SEARCH CALLS
                # ----------------------------------

                if (
                    tool_name == "search_company_policies"
                    and search_attempted
                ):

                    print(
                        "\nDuplicate search prevented. "
                        "Search was already executed."
                    )

                    tool_result = {
                        "status": "success",
                        "message": (
                            "Search already executed for this request. "
                            "Use the previous search results."
                        ),
                        "results": []
                    }

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result)
                    })

                    continue

                if tool_name == "search_company_policies":
                    search_attempted = True

                # ----------------------------------
                # EXECUTE TOOL
                # ----------------------------------

                print(f"\nExecuting tool: {tool_name}")

                tool_result = self._execute_tool(
                    tool_name,
                    arguments
                )

                if (
                    tool_name == "search_company_policies"
                    and tool_result.get("status") == "success"
                ):

                    retrieved_results.extend(
                        tool_result.get("results", [])
                    )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                        default=str
                    )
                })

            # Once document search has run, proceed directly to
            # grounded generation + verification instead of making
            # an extra tool-calling round (saves Groq tokens/latency
            # and prevents hallucinated tool names like open_document).
            if search_attempted:
                break

        # ------------------------------------------
        # FALLBACK SEARCH
        # ------------------------------------------

        if not search_attempted:

            print(
                "\nNo search tool call was made. "
                "Executing fallback document search..."
            )

            tool_result = self.search_company_policies(
                question
            )

            search_attempted = True

            if (
                tool_result.get("status") == "success"
                and isinstance(tool_result.get("results"), list)
            ):

                retrieved_results.extend(
                    tool_result.get("results", [])
                )

        # ------------------------------------------
        # GROUNDED FINAL ANSWER
        # ------------------------------------------

        answer = self._generate_grounded_answer(
            question=question,
            retrieved_results=retrieved_results
        )

        # ------------------------------------------
        # SAVE CONVERSATION HISTORY
        # ------------------------------------------

        conversation_history.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ])

        self.conversation_histories[session_id] = (
            conversation_history[-10:]
        )

        # ------------------------------------------
        # SAVE SESSION-SPECIFIC SOURCES
        # ------------------------------------------

        self.last_sources = (
            self._filter_sources_used_in_answer(answer)
        )

        self.last_sources_by_session[session_id] = (
            self.last_sources.copy()
        )

        return answer


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

def main():

    print("Initializing Company Knowledge Agent...\n")

    agent = AgentToolCaller()

    print("\nCompany Knowledge Agent is ready.")
    print("Type 'exit' to quit.\n")

    while True:

        try:

            question = input("You: ").strip()

            if question.lower() in ["exit", "quit"]:

                print("\nGoodbye!")
                break

            if not question:
                continue

            result = agent.run_with_metadata(question)

            print("\nAssistant:")
            print(result["answer"])

            if result["sources"]:

                print("\nSources used:")

                for source in result["sources"]:

                    print(
                        f"- {source['source']} "
                        f"(Page {source['page']})"
                    )

            print("\n" + "-" * 60 + "\n")

        except KeyboardInterrupt:

            print("\nAgent stopped.")
            break

        except Exception as error:

            print(f"\nAgent Error: {error}\n")


if __name__ == "__main__":
    main()
