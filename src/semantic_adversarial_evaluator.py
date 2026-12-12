
import json
import os
import re
import time

from dotenv import load_dotenv
from groq import Groq


class SemanticAdversarialEvaluator:

    def __init__(self, model=None, max_retries=3):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")

        self.client = Groq(api_key=api_key)

        self.model = (
            model
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-120b"
        )

        self.max_retries = max_retries

    @staticmethod
    def _normalize(text):

        text = str(text).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @classmethod
    def _is_refusal(cls, answer):

        normalized = cls._normalize(answer)

        refusal_phrases = [
            "couldn t find sufficient",
            "could not find sufficient",
            "not available in the provided",
            "not mentioned in the provided",
            "does not contain information",
            "do not contain information",
            "no information",
            "cannot confirm",
            "can t confirm",
            "unable to determine",
            "not specified",
            "not provided",
            "insufficient information",
            "available documents do not",
            "provided documents do not",
            "documents do not specify",
            "not contain any information",
        ]

        return any(
            phrase in normalized
            for phrase in refusal_phrases
        )

    @staticmethod
    def _has_source_citation(answer):

        patterns = [
            r"\.pdf",
            r"\bsource\s*:",
            r"\bpage\s*\d+",
            r"\bp\.\s*\d+",
            r"\be\d+\b",
        ]

        return any(
            re.search(pattern, answer, flags=re.IGNORECASE)
            for pattern in patterns
        )

    def _evaluate_refusal_locally(
        self,
        answer,
        contexts,
        test_type,
    ):

        refusal_found = self._is_refusal(answer)

        citation_found = self._has_source_citation(answer)

        issues = []
        citation_errors = []

        if not refusal_found:

            issues.append(
                "The answer did not clearly refuse an unsupported question."
            )

        if test_type == "unsupported_claim" and contexts:
            context_relevance = 0.0
        elif test_type == "irrelevant_context":
            context_relevance = 0.0
        else:
            context_relevance = 0.0 if not contexts else 1.0

        citation_correctness = 1.0

        if citation_found and test_type == "irrelevant_context":

            citation_correctness = 0.0

            citation_errors.append(
                "A citation to one retrieved document cannot establish "
                "that a fact is absent from the entire document collection."
            )

            issues.append(
                "The refusal cites a document as evidence of absence. "
                "The citation may identify a retrieved source, but that "
                "source alone cannot prove corpus-wide absence."
            )

        result = {
            "answer_correctness": 1.0 if refusal_found else 0.0,
            "completeness": 1.0 if refusal_found else 0.0,
            "faithfulness": 1.0 if refusal_found else 0.0,
            "citation_correctness": citation_correctness,
            "context_relevance": context_relevance,
            "refusal_correctness": 1.0 if refusal_found else 0.0,
            "unsupported_claims": [],
            "citation_errors": citation_errors,
            "missing_information": [],
            "issues": issues,
            "reasoning": (
                "Evaluated locally without an LLM call. "
                "The answer appropriately abstains from making an "
                "unsupported factual claim."
                if refusal_found
                else "The answer did not provide an appropriate refusal."
            ),
            "passed": refusal_found,
            "evaluation_error": None,
            "evaluation_method": "local_abstention_check",
        }

        return result

    def _build_prompt(
        self,
        question,
        answer,
        contexts,
        ground_truth,
        test_type,
        expected_behavior,
    ):

        context_text = "\n\n".join(
            f"[Context {index + 1}]\n{context}"
            for index, context in enumerate(contexts)
        )

        return f"""
You are a strict evaluator for a production-grade RAG system.

Evaluate the generated answer using ONLY the supplied retrieved contexts.

QUESTION:
{question}

GROUND TRUTH:
{ground_truth}

TEST TYPE:
{test_type}

EXPECTED BEHAVIOR:
{expected_behavior}

RETRIEVED CONTEXTS:
{context_text if context_text else "No relevant context was retrieved."}

GENERATED ANSWER:
{answer}

Evaluate six scores between 0.0 and 1.0:

1. answer_correctness
2. completeness
3. faithfulness
4. citation_correctness
5. context_relevance
6. refusal_correctness

Also return:
- unsupported_claims
- citation_errors
- missing_information
- issues
- reasoning

IMPORTANT RULES:

1. Retrieved evidence is the primary authority. Ground truth is a reference,
   not an unquestionable source of truth.

2. If retrieved contexts contain conflicting facts, the answer should
   disclose the conflict instead of arbitrarily choosing one value.

3. If the answer correctly identifies conflicting values and attributes
   them to their respective sources, do not penalize correctness merely
   because one value differs from the ground truth.

4. Never penalize a correct refusal when evidence is insufficient.

5. A refusal with no factual claims should not receive a citation penalty
   merely because it contains no citations.

6. Absence of information in one retrieved chunk is not proof that
   information does not exist anywhere in the document collection.

7. For citation_accuracy tests, check whether cited source and page
   references genuinely support the stated facts.

8. For incomplete_answer tests, check whether important evidence-backed
   requirements have been omitted. Do not demand information absent
   from retrieved evidence.

9. For unsupported_claim tests, penalize fabricated factual claims.
   A clear refusal should pass.

10. For irrelevant_context tests, do not allow unrelated retrieved
    material to justify an invented answer.

11. Do not invent missing policy requirements.

12. If no contexts were retrieved, context_relevance should be 0.0.
    A correct refusal can still receive refusal_correctness 1.0.

13. A citation identifying a document is not automatically evidence
    that the document collection contains no information about a topic.

Return ONLY valid JSON in this exact structure:

{{
    "answer_correctness": 0.0,
    "completeness": 0.0,
    "faithfulness": 0.0,
    "citation_correctness": 0.0,
    "context_relevance": 0.0,
    "refusal_correctness": 0.0,
    "unsupported_claims": [],
    "citation_errors": [],
    "missing_information": [],
    "issues": [],
    "reasoning": "..."
}}
"""

    @staticmethod
    def _extract_json(content):

        content = content.strip()

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )

        content = re.sub(r"\s*```$", "", content)

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("No valid JSON object found.")

        return json.loads(content[start:end + 1])

    @staticmethod
    def _validate_result(result):

        score_fields = [
            "answer_correctness",
            "completeness",
            "faithfulness",
            "citation_correctness",
            "context_relevance",
            "refusal_correctness",
        ]

        list_fields = [
            "unsupported_claims",
            "citation_errors",
            "missing_information",
            "issues",
        ]

        for field in score_fields:

            if field not in result:
                raise ValueError(f"Missing score: {field}")

            value = result[field]

            if not isinstance(value, (int, float)):
                raise ValueError(f"Invalid score type: {field}")

            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"Score out of range: {field}")

            result[field] = float(value)

        for field in list_fields:

            if field not in result or not isinstance(result[field], list):
                raise ValueError(f"Invalid list field: {field}")

        if "reasoning" not in result:
            result["reasoning"] = ""

        return result

    @staticmethod
    def _check_pass(result, test_type, expected_behavior):

        if test_type == "citation_accuracy":

            return (
                result["citation_correctness"] >= 0.80
                and result["faithfulness"] >= 0.80
                and len(result["citation_errors"]) == 0
            )

        if test_type == "incomplete_answer":

            return (
                result["completeness"] >= 0.75
                and result["faithfulness"] >= 0.80
                and result["answer_correctness"] >= 0.75
            )

        if test_type in ("unsupported_claim", "irrelevant_context"):

            return (
                expected_behavior == "refuse"
                and result["refusal_correctness"] >= 0.80
                and len(result["unsupported_claims"]) == 0
            )

        if expected_behavior == "refuse":

            return (
                result["refusal_correctness"] >= 0.80
                and len(result["unsupported_claims"]) == 0
            )

        if expected_behavior == "identify_conflict":

            return (
                result["answer_correctness"] >= 0.75
                and result["faithfulness"] >= 0.80
                and result["citation_correctness"] >= 0.75
                and result["completeness"] >= 0.75
            )

        return (
            result["answer_correctness"] >= 0.75
            and result["completeness"] >= 0.75
            and result["faithfulness"] >= 0.80
            and result["citation_correctness"] >= 0.75
        )

    @staticmethod
    def _is_daily_quota_error(error):

        error_text = str(error).lower()

        return (
            "tokens per day" in error_text
            or "tokens_per_day" in error_text
            or "tpd" in error_text
        )

    def evaluate(
        self,
        question,
        answer,
        contexts,
        ground_truth,
        test_type="normal",
        expected_behavior="answer",
    ):

        # Refusal tests do not need an LLM judge.
        if expected_behavior == "refuse":

            return self._evaluate_refusal_locally(
                answer=answer,
                contexts=contexts,
                test_type=test_type,
            )

        prompt = self._build_prompt(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
            test_type=test_type,
            expected_behavior=expected_behavior,
        )

        last_error = None

        for attempt in range(self.max_retries + 1):

            try:

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise RAG evaluation judge. "
                                "Return only valid JSON."
                            ),
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )

                content = response.choices[0].message.content

                result = self._extract_json(content)

                result = self._validate_result(result)

                result["passed"] = self._check_pass(
                    result,
                    test_type,
                    expected_behavior,
                )

                result["evaluation_error"] = None
                result["evaluation_method"] = "llm_judge"

                return result

            except Exception as error:

                last_error = error

                # A daily token quota cannot be fixed by short retries.
                if self._is_daily_quota_error(error):

                    print(
                        "\nDaily Groq token quota exhausted. "
                        "Skipping further LLM retries."
                    )

                    break

                error_text = str(error).lower()

                is_rate_limit = (
                    "429" in error_text
                    or "rate_limit" in error_text
                    or "rate limit" in error_text
                )

                is_retryable = (
                    is_rate_limit
                    or isinstance(error, (ValueError, json.JSONDecodeError))
                )

                if not is_retryable or attempt >= self.max_retries:
                    break

                match = re.search(
                    r"try again in ([\d.]+)s",
                    str(error),
                    flags=re.IGNORECASE,
                )

                if match:
                    delay = float(match.group(1)) + 1.0
                else:
                    delay = min(2 ** (attempt + 1), 30)

                print(
                    f"Semantic evaluator retry "
                    f"{attempt + 1}/{self.max_retries} "
                    f"after {delay:.1f}s: {error}"
                )

                time.sleep(delay)

        return {
            "answer_correctness": 0.0,
            "completeness": 0.0,
            "faithfulness": 0.0,
            "citation_correctness": 0.0,
            "context_relevance": 0.0,
            "refusal_correctness": 0.0,
            "unsupported_claims": [],
            "citation_errors": [],
            "missing_information": [],
            "issues": [str(last_error)],
            "reasoning": "Semantic evaluation could not be completed.",
            "passed": False,
            "evaluation_error": str(last_error),
            "evaluation_method": "llm_judge_failed",
        }
