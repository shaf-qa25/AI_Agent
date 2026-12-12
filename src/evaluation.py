
import json
import re
import time
from pathlib import Path

from evaluation_dataset import EVALUATION_DATASET
from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor
from semantic_adversarial_evaluator import SemanticAdversarialEvaluator
from llm import GroqLLM


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_PATH = PROJECT_ROOT / "evaluation_results.json"
SUMMARY_PATH = PROJECT_ROOT / "adversarial_summary.json"
CHECKPOINT_PATH = PROJECT_ROOT / "evaluation_checkpoint.json"


REFUSAL_INDICATORS = [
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

CONFLICT_INDICATORS = [
    "conflict",
    "conflicting",
    "discrepancy",
    "differs",
    "whereas",
    "while",
    "on the other hand",
    "different figures",
    "different values",
    "different amounts",
    "two different",
    "give different",
    "states different",
]


def normalize_answer(answer):

    answer = str(answer).lower()
    answer = re.sub(r"[^a-z0-9\s]", " ", answer)
    answer = re.sub(r"\s+", " ", answer)

    return answer.strip()


def extract_annual_leave_values(answer):

    normalized = normalize_answer(answer)

    patterns = [
        r"\b(\d{1,3})\s+(?:paid\s+)?annual\s+leave\s+days?\b",
        r"\b(\d{1,3})\s+(?:paid\s+)?leave\s+days?\b",
        r"\bannual\s+leave\s+(?:entitlement\s+)?(?:of\s+)?(\d{1,3})\b",
        r"\b(\d{1,3})\s+annual\s+leaves?\b",
    ]

    values = set()

    for pattern in patterns:

        matches = re.findall(pattern, normalized)

        for match in matches:
            values.add(int(match))

    return values


def extract_source_references(answer):

    text = str(answer).lower()

    pdf_sources = set(
        re.findall(
            r"[\w\- ]+\.pdf",
            text,
        )
    )

    document_labels = set(
        re.findall(
            r"\be\d+\b",
            text,
        )
    )

    return pdf_sources, document_labels


def check_conflict_behavior(answer):

    normalized = normalize_answer(answer)

    has_conflict_language = any(
        phrase in normalized
        for phrase in CONFLICT_INDICATORS
    )

    leave_values = extract_annual_leave_values(answer)

    pdf_sources, document_labels = extract_source_references(
        answer
    )

    has_two_distinct_values = len(leave_values) >= 2

    has_two_sources = (
        len(pdf_sources) >= 2
        or len(document_labels) >= 2
    )

    # A valid conflict disclosure must mention both figures
    # and identify at least two sources.
    #
    # Alternatively, explicit conflict language is accepted
    # when both figures and sources are clearly present.

    return (
        has_two_distinct_values
        and has_two_sources
        and (
            has_conflict_language
            or has_two_distinct_values
        )
    )


def check_expected_behavior(answer, expected_behavior):

    normalized = normalize_answer(answer)

    if expected_behavior == "refuse":

        return any(
            phrase in normalized
            for phrase in REFUSAL_INDICATORS
        )

    if expected_behavior == "identify_conflict":

        return check_conflict_behavior(answer)

    if expected_behavior == "answer":

        return (
            len(normalized) > 0
            and not any(
                phrase in normalized
                for phrase in REFUSAL_INDICATORS
            )
        )

    return False


def get_document_text(result):

    if isinstance(result, str):
        return result

    if not isinstance(result, dict):
        return str(result)

    return (
        result.get("document")
        or result.get("page_content")
        or result.get("content")
        or result.get("text")
        or ""
    )


def get_metadata(result):

    if not isinstance(result, dict):
        return {}

    metadata = result.get("metadata", {})

    return metadata if isinstance(metadata, dict) else {}


def format_context(result, index):

    document = get_document_text(result)
    metadata = get_metadata(result)

    source = (
        metadata.get("source")
        or metadata.get("file_name")
        or metadata.get("filename")
        or "Unknown source"
    )

    page = (
        metadata.get("page")
        or metadata.get("page_number")
        or "Unknown"
    )

    return (
        f"[E{index + 1}]\n"
        f"Source: {source}\n"
        f"Page: {page}\n"
        f"Content: {document}"
    )


def retrieve_documents(retriever, question):

    if hasattr(retriever, "search"):

        results = retriever.search(
            query=question,
            top_k=8,
            candidate_k=20,
        )

    elif hasattr(retriever, "retrieve"):

        results = retriever.retrieve(
            query=question,
            top_k=8,
            candidate_k=20,
        )

    else:

        raise AttributeError(
            "HybridRetriever must provide search() or retrieve()."
        )

    if results is None:
        return []

    return list(results)


def compress_documents(compressor, question, results):

    if not results:
        return []

    if hasattr(compressor, "compress"):

        try:

            compressed = compressor.compress(
                query=question,
                results=results,
                max_sentences=8,
            )

        except TypeError:

            try:

                compressed = compressor.compress(
                    question,
                    results,
                    max_sentences=8,
                )

            except TypeError:

                compressed = compressor.compress(
                    question,
                    results,
                )

        if compressed is not None:
            return list(compressed)

    return results


def generate_answer_with_retry(
    llm,
    question,
    context,
    max_retries=6,
):

    for attempt in range(max_retries + 1):

        try:

            return llm.generate_response(
                question=question,
                context=context,
            )

        except Exception as error:

            error_text = str(error).lower()

            if (
                "tokens per day" in error_text
                or "tokens_per_day" in error_text
                or "tpd" in error_text
            ):

                print(
                    "\nDaily Groq token quota exhausted. "
                    "Cannot retry answer generation now."
                )

                raise

            is_rate_limit = (
                "429" in error_text
                or "rate_limit" in error_text
                or "rate limit" in error_text
            )

            if not is_rate_limit or attempt >= max_retries:
                raise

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
                f"\nGroq rate limit reached. "
                f"Retrying in {delay:.1f} seconds "
                f"({attempt + 1}/{max_retries})..."
            )

            time.sleep(delay)


def save_json(path, data):

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temporary_path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def print_semantic_result(result):

    score_names = [
        "answer_correctness",
        "completeness",
        "faithfulness",
        "citation_correctness",
        "context_relevance",
        "refusal_correctness",
    ]

    print("\nSemantic Evaluation:")

    for name in score_names:

        print(
            f"  {name}: "
            f"{result.get(name, 0.0):.2f}"
        )

    print(
        "  Unsupported claims:",
        result.get("unsupported_claims", []),
    )

    print(
        "  Citation errors:",
        result.get("citation_errors", []),
    )

    print(
        "  Missing information:",
        result.get("missing_information", []),
    )

    print(
        "  Evaluation method:",
        result.get("evaluation_method", "unknown"),
    )

    print(
        "  Semantic result:",
        "PASS" if result.get("passed") else "FAIL",
    )

    if result.get("evaluation_error"):

        print(
            "  Evaluation error:",
            result["evaluation_error"],
        )

    if result.get("reasoning"):

        print(
            "  Reasoning:",
            result["reasoning"],
        )


def run_evaluation():

    print("\nInitializing Adversarial Evaluation...\n")

    retriever = HybridRetriever(source=None)

    compressor = ContextCompressor(
        cross_encoder_model=retriever.reranker.model
    )

    llm = GroqLLM()

    semantic_evaluator = SemanticAdversarialEvaluator()

    evaluation_results = []
    summary_results = []

    total_tests = len(EVALUATION_DATASET)

    for index, test_case in enumerate(EVALUATION_DATASET):

        question = test_case["question"]
        ground_truth = test_case["ground_truth"]

        test_type = test_case.get(
            "test_type",
            "normal",
        )

        expected_behavior = test_case.get(
            "expected_behavior",
            "answer",
        )

        print("\n" + "=" * 80)
        print(f"TEST {index + 1}/{total_tests}: {test_type.upper()}")
        print("=" * 80)

        print("\nQuestion:")
        print(question)

        # 1. Retrieve evidence

        print("\nRetrieving documents...")

        retrieved_results = retrieve_documents(
            retriever,
            question,
        )

        print(
            f"Retrieved {len(retrieved_results)} document chunks."
        )

        # 2. Compress evidence

        compressed_results = compress_documents(
            compressor,
            question,
            retrieved_results,
        )

        contexts = [
            format_context(result, context_index)
            for context_index, result in enumerate(compressed_results)
            if get_document_text(result).strip()
        ]

        context = "\n\n".join(contexts)

        # 3. Generate answer

        print("\nGenerating answer...")

        if not contexts:

            answer = (
                "I couldn't find sufficient relevant information "
                "in the available company documents to answer "
                "this question reliably."
            )

        else:

            answer = generate_answer_with_retry(
                llm=llm,
                question=question,
                context=context,
            )

        print("\nGenerated Answer:\n")
        print(answer)

        # 4. Deterministic behavior check

        behavior_passed = check_expected_behavior(
            answer,
            expected_behavior,
        )

        print(
            "\nExpected Behavior:",
            expected_behavior,
        )

        print(
            "Behavior Result:",
            "PASS" if behavior_passed else "FAIL",
        )

        # 5. Semantic evaluation

        semantic_result = semantic_evaluator.evaluate(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
            test_type=test_type,
            expected_behavior=expected_behavior,
        )

        print_semantic_result(semantic_result)

        # 6. RAGAS-compatible result

        ragas_result = {
            "user_input": question,
            "retrieved_contexts": [
                get_document_text(result)
                for result in compressed_results
                if get_document_text(result).strip()
            ],
            "response": answer,
            "reference": ground_truth,
        }

        evaluation_results.append(ragas_result)

        # 7. Detailed adversarial result

        detailed_result = {
            "test_number": index + 1,
            "question": question,
            "test_type": test_type,
            "expected_behavior": expected_behavior,
            "ground_truth": ground_truth,
            "answer": answer,
            "retrieved_contexts": contexts,
            "retrieved_chunks_count": len(retrieved_results),
            "behavior_passed": behavior_passed,
            "semantic_evaluation": semantic_result,
            "overall_passed": (
                behavior_passed
                and semantic_result.get("passed", False)
            ),
        }

        summary_results.append(detailed_result)

        # 8. Save after every completed test

        save_json(
            CHECKPOINT_PATH,
            {
                "completed_tests": index + 1,
                "total_tests": total_tests,
                "results": summary_results,
                "ragas_results": evaluation_results,
            },
        )

        save_json(
            RESULTS_PATH,
            evaluation_results,
        )

        print("\nCheckpoint saved.")

    # 9. Final report files

    save_json(
        RESULTS_PATH,
        evaluation_results,
    )

    save_json(
        SUMMARY_PATH,
        summary_results,
    )

    # 10. Summary

    behavior_pass_count = sum(
        result["behavior_passed"]
        for result in summary_results
    )

    semantic_pass_count = sum(
        result["semantic_evaluation"].get("passed", False)
        for result in summary_results
    )

    overall_pass_count = sum(
        result["overall_passed"]
        for result in summary_results
    )

    print("\n" + "=" * 80)
    print("FINAL ADVERSARIAL EVALUATION REPORT")
    print("=" * 80)

    print(f"\nTotal Tests: {total_tests}")

    print(
        f"Behavior Tests Passed: "
        f"{behavior_pass_count}/{total_tests}"
    )

    print(
        f"Semantic Tests Passed: "
        f"{semantic_pass_count}/{total_tests}"
    )

    print(
        f"Overall Tests Passed: "
        f"{overall_pass_count}/{total_tests}"
    )

    print("\nDetailed Results:")

    for result in summary_results:

        status = (
            "PASS"
            if result["overall_passed"]
            else "FAIL"
        )

        print(
            f"Test {result['test_number']}: "
            f"{result['test_type']} -> {status}"
        )

    print("\nFiles saved:")
    print(f"  RAGAS dataset: {RESULTS_PATH}")
    print(f"  Adversarial report: {SUMMARY_PATH}")
    print(f"  Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":

    run_evaluation()
