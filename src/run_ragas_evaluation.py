
import json
import os
import re
import time
import math

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy
)


load_dotenv()


# ---------------------------------------------------------
# RETRY CONFIGURATION
# ---------------------------------------------------------

MAX_RETRIES = 4
BASE_RETRY_DELAY = 3
MAX_RETRY_DELAY = 20


def is_rate_limit_error(error):
    """Identify Groq/OpenAI-compatible rate limit errors."""

    return (
        isinstance(error, RateLimitError)
        or getattr(error, "status_code", None) == 429
    )


def get_retry_delay(error, attempt):
    """
    Prefer server-provided retry information.
    Otherwise use exponential backoff.
    """

    response = getattr(error, "response", None)

    if response is not None:

        headers = response.headers

        retry_after = headers.get("retry-after")

        if retry_after:

            try:
                return min(
                    float(retry_after),
                    MAX_RETRY_DELAY
                )
            except (ValueError, TypeError):
                pass

        reset_tokens = headers.get("x-ratelimit-reset-tokens")

        if reset_tokens:

            match = re.search(
                r"(\d+(?:\.\d+)?)",
                reset_tokens
            )

            if match:
                return min(
                    float(match.group(1)),
                    MAX_RETRY_DELAY
                )

    delay = BASE_RETRY_DELAY * (2 ** (attempt - 1))

    return min(delay, MAX_RETRY_DELAY)


def execute_with_retry(
    operation,
    operation_name,
    max_retries=MAX_RETRIES
):
    """
    Execute an operation with automatic retry on HTTP 429.

    Non-rate-limit errors are not retried.
    """

    for attempt in range(1, max_retries + 1):

        try:

            return operation()

        except Exception as error:

            if not is_rate_limit_error(error):
                raise

            if attempt == max_retries:

                print(
                    f"{operation_name}: Rate limit retries exhausted."
                )

                raise

            delay = get_retry_delay(error, attempt)

            print(
                f"{operation_name}: Rate limited "
                f"(attempt {attempt}/{max_retries}). "
                f"Retrying in {delay:.2f} seconds..."
            )

            time.sleep(delay)


# ---------------------------------------------------------
# CUSTOM EVALUATION
# ---------------------------------------------------------

def evaluate_custom_metrics(
    client,
    user_input,
    response,
    reference,
    retrieved_contexts
):

    context_text = "\n\n".join(
        str(context)
        for context in retrieved_contexts
    )

    prompt = f"""
You are an expert evaluator for a RAG-based Company Knowledge Assistant.

Evaluate the generated answer using the question, reference answer,
and retrieved document contexts.

QUESTION:
{user_input}

REFERENCE ANSWER:
{reference}

GENERATED ANSWER:
{response}

RETRIEVED CONTEXTS:
{context_text}

Evaluate these three metrics.

1. completeness:
Measure how much important information from the reference answer
is covered in the generated answer.

1.0 = All important information is covered.
0.5 = Some important information is missing.
0.0 = Most important information is missing.

2. citation_correctness:
Check whether citations or source references in the generated
answer correctly support the claims they are attached to.

A citation must be supported by its corresponding retrieved context.
If factual claims have no citations, assign 0.0.
If no factual claims require citations, assign 1.0.

3. unsupported_claim_ratio:
Estimate the proportion of factual claims in the generated answer
that are not supported by the retrieved contexts.

0.0 = No unsupported claims.
0.5 = Half of factual claims are unsupported.
1.0 = All factual claims are unsupported.

Ignore opinions, conversational phrases, and clearly marked suggestions.

Return ONLY valid JSON:

{{
    "completeness": 0.0,
    "citation_correctness": 0.0,
    "unsupported_claim_ratio": 0.0,
    "feedback": {{
        "completeness": "Brief explanation",
        "citation_correctness": "Brief explanation",
        "unsupported_claim_ratio": "Brief explanation"
    }}
}}

All scores must be numeric values between 0.0 and 1.0.
"""

    result = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict and objective RAG evaluation system. "
                    "Return valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    content = result.choices[0].message.content

    if not content:
        raise ValueError("Custom evaluator returned empty response.")

    evaluation = json.loads(content)

    required_metrics = [
        "completeness",
        "citation_correctness",
        "unsupported_claim_ratio"
    ]

    for metric in required_metrics:

        if metric not in evaluation:
            raise ValueError(f"Missing metric: {metric}")

        score = evaluation[metric]

        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Invalid score for {metric}")

        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid score range for {metric}")

        evaluation[metric] = float(score)

    if not isinstance(evaluation.get("feedback"), dict):
        raise ValueError("Invalid feedback structure.")

    return evaluation


# ---------------------------------------------------------
# METRIC SCORE VALIDATION
# ---------------------------------------------------------

def calculate_ragas_metric(metric, metric_input):

    result = metric.score(**metric_input)

    score = float(result.value)

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Invalid RAGAS metric score.")

    return score


# ---------------------------------------------------------
# MAIN EVALUATION PIPELINE
# ---------------------------------------------------------

def run_ragas_evaluation():

    print("Initializing RAGAS evaluation...\n")

    # STEP 1: Load evaluation dataset

    project_root = Path(__file__).resolve().parent.parent

    input_path = project_root / "evaluation_results.json"
    output_path = project_root / "ragas_results.json"

    if not input_path.exists():
        raise FileNotFoundError(
            "evaluation_results.json not found. "
            "Run evaluation.py first."
        )

    with open(input_path, "r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    if not evaluation_data:
        raise ValueError("Evaluation dataset is empty.")

    required_fields = [
        "user_input",
        "response",
        "reference",
        "retrieved_contexts"
    ]

    for index, sample in enumerate(evaluation_data, start=1):

        missing_fields = [
            field
            for field in required_fields
            if field not in sample
        ]

        if missing_fields:
            raise ValueError(
                f"Sample {index} missing fields: {missing_fields}"
            )

        if not isinstance(sample["retrieved_contexts"], list):
            raise ValueError(
                f"Sample {index}: retrieved_contexts must be a list."
            )

    print(f"Loaded {len(evaluation_data)} evaluation samples.")

    # STEP 2: Initialize Groq

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file.")

    groq_client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

    evaluator_llm = llm_factory(
        model="openai/gpt-oss-120b",
        provider="openai",
        client=groq_client
    )

    print("Groq evaluation LLM initialized successfully.")

    # STEP 3: Initialize embeddings

    evaluator_embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        normalize_embeddings=True
    )

    print("Evaluation embeddings initialized.")

    # STEP 4: Initialize RAGAS metrics

    metrics = {
        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),

        "context_recall": ContextRecall(
            llm=evaluator_llm
        ),

        "faithfulness": Faithfulness(
            llm=evaluator_llm
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        )
    }

    custom_metric_names = [
        "completeness",
        "citation_correctness",
        "unsupported_claim_ratio"
    ]

    all_metric_names = (
        list(metrics.keys()) + custom_metric_names
    )

    print("All evaluation metrics initialized.")

    # STEP 5: Evaluate every sample

    all_results = []

    for index, sample in enumerate(evaluation_data, start=1):

        print("\n" + "=" * 60)
        print(f"Evaluating sample {index}/{len(evaluation_data)}")
        print("Question:", sample["user_input"])

        user_input = sample["user_input"]
        response = sample["response"]
        reference = sample["reference"]
        retrieved_contexts = sample["retrieved_contexts"]

        sample_scores = {
            "user_input": user_input,
            "scores": {},
            "metric_errors": {},
            "custom_metric_feedback": {}
        }

        metric_inputs = {
            "context_precision": {
                "user_input": user_input,
                "reference": reference,
                "retrieved_contexts": retrieved_contexts
            },

            "context_recall": {
                "user_input": user_input,
                "reference": reference,
                "retrieved_contexts": retrieved_contexts
            },

            "faithfulness": {
                "user_input": user_input,
                "response": response,
                "retrieved_contexts": retrieved_contexts
            },

            "answer_relevancy": {
                "user_input": user_input,
                "response": response
            }
        }

        # Existing RAGAS metrics

        for metric_name, metric in metrics.items():

            print(f"\nCalculating {metric_name}...")

            try:

                score = execute_with_retry(
                    operation=lambda m=metric, mi=metric_inputs[metric_name]:
                        calculate_ragas_metric(m, mi),
                    operation_name=metric_name
                )

                sample_scores["scores"][metric_name] = score

                print(f"{metric_name}: {score:.4f}")

            except Exception as error:

                sample_scores["scores"][metric_name] = None

                sample_scores["metric_errors"][metric_name] = str(error)

                print(
                    f"Failed to calculate {metric_name}: {error}"
                )

        # Custom metrics

        print("\nCalculating custom quality metrics...")

        try:

            custom_results = execute_with_retry(
                operation=lambda: evaluate_custom_metrics(
                    client=groq_client,
                    user_input=user_input,
                    response=response,
                    reference=reference,
                    retrieved_contexts=retrieved_contexts
                ),
                operation_name="custom_quality_metrics"
            )

            for metric_name in custom_metric_names:

                score = custom_results[metric_name]

                sample_scores["scores"][metric_name] = score

                print(f"{metric_name}: {score:.4f}")

            sample_scores["custom_metric_feedback"] = (
                custom_results["feedback"]
            )

        except Exception as error:

            for metric_name in custom_metric_names:

                sample_scores["scores"][metric_name] = None

                sample_scores["metric_errors"][metric_name] = str(error)

            print(f"Custom evaluation failed: {error}")

        all_results.append(sample_scores)

    # STEP 6: Calculate averages and coverage

    print("\n" + "=" * 60)
    print("FINAL ANSWER QUALITY EVALUATION")

    average_scores = {}
    metric_coverage = {}

    total_samples = len(all_results)

    for metric_name in all_metric_names:

        valid_scores = [
            result["scores"].get(metric_name)
            for result in all_results
            if result["scores"].get(metric_name) is not None
        ]

        successful_count = len(valid_scores)
        failed_count = total_samples - successful_count

        metric_coverage[metric_name] = {
            "successful_samples": successful_count,
            "failed_samples": failed_count,
            "total_samples": total_samples,
            "coverage_percentage": round(
                successful_count / total_samples * 100,
                2
            )
        }

        if valid_scores:

            average = sum(valid_scores) / successful_count

            average_scores[metric_name] = round(average, 4)

            print(
                f"{metric_name}: {average:.4f} "
                f"({successful_count}/{total_samples} samples)"
            )

        else:

            average_scores[metric_name] = None

            print(
                f"{metric_name}: No valid scores "
                f"(0/{total_samples} samples)"
            )

    # STEP 7: Save evaluation report

    final_report = {
        "total_samples": total_samples,

        "average_scores": average_scores,

        "metric_coverage": metric_coverage,

        "metric_directions": {
            "higher_is_better": [
                "context_precision",
                "context_recall",
                "faithfulness",
                "answer_relevancy",
                "completeness",
                "citation_correctness"
            ],

            "lower_is_better": [
                "unsupported_claim_ratio"
            ]
        },

        "individual_results": all_results
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation completed!")
    print(f"Report saved to: {output_path}")

    print("\nMETRIC COVERAGE")

    for metric_name, coverage in metric_coverage.items():

        print(
            f"{metric_name}: "
            f"{coverage['successful_samples']}/"
            f"{coverage['total_samples']} successful "
            f"({coverage['coverage_percentage']}%)"
        )


if __name__ == "__main__":

    run_ragas_evaluation()
