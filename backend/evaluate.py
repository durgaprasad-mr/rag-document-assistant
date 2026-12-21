"""RAGAS evaluation scaffold.

This ships with a single placeholder example on purpose: it is NOT a real
evaluation and must never be reported as a score. Replace TEST_CASES with
15-20 real questions and reference answers taken from your own PDFs, then
run:

    python -m backend.evaluate --user alice

The placeholder guard below refuses to run until the examples are real, so
a placeholder run can never be mistaken for measured quality.
"""

import argparse

from .auth import configured_users, workspace_key
from .rag_pipeline import generate_answer

TEST_CASES = [
    {
        "question": "What is the purpose of this document?",
        "answer": "Answer based on your actual PDF documents.",
        "contexts": ["Replace this example with a real retrieved context."],
    },
]

PLACEHOLDER_MARKERS = (
    "replace this example",
    "answer based on your actual",
    "real retrieved context",
)


def validate_test_cases(test_cases: list[dict] = TEST_CASES) -> None:
    """Refuse to evaluate placeholder data as if it were a real dataset."""
    if not test_cases:
        raise RuntimeError(
            "Add 15-20 real question/answer examples to TEST_CASES in "
            "backend/evaluate.py before running the evaluation."
        )
    for case in test_cases:
        text = " ".join(
            [case.get("question", ""), case.get("answer", "")]
            + list(case.get("contexts", []))
        ).lower()
        if any(marker in text for marker in PLACEHOLDER_MARKERS):
            raise RuntimeError(
                "TEST_CASES still contains the placeholder example. Replace "
                "it with 15-20 real questions and reference answers from "
                "your PDFs; placeholder data must not be run or reported "
                "as an evaluation score."
            )


def run_evaluation(workspace: str):
    validate_test_cases()

    # Imported here so the placeholder guard (and importing this module)
    # does not require the heavy RAGAS/datasets stack.
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for case in TEST_CASES:
        result = generate_answer(case["question"], workspace)
        rows["question"].append(case["question"])
        rows["answer"].append(result["answer"])
        rows["contexts"].append([source["snippet"] for source in result["sources"]])
        rows["ground_truth"].append(case["answer"])

    dataset = Dataset.from_dict(rows)
    scores = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    print(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="Configured workspace user to evaluate.")
    args = parser.parse_args()
    if args.user not in configured_users():
        parser.error("Unknown workspace user.")
    try:
        run_evaluation(workspace_key(args.user))
    except RuntimeError as exc:
        parser.exit(2, f"error: {exc}\n")
