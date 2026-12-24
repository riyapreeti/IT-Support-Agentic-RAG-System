
import json
from pathlib import Path

import pandas as pd

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper

from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    LLMContextRecall,
    FactualCorrectness
)

from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings
from app.rag.workflow import ask


settings = get_settings()

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "evaluation" / "dataset.jsonl"

RESULT_PATH = (
    BASE_DIR / "evaluation" / "ragas_results_5.csv"
)


def get_evaluator():

    llm = ChatGoogleGenerativeAI(
        model= "gemini-3.1-flash-lite",
        temperature=0,
        google_api_key=settings.gemini_api_key
    )

    return LangchainLLMWrapper(llm)


def get_retrieved_contexts(result):

    contexts = []

    for item in result.get("agent_results", []):

        # Evaluate primary retrieval evidence only.
        if item.get("agent") == "knowledge":

            content = item.get("content", "")

            if content:
                contexts.append(content)

    return contexts


def collect_evaluation_data():

    records = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        test_cases = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    for index, test_case in enumerate(test_cases, start=1):

        question = test_case["user_input"]

        reference = test_case["reference"]

        print(
            f"Running evaluation {index}/{len(test_cases)}: "
            f"{question}"
        )

        result = ask(question)

        contexts = get_retrieved_contexts(result)

        if not contexts:
            print("WARNING: No Knowledge Agent evidence retrieved")

        records.append({
            "user_input": question,
            "response": result["answer"],
            "retrieved_contexts": contexts,
            "reference": reference
        })

    return records


def run_evaluation():

    records = collect_evaluation_data()

    dataset = EvaluationDataset.from_list(records)

    evaluator_llm = get_evaluator()

    metrics = [
        Faithfulness(),
        LLMContextPrecisionWithoutReference(),
        LLMContextRecall(),
        FactualCorrectness()
    ]

    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm
    )

    dataframe = results.to_pandas()

    dataframe.to_csv(
        RESULT_PATH,
        index=False
    )

    print("\nRAGAS Evaluation Results:")
    print(dataframe)

    print(f"\nResults saved at: {RESULT_PATH}")


if __name__ == "__main__":
    run_evaluation()