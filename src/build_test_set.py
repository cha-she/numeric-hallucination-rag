"""Objective 2, part 2: build the error-typed numerical test set.

Starting answers (all judged correct by people, with at least one number that
appears in the sources):
    - RAGTruth QA, test split only, answers with no hallucinated span
      (the train split is left out because some detectors were trained on it)
    - SIGIR 2026 answers labelled CORRECT

For each starting answer the test set holds:
    - the original answer                         gold CORRECT, type 'original'
    - one copy per error type that fits           gold FAILURE, type value/unit/date/rounding
    - one copy per control that fits              gold CORRECT, type ok_rounding/ok_conversion

Run from the project folder:
    python -m src.build_test_set
"""
import random
from pathlib import Path

import pandas as pd

from src.corrupt import CONTROL_TYPES, ERROR_TYPES, apply_type, supported_numbers
from src.ragtruth_data import load_qa
from src.sigir_data import load_labelled

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
SEED = 42


def starting_answers():
    qa = load_qa()
    ragtruth = qa[(qa["split"] == "test") & (qa["labels"].str.len() == 0)]
    ragtruth = pd.DataFrame({
        "source": "ragtruth", "source_id": ragtruth["id"], "model": ragtruth["model"],
        "question": ragtruth["question"], "passages": ragtruth["passages"], "answer": ragtruth["response"]})

    sigir = load_labelled()
    sigir = sigir[sigir["label"] == "CORRECT"]
    sigir = pd.DataFrame({
        "source": "sigir", "source_id": sigir["query_id"].astype(str), "model": "gpt-3.5-turbo",
        "question": sigir["query"], "passages": sigir["sources"], "answer": sigir["answer"]})

    both = pd.concat([ragtruth, sigir], ignore_index=True)
    has_number = [bool(supported_numbers(a, p)) for a, p in zip(both["answer"], both["passages"])]
    return both[has_number].reset_index(drop=True)


def build(answers, seed=SEED):
    rng = random.Random(seed)
    rows = []
    for item in answers.itertuples():
        base = {"source": item.source, "source_id": item.source_id, "model": item.model,
                "question": item.question, "passages": item.passages, "original_answer": item.answer}
        rows.append({**base, "answer": item.answer, "gold": "CORRECT", "type": "original",
                     "old_text": "", "new_text": ""})
        for kind, gold in [(k, "FAILURE") for k in ERROR_TYPES] + [(k, "CORRECT") for k in CONTROL_TYPES]:
            result = apply_type(item.answer, item.passages, kind, rng)
            if result is not None:
                new_answer, old, new = result
                rows.append({**base, "answer": new_answer, "gold": gold, "type": kind,
                             "old_text": old, "new_text": new})
    test_set = pd.DataFrame(rows)
    test_set.insert(0, "example_id", range(1, len(test_set) + 1))
    return test_set


def main():
    answers = starting_answers()
    print(f"Starting answers: {len(answers)} ({answers['source'].value_counts().to_dict()})")

    test_set = build(answers)
    print(f"\nTest set: {len(test_set)} examples")
    print(test_set.groupby(["gold", "type"]).size().to_string())

    PROCESSED.mkdir(exist_ok=True)
    out = PROCESSED / "numeric_test_set.csv"
    test_set.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nSaved data/processed/{out.name}")


if __name__ == "__main__":
    main()
