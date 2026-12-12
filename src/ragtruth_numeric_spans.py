"""Objective 2, part 1: find the real numerical errors in RAGTruth QA.

People marked the hallucinated spans in every RAGTruth answer, but did not say
whether a span is about a number. Here we keep the spans that contain a number,
after removing numbers that are not facts ("Passage 2", list markers "1."),
and check whether each number appears in the passages.

The output is a candidate list to be checked by hand. Each candidate gets
two empty columns to fill in:
    is_numeric_error  yes / no  (is the hallucination really about a number?)
    error_type        value / unit / date / rounding / calculation / other

Run from the project folder:
    python -m src.ragtruth_numeric_spans
"""
import re
from pathlib import Path

import pandas as pd

from src.baselines import find_numbers
from src.ragtruth_data import load_qa

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
SAMPLE_SIZE = 200
SEED = 42

# "Passage 2", "(passage 1)", "passages 1 and 3", "Passage 1, 2" are citations, not facts
PASSAGE_REFERENCE = re.compile(r"\bpassages?\s*\d+(?:\s*(?:,|and|&|-)\s*\d+)*", re.IGNORECASE)
# "1. Preheat the oven" or "2) Add salt" at the start of a line are list numbers
LIST_MARKER = re.compile(r"^\s*\d+[.)](?=\s)", re.MULTILINE)


def content_numbers(text):
    """Numbers in the text that state a fact, without citations and list markers."""
    text = PASSAGE_REFERENCE.sub(" ", text or "")
    text = LIST_MARKER.sub(" ", text)
    return find_numbers(text)


def numeric_spans(qa):
    """One row per hallucinated span that contains at least one content number."""
    rows = []
    for answer in qa.itertuples():
        passage_numbers = set(content_numbers(answer.passages))
        for span in answer.labels:
            numbers = content_numbers(span["text"])
            if not numbers:
                continue
            missing = [n for n in numbers if n not in passage_numbers]
            rows.append({
                "response_id": answer.id,
                "model": answer.model,
                "split": answer.split,
                "question": answer.question,
                "label_type": span["label_type"],
                "span": span["text"],
                "numbers": " | ".join(numbers),
                "missing_from_passages": " | ".join(missing),
                "number_missing": bool(missing),
                "annotator_note": span["meta"],
                "passages": answer.passages,
                "response": answer.response,
            })
    return pd.DataFrame(rows)


def main():
    qa = load_qa()
    labelled = qa[qa["labels"].str.len() > 0]
    print(f"RAGTruth QA: {len(qa)} answers, {len(labelled)} with at least one hallucinated span")

    spans = numeric_spans(qa)
    all_spans = sum(len(x) for x in qa["labels"])
    print(f"Hallucinated spans: {all_spans}, of which {len(spans)} contain a number"
          f" ({spans['response_id'].nunique()} answers)")
    print(f"Spans with a number that does not appear in the passages: {spans['number_missing'].sum()}"
          f" ({spans[spans['number_missing']]['response_id'].nunique()} answers)")

    print("\nBy label type (all numeric spans / with a missing number):")
    by_type = spans.groupby("label_type")["number_missing"].agg(["size", "sum"])
    for label_type, row in by_type.iterrows():
        print(f"   {label_type:22s} {row['size']:4d} / {row['sum']:4d}")

    print("\nBy split (all numeric spans / with a missing number):")
    by_split = spans.groupby("split")["number_missing"].agg(["size", "sum"])
    for split, row in by_split.iterrows():
        print(f"   {split:6s} {row['size']:4d} / {row['sum']:4d}")

    spans["is_numeric_error"] = ""
    spans["error_type"] = ""
    PROCESSED.mkdir(exist_ok=True)
    # utf-8-sig so that Excel shows symbols such as ° correctly
    out = PROCESSED / "ragtruth_numeric_candidates.csv"
    spans.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(spans)} candidates to data/processed/{out.name}")

    # A fixed sample to check by hand: every test-split candidate, topped up from train.
    test = spans[spans["split"] == "test"]
    train = spans[spans["split"] == "train"].sample(SAMPLE_SIZE - len(test), random_state=SEED)
    sample = pd.concat([test, train]).reset_index(drop=True)
    sample.insert(0, "row", range(1, len(sample) + 1))
    columns = ["row", "response_id", "split", "label_type", "question", "span", "numbers",
               "missing_from_passages", "annotator_note", "is_numeric_error", "error_type",
               "response", "passages"]
    out = PROCESSED / "ragtruth_numeric_to_label.csv"
    sample[columns].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {len(sample)} rows to check by hand to data/processed/{out.name}")


if __name__ == "__main__":
    main()
