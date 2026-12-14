"""Do current models still make number errors? 2023 models vs current models.

The same 300 RAGTruth questions (data/processed/generation_questions.csv) were
answered by the six 2023 models in RAGTruth and, with the same prompt and
temperature, by two current free models (notebooks/generate_answers.ipynb).
The number checker is run on every answer, so all eight models are measured
with the same instrument.

Columns of results/model_comparison.csv:
    with_numbers        answers that contain at least one quantity
    flagged             answers the checker flags (some may be false alarms)
    refused             answers that say they cannot answer from the passages
                        (the RAGTruth prompt allows this)
    flagged_pct         flagged / with_numbers
    human_numeric       2023 models only: answers where RAGTruth's annotators
                        marked a hallucinated span that contains a number
    human_numeric_pct   human_numeric / with_numbers
    confirmed           current models only: flags confirmed as real errors by
                        hand (data/processed/<model>_number_checks.csv)

Run from the project folder:
    python -m src.compare_models
"""
from pathlib import Path

import pandas as pd

from src.numcheck import check_answer
from src.ragtruth_data import load_qa
from src.ragtruth_numeric_spans import content_numbers

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CURRENT = {
    "Qwen3-8B (2025)": ("answers_Qwen3-8B.csv", "qwen_number_checks.csv"),
    "Llama-3.1-8B (2024)": ("answers_Llama-3.1-8B-Instruct.csv", "llama_number_checks.csv"),
}


def check_all(answers):
    results = [check_answer(r, p, q) for r, p, q in
               zip(answers["response"], answers["passages"], answers["question"])]
    answers = answers.copy()
    answers["verdict"] = [r["verdict"] for r in results]
    answers["problems"] = [" | ".join(f"{t}: {s.lower()} ({why})" for t, s, why in r["quantities"]
                                      if s != "SUPPORTED") for r in results]
    return answers


def summary(name, year, answers, human=None, confirmed=None):
    with_numbers = (answers["verdict"] != "NO_NUMBERS").sum()
    flagged = (answers["verdict"] == "FAILURE").sum()
    refused = answers["response"].str.contains("unable to answer", case=False).sum()
    row = {"model": name, "year": year, "answers": len(answers), "refused": refused, "with_numbers": with_numbers,
           "flagged": flagged, "flagged_pct": round(100 * flagged / with_numbers, 1)}
    if human is not None:
        row["human_numeric"] = human
        row["human_numeric_pct"] = round(100 * human / with_numbers, 1)
    if confirmed is not None:
        row["confirmed"] = confirmed
        row["confirmed_pct"] = round(100 * confirmed / with_numbers, 1)
    return row


def main():
    questions = pd.read_csv(PROCESSED / "generation_questions.csv")
    qa = load_qa()
    qa["source_id"] = qa["source_id"].astype(int)
    old = qa[qa["source_id"].isin(questions["source_id"])]
    rows = []

    for model, answers in old.groupby("model"):
        answers = check_all(answers)
        human = sum(any(content_numbers(span["text"]) for span in labels) for labels in answers["labels"])
        rows.append(summary(model, 2023, answers, human=human))

    for name, (answer_file, check_file) in CURRENT.items():
        path = PROCESSED / answer_file
        if not path.exists():
            print(f"(skipping {name}: no {path.relative_to(ROOT)})")
            continue
        answers = pd.read_csv(path).merge(questions[["source_id", "question", "passages"]], on="source_id")
        answers = check_all(answers)
        checks = PROCESSED / check_file
        confirmed = None
        if checks.exists():
            hand = pd.read_csv(checks)
            confirmed = int(((hand["checker_verdict"] == "FAILURE") & (hand["hand_verdict"] == "error")).sum())
        else:
            flagged = answers[answers["verdict"] == "FAILURE"][["source_id", "question", "response", "problems"]]
            out = PROCESSED / check_file.replace("checks", "flagged")
            flagged.to_csv(out, index=False)
            print(f"{name}: {len(flagged)} flagged answers saved to {out.relative_to(ROOT)} for checking by hand")
        rows.append(summary(name, int(name[-5:-1]), answers, confirmed=confirmed))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    print("Saved results/model_comparison.csv")


if __name__ == "__main__":
    main()
