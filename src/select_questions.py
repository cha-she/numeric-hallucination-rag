"""Choose the RAGTruth QA questions that current models will answer.

RAGTruth's answers come from 2023 models (GPT-3.5/4, Llama-2, Mistral-7B).
To see whether current models still make numerical errors, current free models
answer the same questions with the same prompt that RAGTruth used. Only
questions whose passages contain numbers are useful here.

Chosen: every test-split question with numbers in its passages, topped up with
train-split questions (fixed seed) to QUESTIONS in total.

Run from the project folder:
    python -m src.select_questions
"""
from pathlib import Path

import pandas as pd

from src.corrupt import find_numbers_with_positions
from src.ragtruth_data import load_qa

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
QUESTIONS = 300
SEED = 42


def main():
    qa = load_qa()
    questions = qa.drop_duplicates("source_id")[["source_id", "split", "question", "passages", "prompt"]]
    questions = questions[[len(find_numbers_with_positions(p)) > 0 for p in questions["passages"]]]
    print(f"RAGTruth QA questions with numbers in the passages: {len(questions)}"
          f" ({questions['split'].value_counts().to_dict()})")

    test = questions[questions["split"] == "test"]
    train = questions[questions["split"] == "train"].sample(QUESTIONS - len(test), random_state=SEED)
    chosen = pd.concat([test, train]).reset_index(drop=True)

    PROCESSED.mkdir(exist_ok=True)
    out = PROCESSED / "generation_questions.csv"
    chosen.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {len(chosen)} questions ({chosen['split'].value_counts().to_dict()}) to data/processed/{out.name}")


if __name__ == "__main__":
    main()
