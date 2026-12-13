"""Answers from a current Gemini model on the free tier of the Gemini API.

Same 300 questions and same prompt as notebooks/generate_answers.ipynb.

Setup (once):
    pip install google-genai
    Create a free API key at https://aistudio.google.com (Get API key) and set it
    in the terminal for this session only, never in the code:
        $env:GEMINI_API_KEY = "..."

Run from the project folder, with a model name that AI Studio lists as free:
    python -m src.generate_gemini --model <model name>

Answers are saved after every question, so the script can be stopped and run
again; it skips questions that already have an answer.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
TEMPERATURE = 0.7            # same as RAGTruth
WAIT_SECONDS = 6             # stay under the free tier's requests-per-minute limit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Gemini model name, as listed in Google AI Studio")
    args = parser.parse_args()

    from google import genai                    # imported here so the rest of the project does not need it
    from google.genai import types

    client = genai.Client()                     # reads GEMINI_API_KEY from the environment
    config = types.GenerateContentConfig(temperature=TEMPERATURE, max_output_tokens=2048)

    questions = pd.read_csv(PROCESSED / "generation_questions.csv", dtype={"source_id": str})
    out = PROCESSED / f"answers_{args.model}.csv"
    done = pd.read_csv(out, dtype={"source_id": str}) if out.exists() else pd.DataFrame(
        columns=["source_id", "model", "response"])
    todo = questions[~questions["source_id"].isin(done["source_id"])]
    print(f"{len(questions)} questions, {len(done)} already answered, {len(todo)} to go")

    for row in todo.itertuples():
        for attempt in range(3):
            try:
                reply = client.models.generate_content(model=args.model, contents=row.prompt, config=config)
                break
            except Exception as error:          # rate limit or network: wait and try again
                print(f"   {row.source_id}: {error.__class__.__name__}, waiting 60 s")
                time.sleep(60)
        else:
            print("   giving up for now; run the script again later")
            return
        done.loc[len(done)] = [row.source_id, args.model, (reply.text or "").strip()]
        done.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{len(done)}/{len(questions)}")
        time.sleep(WAIT_SECONDS)


if __name__ == "__main__":
    main()
