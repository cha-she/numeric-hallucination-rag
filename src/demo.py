"""Live demo of the number checker.

    python -m src.demo                 prepared examples, one per error type
    python -m src.demo --own           type your own passage and answer
    python -m src.demo --qwen          the real errors found in Qwen3-8B answers

For each answer it shows every quantity, whether the passages support it and why,
next to what the exact-match heuristic from the SIGIR paper says.
"""
import sys

import pandas as pd

from src.baselines import exact_match_heuristic
from src.numcheck import check_answer

PASSAGE = ("Preheat the oven to 450°F. Roast the chicken for 45 minutes, then let it rest for "
           "10 minutes. A whole chicken of 5 pounds feeds about 4 people. In 2015 the average "
           "price was $257,000 for a house in the area.")

EXAMPLES = [
    ("Copied correctly", "Roast the chicken at 450°F for 45 minutes."),
    ("Value error", "Roast the chicken at 450°F for 54 minutes."),
    ("Unit error", "Roast the chicken at 450°F for 45 hours."),
    ("Date error", "In 2018 the average house price was $257,000."),
    ("Rounding error", "The average house price was $300,000."),
    ("Correct rounding (should NOT be flagged)", "The average house price was about $260,000."),
    ("Correct conversion (should NOT be flagged)", "Preheat the oven to 450°F (232°C)."),
    ("Wrong conversion", "Preheat the oven to 450°F (300°C)."),
]

GREEN, RED, BOLD, END = "\033[92m", "\033[91m", "\033[1m", "\033[0m"


def show(title, answer, passages, question=""):
    result = check_answer(answer, passages, question)
    baseline = exact_match_heuristic(answer, passages)
    colour = RED if result["verdict"] == "FAILURE" else GREEN
    print(f"\n{BOLD}{title}{END}")
    print(f"  Answer: {answer}")
    for text, status, reason in result["quantities"]:
        mark = GREEN + "OK " if status == "SUPPORTED" else RED + "!! "
        print(f"    {mark}{text:<22}{status:<13}{END}{reason}")
    print(f"  Number checker: {colour}{result['verdict']}{END}    "
          f"SIGIR exact-match heuristic: {baseline}")


def prepared():
    print(f"{BOLD}Passage:{END} {PASSAGE}")
    for title, answer in EXAMPLES:
        show(title, answer, PASSAGE)


def own():
    print("Type the passage, then the answer (an empty line ends each).")
    while True:
        passage = read_block("Passage")
        if not passage:
            return
        show("Your example", read_block("Answer"), passage)


def read_block(name):
    print(f"\n{name}:")
    lines = []
    while (line := input()) != "":
        lines.append(line)
    return " ".join(lines)


def qwen():
    answers = pd.read_csv("data/processed/answers_Qwen3-8B.csv")
    questions = pd.read_csv("data/processed/generation_questions.csv")
    data = answers.merge(questions, on="source_id")
    for source_id in [15515, 15300, 14447, 14481]:
        row = data[data["source_id"] == source_id].iloc[0]
        show(f"Qwen3-8B: {row.question}", row.response, row.passages, row.question)


if __name__ == "__main__":
    {"--own": own, "--qwen": qwen}.get(sys.argv[1] if len(sys.argv) > 1 else "", prepared)()
