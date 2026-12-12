"""Objective 1, part 2: score the exact-match heuristic, implemented as the paper
describes it, on the SIGIR 2026 data. Saves per-answer predictions to results/.

Run from the project folder:
    python -m src.score_heuristic
"""
from pathlib import Path

from src.baselines import NUMBER_PATTERN, PAPER_PATTERN, exact_match_heuristic, find_numbers
from src.metrics import scores
from src.sigir_data import load_labelled, to_binary

RESULTS = Path(__file__).resolve().parent.parent / "results"


def report(name, df, column):
    numeric = df[df[column] != "NO_NUMBERS"]
    on_numeric = scores(numeric["gold"], numeric[column])
    on_all = scores(df["gold"], df[column].replace("NO_NUMBERS", "CORRECT"))
    print(f"\n{name}")
    print(f"   answers with numbers: {len(numeric)}")
    print(f"   on those answers:  precision {on_numeric['precision']}, recall {on_numeric['recall']},"
          f" f1 {on_numeric['f1']}, false alarms {on_numeric['fpr']}")
    print(f"   on all 461:        precision {on_all['precision']}, recall {on_all['recall']},"
          f" f1 {on_all['f1']}")


def main():
    df = to_binary(load_labelled())

    df["heuristic_paper_pattern"] = [exact_match_heuristic(a, s, PAPER_PATTERN) for a, s in zip(df["answer"], df["sources"])]
    df["heuristic"] = [exact_match_heuristic(a, s) for a, s in zip(df["answer"], df["sources"])]

    print("Published (released predictions): precision 0.445, recall 1.000, f1 0.616 on 164 answers")
    report("A. Pattern exactly as printed in the paper (\\d+\\.\\d*)", df, "heuristic_paper_pattern")
    report("B. Pattern for whole numbers, decimals and commas", df, "heuristic")

    # How many failures really contain a number that does not appear in the sources?
    def has_missing_number(answer, sources):
        source_numbers = set(find_numbers(sources))
        return any(n not in source_numbers for n in find_numbers(answer))

    df["has_missing_number"] = [has_missing_number(a, s) for a, s in zip(df["answer"], df["sources"])]
    failures = df[df["gold"] == "FAILURE"]
    print("\nC. Failures (191) containing at least one number absent from the sources:",
          int(failures["has_missing_number"].sum()))
    print("   Correct answers (270) containing a number absent from the sources:",
          int(df[df["gold"] == "CORRECT"]["has_missing_number"].sum()))

    print("\nD. Effect of the threshold (pattern B, on answers with numbers; for information only,")
    print("   the paper's 0.5 was chosen on a development split that is not identified in the data)")
    for t in [0.0, 0.25, 0.5, 0.75]:
        pred = [exact_match_heuristic(a, s, threshold=t) for a, s in zip(df["answer"], df["sources"])]
        sub = [(g, p) for g, p in zip(df["gold"], pred) if p != "NO_NUMBERS"]
        s = scores([g for g, _ in sub], [p for _, p in sub])
        print(f"   threshold {t}: precision {s['precision']}, recall {s['recall']}, f1 {s['f1']}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "sigir_heuristic_predictions.csv"
    df[["query_id", "label", "gold", "heuristic_paper_pattern", "heuristic", "has_missing_number"]].to_csv(out, index=False)
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
