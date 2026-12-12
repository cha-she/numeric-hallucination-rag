"""Objective 1, part 1: check the SIGIR 2026 paper's numbers against its released data.

Run from the project folder:
    python -m src.check_released_results
"""
from src.metrics import scores
from src.sigir_data import load_all_released_predictions, load_labelled, load_released_predictions, to_binary

PUBLISHED = {"precision": 0.445, "recall": 1.000, "f1": 0.616}


def main():
    labelled = load_labelled()
    print("1. Label counts (paper: CORRECT 270, PARTIAL 172, IRRELEVANT 36, HALLUCINATION 19, REFUSE 3)")
    print("  ", labelled["label"].value_counts().to_dict())

    binary = to_binary(labelled)
    print("\n2. Binary task (paper: 461 answers, 270 CORRECT vs 191 FAILURE)")
    print("  ", len(binary), binary["gold"].value_counts().to_dict())

    pred = load_released_predictions()
    with_numbers = pred[pred["has_number"]]
    print("\n3. Answers containing a number (paper: 170, repository README: 164)")
    print("  ", len(with_numbers))

    s = scores(with_numbers["binary_label"], with_numbers["number_pred"])
    print("\n4. Number heuristic from the released predictions, on those answers")
    print(f"   ours:      precision {s['precision']}, recall {s['recall']}, f1 {s['f1']}")
    print(f"   published: precision {PUBLISHED['precision']}, recall {PUBLISHED['recall']}, f1 {PUBLISHED['f1']}")

    same_as_has_number = ((pred["number_pred"] == "FAILURE") == pred["has_number"]).all()
    print("\n5. Is the heuristic's decision identical to 'the answer contains a number'?")
    print("  ", same_as_has_number)
    failures_with_numbers = (with_numbers["binary_label"] == "FAILURE").sum()
    print(f"   Failures among answers with numbers: {failures_with_numbers} of {len(with_numbers)}"
          f" = {failures_with_numbers / len(with_numbers):.3f}")

    check_other_methods()


# Paper, Table 2 (all 461 answers) and Table 3 (recall on the 73 numerical failures)
PUBLISHED_TABLE_2 = {
    "semantic_pred": ("Semantic similarity", 0.424, 0.571, 0.487),
    "bertscore_pred": ("BERTScore", 0.430, 0.712, 0.536),
    "gpt_pred": ("GPT-4o-mini", 0.551, 0.257, 0.350),
}
PUBLISHED_TABLE_3 = {"semantic_pred": 0.479, "bertscore_pred": 0.671, "gpt_pred": 0.257, "number_pred": 1.000}


def check_other_methods():
    df = load_all_released_predictions()

    print("\n6. Table 2: the other methods on all 461 answers (ours / published)")
    for column, (name, p, r, f) in PUBLISHED_TABLE_2.items():
        s = scores(df["binary_label"], df[column])
        print(f"   {name:20s} precision {s['precision']} / {p}   recall {s['recall']} / {r}   f1 {s['f1']} / {f}")

    numeric_failures = df[(df["binary_label"] == "FAILURE") & df["has_number"]]
    print(f"\n7. Table 3: recall on the {len(numeric_failures)} failures that contain a number (ours / published)")
    for column, published in PUBLISHED_TABLE_3.items():
        caught = int((numeric_failures[column] == "FAILURE").sum())
        print(f"   {column:15s} {caught:2d} of {len(numeric_failures)} = "
              f"{caught / len(numeric_failures):.3f} / {published}")
    print("   Note: 0.257 x 73 = 18.8 is not a whole number. 0.257 is GPT-4o-mini's recall on all"
          " 191 failures (49 of 191), shown in Table 2.")


if __name__ == "__main__":
    main()
