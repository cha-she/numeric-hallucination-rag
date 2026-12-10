"""Objective 1, part 1: check the SIGIR 2026 paper's numbers against its released data.

Run from the project folder:
    python -m src.check_released_results
"""
from src.metrics import scores
from src.sigir_data import load_labelled, load_released_predictions, to_binary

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


if __name__ == "__main__":
    main()
