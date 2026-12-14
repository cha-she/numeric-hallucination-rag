"""Objective 4: test the number checker on data it was not developed on.

The checker's rules were refined by looking at its mistakes on the numerical
test set, so its score there is a development score. These three checks use
other data:

1. SIGIR 2026: the 461 labelled answers, compared with the published
   number detector (precision 0.445, recall 1.000, F1 0.616 on the 164
   answers that contain a number).
2. Real errors: the RAGTruth spans hand-labelled as numerical errors
   (data/processed/ragtruth_numeric_labels.csv). Caught = the checker marks a
   number inside the labelled span as not supported.
3. Real correct answers: RAGTruth train-split answers with no hallucination
   label that contain a number (the test set was built from the test split).
   Every flag here is a false alarm, unless the annotators missed an error.

Run from the project folder:
    python -m src.evaluate_numcheck
"""
from pathlib import Path

import pandas as pd

from src.baselines import exact_match_heuristic, find_numbers
from src.metrics import scores
from src.numcheck import check_answer, extract_quantities
from src.ragtruth_data import load_qa
from src.sigir_data import load_labelled, to_binary

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def verdict(answer, passages, question=""):
    return check_answer(answer, passages, question)["verdict"].replace("NO_NUMBERS", "CORRECT")


def sigir_check():
    df = to_binary(load_labelled())
    df["numcheck"] = [verdict(a, s, q) for a, s, q in zip(df["answer"], df["sources"], df["query"])]
    df["exact_match"] = [exact_match_heuristic(a, s).replace("NO_NUMBERS", "CORRECT")
                         for a, s in zip(df["answer"], df["sources"])]
    with_numbers = df[[bool(find_numbers(a)) for a in df["answer"]]]
    rows = [{"data": "SIGIR, published number detector", "n": 164, "precision": 0.445,
             "recall": 1.0, "f1": 0.616, "false_alarm_rate": 1.0}]
    for name in ["exact_match", "numcheck"]:
        for label, part in [("answers with numbers", with_numbers), ("all 461 answers", df)]:
            s = scores(part["gold"], part[name])
            rows.append({"data": f"SIGIR, {name}, {label}", "n": s["n"], "precision": s["precision"],
                         "recall": s["recall"], "f1": s["f1"], "false_alarm_rate": s["fpr"]})
    return pd.DataFrame(rows)


def flagged_inside(answer, passages, question, span):
    """Does the checker flag a quantity that lies inside the labelled span?"""
    start = answer.find(span)
    if start < 0:
        return None
    end = start + len(span)
    result = check_answer(answer, passages, question)
    flagged = {text for text, status, _ in result["quantities"] if status != "SUPPORTED"}
    return any(q.text in flagged and start <= q.start < end for q in extract_quantities(answer))


def real_error_check():
    spans = pd.read_csv(PROCESSED / "ragtruth_numeric_to_label.csv").drop(columns=["is_numeric_error", "error_type"])
    labels = pd.read_csv(PROCESSED / "ragtruth_numeric_labels.csv")
    errors = spans.merge(labels, on=["row", "response_id"])
    errors = errors[errors["is_numeric_error"] == "yes"].copy()
    errors["caught"] = [flagged_inside(a, p, q, s) for a, p, q, s in
                        zip(errors["response"], errors["passages"], errors["question"], errors["span"])]
    errors = errors[errors["caught"].notna()]
    by_type = errors.groupby("error_type")["caught"].agg(["size", "mean"]).rename(
        columns={"size": "n", "mean": "caught"})
    by_type.loc["all"] = [len(errors), errors["caught"].mean()]
    by_type["caught"] = (100 * by_type["caught"]).round(1)
    return by_type.sort_values("n", ascending=False), errors


def clean_answer_check():
    qa = load_qa()
    clean = qa[(qa["split"] == "train") & (qa["labels"].apply(len) == 0)].copy()
    clean["verdict"] = [check_answer(a, p, q)["verdict"] for a, p, q in
                        zip(clean["response"], clean["passages"], clean["question"])]
    with_numbers = clean[clean["verdict"] != "NO_NUMBERS"]
    return with_numbers


def main():
    RESULTS.mkdir(exist_ok=True)

    print("1. SIGIR 2026 (461 labelled answers, FAILURE = positive class)")
    sigir = sigir_check()
    print(sigir.to_string(index=False))
    sigir.to_csv(RESULTS / "numcheck_sigir.csv", index=False)

    print("\n2. Real numerical errors in RAGTruth (hand-labelled spans): % caught")
    by_type, errors = real_error_check()
    print(by_type.to_string())
    by_type.to_csv(RESULTS / "numcheck_real_errors.csv")

    print("\n3. Correct RAGTruth answers (train split, no hallucination label, with numbers)")
    clean = clean_answer_check()
    rate = (clean["verdict"] == "FAILURE").mean()
    print(f"   {len(clean)} answers, false alarm rate {rate:.3f}")
    pd.DataFrame([{"answers": len(clean), "false_alarm_rate": round(rate, 3)}]).to_csv(
        RESULTS / "numcheck_clean_answers.csv", index=False)


if __name__ == "__main__":
    main()
