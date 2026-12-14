"""Objective 3: score every detector on the numerical test set, error type by error type.

Detectors scored here:
    flag_any_number  flags every answer that contains a number (what the released
                     SIGIR predictions do)
    exact_match      the SIGIR heuristic as the paper describes it (src/baselines.py)
    numcheck         our number checker (src/numcheck.py), runs here on the laptop
    lettucedetect, hhem, minicheck
                     read from results/detector_predictions/<name>.csv, made in
                     notebooks/run_detectors.ipynb (skipped if the file is not there yet)

Two tables are printed and saved to results/:
    detector_scores_overall.csv   precision, recall, F1, false-alarm rate, time
    detector_scores_by_type.csv   % of examples flagged, per type. For the error types
                                  (value, unit, date, rounding) higher is better; for
                                  the correct ones (original, ok_rounding, ok_conversion)
                                  lower is better.

Run from the project folder:
    python -m src.score_detectors
"""
import time
from pathlib import Path

import pandas as pd

from src.baselines import exact_match_heuristic, find_numbers
from src.metrics import scores
from src.numcheck import check_answer

ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "data" / "processed" / "numeric_test_set.csv"
PREDICTIONS = ROOT / "results" / "detector_predictions"
RESULTS = ROOT / "results"
TYPE_ORDER = ["value", "unit", "date", "rounding", "original", "ok_rounding", "ok_conversion"]


def load_predictions(test):
    """One column per detector with FAILURE/CORRECT, plus mean seconds per example."""
    preds = test[["example_id", "gold", "type"]].copy()
    seconds = {}

    preds["flag_any_number"] = ["FAILURE" if find_numbers(a) else "CORRECT" for a in test["answer"]]
    preds["exact_match"] = [exact_match_heuristic(a, p).replace("NO_NUMBERS", "CORRECT")
                            for a, p in zip(test["answer"], test["passages"])]

    start = time.time()
    preds["numcheck"] = [check_answer(a, p, q)["verdict"].replace("NO_NUMBERS", "CORRECT")
                         for a, p, q in zip(test["answer"], test["passages"], test["question"])]
    seconds["numcheck"] = (time.time() - start) / len(test)

    for name in ["lettucedetect", "hhem", "minicheck"]:
        path = PREDICTIONS / f"{name}.csv"
        if not path.exists():
            print(f"(no predictions yet for {name}: {path.relative_to(ROOT)})")
            continue
        found = pd.read_csv(path)
        if len(found) < len(test):
            print(f"({name} has only {len(found)} of {len(test)} predictions; scoring what is there)")
        preds = preds.merge(found[["example_id", "pred"]].rename(columns={"pred": name}), on="example_id", how="left")
        seconds[name] = found["seconds"].mean()
    return preds, seconds


def main():
    test = pd.read_csv(TEST_SET)
    preds, seconds = load_predictions(test)
    detectors = [c for c in preds.columns if c not in ("example_id", "gold", "type")]

    overall = []
    for name in detectors:
        rows = preds[preds[name].notna()]
        s = scores(rows["gold"], rows[name])
        overall.append({"detector": name, "n": s["n"], "precision": s["precision"], "recall": s["recall"],
                        "f1": s["f1"], "false_alarm_rate": s["fpr"],
                        "ms_per_answer": round(seconds[name] * 1000, 1) if name in seconds else None})
    overall = pd.DataFrame(overall)
    print("\nOverall (FAILURE = positive class)")
    print(overall.to_string(index=False))

    by_type = pd.DataFrame({
        name: preds[preds[name].notna()].groupby("type")[name].apply(lambda p: round(100 * (p == "FAILURE").mean(), 1))
        for name in detectors}).reindex(TYPE_ORDER)
    by_type.insert(0, "n", preds.groupby("type").size().reindex(TYPE_ORDER))
    print("\n% flagged as FAILURE, by type")
    print("(value/unit/date/rounding are errors: higher is better;"
          " original/ok_rounding/ok_conversion are correct: lower is better)")
    print(by_type.to_string())

    RESULTS.mkdir(exist_ok=True)
    overall.to_csv(RESULTS / "detector_scores_overall.csv", index=False)
    by_type.to_csv(RESULTS / "detector_scores_by_type.csv")
    print("\nSaved results/detector_scores_overall.csv and results/detector_scores_by_type.csv")


if __name__ == "__main__":
    main()
