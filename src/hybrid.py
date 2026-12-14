"""The two-stage number-aware hybrid detector (Objective 4).

Stage 1, the number checker (src/numcheck.py), looks at every quantity.
Stage 2, a meaning-based detector (LettuceDetect, HHEM or MiniCheck), looks at
the whole answer. Two ways of putting their verdicts together are compared:

    route   if the answer has numbers, the number checker decides;
            if it has none, the meaning-based detector decides.
    either  FAILURE if either stage says FAILURE. Catches number errors and
            meaning errors, at the cost of the false alarms of both.

Run from the project folder (needs results/detector_predictions/ from Colab):
    python -m src.hybrid
"""
from pathlib import Path

import pandas as pd

from src.metrics import scores
from src.numcheck import check_answer

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "results" / "detector_predictions"
RESULTS = ROOT / "results"
DATASETS = {
    "test set (949)": (ROOT / "data" / "processed" / "numeric_test_set.csv", ""),
    "SIGIR (461)": (ROOT / "data" / "processed" / "sigir_binary.csv", "sigir_"),
}
STAGE_TWO = ["lettucedetect", "hhem", "minicheck"]


def combine(number_verdict, other_verdict, mode):
    if mode == "route":
        return other_verdict if number_verdict == "NO_NUMBERS" else number_verdict
    if mode == "either":
        return "FAILURE" if "FAILURE" in (number_verdict, other_verdict) else "CORRECT"
    raise ValueError(mode)


def score_row(name, data, gold, pred):
    s = scores(gold, pred)
    return {"data": data, "detector": name, "n": s["n"], "precision": s["precision"],
            "recall": s["recall"], "f1": s["f1"], "false_alarm_rate": s["fpr"]}


def main():
    rows = []
    for data_name, (path, prefix) in DATASETS.items():
        data = pd.read_csv(path)
        data["numcheck"] = [check_answer(a, p, q)["verdict"] for a, p, q in
                            zip(data["answer"], data["passages"], data["question"].fillna(""))]
        rows.append(score_row("numcheck alone", data_name, data["gold"],
                              data["numcheck"].replace("NO_NUMBERS", "CORRECT")))
        for other in STAGE_TWO:
            file = PREDICTIONS / f"{prefix}{other}.csv"
            if not file.exists():
                print(f"(skipping {other} on {data_name}: no {file.relative_to(ROOT)})")
                continue
            merged = data.merge(pd.read_csv(file)[["example_id", "pred"]], on="example_id")
            rows.append(score_row(f"{other} alone", data_name, merged["gold"], merged["pred"]))
            for mode in ["route", "either"]:
                pred = [combine(n, o, mode) for n, o in zip(merged["numcheck"], merged["pred"])]
                rows.append(score_row(f"hybrid {mode}: numcheck + {other}", data_name, merged["gold"], pred))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print("\nPublished SIGIR number detector: precision 0.445, recall 1.000, F1 0.616 (164 answers with numbers)")
    table.to_csv(RESULTS / "hybrid_scores.csv", index=False)
    print("Saved results/hybrid_scores.csv")


if __name__ == "__main__":
    main()
