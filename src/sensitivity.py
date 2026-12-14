"""How much do the number checker's results depend on its two tolerances?

HEDGE_TOLERANCE: how far a hedged number ("about 260,000") may be from the
passage value (default 10%).
CONVERSION_TOLERANCE: how far a converted value in brackets ("450°F (232°C)")
may be from the exact conversion (default 3%).

Each value is tried on the numerical test set, the real RAGTruth errors and
the clean RAGTruth answers, changing one tolerance at a time.

Run from the project folder:
    python -m src.sensitivity
"""
from pathlib import Path

import pandas as pd

import src.numcheck as numcheck
from src.evaluate_numcheck import clean_answer_check, real_error_check
from src.metrics import scores

ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "data" / "processed" / "numeric_test_set.csv"
RESULTS = ROOT / "results"

HEDGE_VALUES = [0.05, 0.10, 0.15, 0.20]
CONVERSION_VALUES = [0.01, 0.03, 0.05]


def evaluate(test):
    pred = [numcheck.check_answer(a, p, q)["verdict"].replace("NO_NUMBERS", "CORRECT")
            for a, p, q in zip(test["answer"], test["passages"], test["question"].fillna(""))]
    flagged = pd.Series(pred, index=test.index) == "FAILURE"
    s = scores(test["gold"], pred)
    by_type = (100 * flagged.groupby(test["type"]).mean()).round(1)
    real, _ = real_error_check()
    clean = clean_answer_check()
    return {
        "test_f1": s["f1"], "test_false_alarms": s["fpr"],
        "rounding_caught": by_type.get("rounding"), "ok_rounding_flagged": by_type.get("ok_rounding"),
        "ok_conversion_flagged": by_type.get("ok_conversion"), "unit_caught": by_type.get("unit"),
        "real_errors_caught": real.loc["all", "caught"],
        "clean_false_alarms": round((clean["verdict"] == "FAILURE").mean(), 3),
    }


def main():
    test = pd.read_csv(TEST_SET)
    hedge_default, conversion_default = numcheck.HEDGE_TOLERANCE, numcheck.CONVERSION_TOLERANCE
    rows = []
    for value in HEDGE_VALUES:
        numcheck.HEDGE_TOLERANCE = value
        rows.append({"tolerance": "hedge", "value": value, **evaluate(test)})
        print(rows[-1])
    numcheck.HEDGE_TOLERANCE = hedge_default
    for value in CONVERSION_VALUES:
        numcheck.CONVERSION_TOLERANCE = value
        rows.append({"tolerance": "conversion", "value": value, **evaluate(test)})
        print(rows[-1])
    numcheck.CONVERSION_TOLERANCE = conversion_default

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "tolerance_sensitivity.csv", index=False)
    print("Saved results/tolerance_sensitivity.csv")


if __name__ == "__main__":
    main()
