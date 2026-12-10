"""Loading the SIGIR 2026 numerical-hallucination data (Singha Roy, 2026).

The data lives in data/raw/sigir2026-numerical-hallucinations/data/ and is
downloaded separately (see data/raw/README.md).
"""
import ast
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "sigir2026-numerical-hallucinations" / "data"


def _join_passages(cell):
    """source_docs is stored as the text of a Python list. Turn it into one string."""
    try:
        passages = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return str(cell)
    if isinstance(passages, list):
        return "\n".join(str(p) for p in passages)
    return str(passages)


def load_labelled():
    """All 500 labelled answers, with the passages joined into one 'sources' column."""
    df = pd.read_csv(DATA_DIR / "labeled_data_with_context.csv")
    df["answer"] = df["answer"].fillna("")
    df["sources"] = df["source_docs"].map(_join_passages)
    return df


def to_binary(df):
    """The paper's binary task: PARTIAL and HALLUCINATION become FAILURE,
    IRRELEVANT and REFUSE are dropped. Should leave 461 answers (270 vs 191)."""
    keep = df[df["label"].isin(["CORRECT", "PARTIAL", "HALLUCINATION"])].copy()
    keep["gold"] = keep["label"].map(lambda x: "CORRECT" if x == "CORRECT" else "FAILURE")
    return keep.reset_index(drop=True)


def load_released_predictions():
    """The author's saved predictions, including the number heuristic (number_pred)."""
    return pd.read_csv(DATA_DIR / "baseline_predictions_detailed.csv")
