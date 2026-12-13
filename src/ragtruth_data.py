"""Loading the question-answering part of RAGTruth (Niu et al., ACL 2024).

RAGTruth has 2,965 source items in three tasks (QA, Summary, Data2txt). Each item
was answered by six models, and people marked the hallucinated parts of each
answer as spans. We use only the QA items: questions from MS MARCO with retrieved
passages, which is the same setting as the SIGIR 2026 data.

The data lives in data/raw/RAGTruth/dataset/ and is downloaded separately
(see data/raw/README.md).
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "RAGTruth" / "dataset"


def load_qa():
    """All QA answers, one row per answer (989 questions x 6 models = 5,934 rows).

    Columns: id, source_id, model, split, question, passages, response, labels.
    'labels' is a list of hallucinated spans, each a dict with start, end, text,
    label_type and meta (the annotator's note). An empty list means no hallucination.
    """
    responses = pd.read_json(DATA_DIR / "response.jsonl", lines=True, dtype={"id": str, "source_id": str})
    sources = pd.read_json(DATA_DIR / "source_info.jsonl", lines=True, dtype={"source_id": str})
    sources = sources[sources["task_type"] == "QA"].copy()
    sources["question"] = sources["source_info"].map(lambda info: info["question"])
    sources["passages"] = sources["source_info"].map(lambda info: info["passages"])

    qa = responses.merge(sources[["source_id", "question", "passages", "prompt"]], on="source_id")
    return qa[["id", "source_id", "model", "split", "question", "passages", "prompt", "response",
               "labels"]].reset_index(drop=True)
