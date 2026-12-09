# Detecting Numerical Hallucinations in Retrieval-Augmented Generation

Individual research project for **CO4301 Individual Research Design/Project**,
Department of Computer Engineering, University of Sri Jayewardenepura.

**Author:** N.K.C. Shehani (22/ENG/107)

## What this project is about

Retrieval-augmented generation (RAG) systems answer questions from retrieved
documents, but they still sometimes change a number, a unit or a date. Most
hallucination detectors compare meaning, so "1,520 mg" and "1,250 mg" look almost
the same to them and the error goes through.

A SIGIR 2026 study (Singha Roy) measured this problem: 38.2% of RAG failures in
its data involved fabricated numbers. Its exact-match number heuristic caught all
of them but had a precision of only 0.445, because it flags correct answers that
round a number or convert a unit.

This project:

1. reproduces that baseline,
2. builds a test set where each numerical error has a known type
   (value, unit, date, rounding),
3. evaluates existing detectors on it, error type by error type, and
4. proposes a hybrid detector that checks numbers, units and dates as quantities
   and leaves the rest to a semantic detector.

## Repository layout

```
src/            project code (number extraction, test-set builder, metrics, detectors)
tests/          small tests that check the code still behaves as expected
notebooks/      Google Colab notebooks for the GPU experiments
data/raw/       downloaded datasets (not committed, see below)
data/processed/ test sets built from the raw data
results/        prediction files and result tables
docs/           research notes and decisions
```

## Data

The raw datasets are downloaded separately and are not stored in this repository:

- SIGIR 2026 numerical-hallucination data:
  https://github.com/serasr/sigir2026-numerical-hallucinations (data CC BY 4.0)
- RAGTruth: https://github.com/ParticleMedia/RAGTruth (MIT licence)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Status

Work in progress.
