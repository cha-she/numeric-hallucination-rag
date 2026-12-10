# Research log

Short dated notes on what was done and what was found. Used later for the report.

## 10 Dec 2026 - Checking the SIGIR 2026 results against the released data

Script: `python -m src.check_released_results`

- Label counts match the paper exactly (270 / 172 / 36 / 19 / 3).
- The binary task gives 461 answers, 270 CORRECT and 191 FAILURE, as in the paper.
- 164 answers contain a number in the released file. The paper says 170, the
  repository README says 164.
- The released number-heuristic predictions reproduce the published scores
  exactly: precision 0.445, recall 1.000, F1 0.616.
- However, those predictions are identical to "flag every answer that contains
  a number": all 164 such answers are flagged, all 297 others are not.
  73 of the 164 are real failures, which is where 0.445 comes from.
- So the published 73 "numerical failures" are the failures that contain a
  number, not necessarily numbers missing from the sources.
- The heuristic's code is not in the repository, so it cannot be checked
  whether the original implementation behaved differently.

Next: implement the heuristic as the paper describes it (compare each number
with the sources) and see how it scores.
