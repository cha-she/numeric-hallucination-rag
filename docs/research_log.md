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

## 10 Dec 2026 - The heuristic as the paper describes it

Script: `python -m src.score_heuristic` (tests: `python -m pytest tests`)

- The number pattern printed in the paper (`\d+\.\d*`) only finds numbers with a
  decimal point. With it, only 42 answers contain a number, so it cannot be the
  pattern that was actually used.
- A pattern for whole numbers, decimals and comma-separated numbers finds numbers
  in exactly 170 answers, the figure given in the paper. The 164 in the released
  file must come from a different number-finding rule.
- Implemented as described (exact string match, flag if more than half of the
  answer's numbers are missing), the heuristic gets precision 0.50 but recall
  only 0.027 on the 170 answers. It flags almost nothing.
- Reason: only 4 of the 191 failures contain a number that does not appear in
  the sources (2 of the 270 correct answers do too). The released `context`
  column gives the same result. Looking at examples, most failures with numbers
  are PARTIAL answers whose numbers are correct but whose answer is incomplete.
- This is a lower bound: a number can appear in the sources but belong to a
  different thing. Exact matching cannot see that.
- Conclusion: the SIGIR data contains very few numerical fabrications, so it
  cannot be the main test of numerical-error detection. The error-typed test set
  (Objective 2) and the real numeric errors in RAGTruth become the main evidence.

## 12 Dec 2026 - Checking the other methods in Tables 2 and 3

Script: `python -m src.check_released_results` (sections 6 and 7)

- The released files also contain the predictions of semantic similarity,
  BERTScore and the GPT-4o-mini judge for all 461 answers.
- Table 2 reproduces exactly for all three methods.
- Table 3 (recall on the 73 failures that contain a number) reproduces for
  semantic similarity (35/73), BERTScore (49/73) and the heuristic (73/73).
- GPT-4o-mini catches 22 of the 73, which is 0.301, not the published 0.257.
  0.257 is its recall on all 191 failures (49/191). 0.257 x 73 is not a whole
  number, so it cannot be a recall on the 73.
- The heuristic's 100% recall on the 73 follows from how the 73 are defined:
  they are the failures that contain a number, and the released heuristic
  flags every answer that contains a number.

Objective 1 (reproduction) is complete. Next: Objective 2, the test set.

## 12 Dec 2026 - Real numerical errors in RAGTruth QA

Script: `python -m src.ragtruth_numeric_spans`, guide: `docs/labelling_guide.md`

- RAGTruth QA: 5,934 answers (989 questions x 6 models), 2,927 hallucinated spans.
- After removing citations ("Passage 2") and list markers, 666 spans contain a
  number; in 387 of them a number does not appear in the passages.
- A fixed sample of 200 (all 47 test-split spans + 153 from train, seed 42) was
  labelled: 150 are numerical errors, 50 are not (step numbers, names, examples).
- 101 of the 150 are invented numbers; 18 are correct unit conversions and 3 are
  correct sums that the annotators marked because they are not in the passages.
- Row 136: the annotators call 230-235 F = 110-118 C true; 118 C is wrong.
- Labels were pre-filled with AI help and must be checked by me; 30 rows to be
  labelled by a second person for Cohen's kappa.

## 12 Dec 2026 - Error-typed test set

Script: `python -m src.build_test_set` (code in `src/corrupt.py`, tests in `tests/test_corrupt.py`)

- Starting answers: 303 correct answers with a number found in the sources
  (RAGTruth QA test split with no hallucinated span, and SIGIR CORRECT answers).
  The RAGTruth train split is not used because some detectors were trained on it.
- Each answer gets one changed copy per error type that fits it: value, unit,
  date (years and days of the month), rounding (rounded to one significant
  figure and at least 10% away).
- Controls that stay correct: "about" + rounding within 2.5%, and a correct unit
  conversion added in brackets. A good detector should not flag them.
- Result: 949 examples: 567 FAILURE (value 231, unit 173, rounding 145, date 18)
  and 382 CORRECT (303 originals, 46 conversions, 33 roundings).
- Date errors are few (18) because few answers contain dates; report this.

## 12 Dec 2026 - Questions for current models

Script: `python -m src.select_questions`, notebook: `notebooks/generate_answers.ipynb`,
Gemini: `python -m src.generate_gemini --model <name>`

- Free models only. Qwen3-8B and Llama-3.1-8B-Instruct run on a free Colab T4
  (4-bit); a Gemini model runs on the free API tier.
- 803 RAGTruth QA questions have numbers in their passages. Chosen: all 116
  test-split ones plus 184 from train (seed 42) = 300.
- Same prompt as RAGTruth (its stored 'prompt' field) and the same temperature
  (0.7), so the 2023 and current answers can be compared on equal terms.
- Llama-3.1-8B is the newer version of the Llama-2 models in RAGTruth.
