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

## 13 Dec 2026 - Qwen3-8B answers

Notebook: `notebooks/generate_answers.ipynb`, output `data/processed/answers_Qwen3-8B.csv`

- 300 answers, none empty, no thinking text. 115 contain a number.
- The number checker flags 3; all 3 are real problems when checked by hand
  (`data/processed/qwen_number_checks.csv`): an invented count, an oven
  temperature and time not in the passages, and 350 degrees where the passage
  says 375. So about 2.6% of the answers with numbers, compared with the
  2023 models in RAGTruth (to be counted the same way).
- A first exact-text check flagged 10, but 7 were false alarms: numbers from
  the question, step numbers, ranges ("$100-$300") and number words.
- Detectors run in Colab (`notebooks/run_detectors.ipynb`); LettuceDetect took
  about 1 minute for the 949 test examples on a T4.

## 14 Dec 2026 - Number checker (Objective 4, stage 1)

Code: `src/numcheck.py`, tests `tests/test_numcheck.py`, scores
`python -m src.score_detectors` and `python -m src.evaluate_numcheck`

- Finds each quantity (number + unit, currency, percent, year, day), converts
  units with pint, and matches against the passages and the question:
  plain numbers must be equal at the precision written, "about/around" allows
  10% with a shared context word, a bracketed conversion may match the value
  before it within 3%, years and days must be equal. Limits ("at least",
  "up to") are not hedges. A unit conflict ("24 days" when the passage says
  "24 hours") is a contradiction.
- Test set (949): precision 0.966, recall 0.907, F1 0.935, false alarms 4.7%,
  about 3-15 ms per answer. Caught: value 96%, unit 94%, date 100%,
  rounding 78%. Wrongly flagged: originals 3.6%, "about" roundings 12%,
  conversions 6.5%. Exact-match heuristic: F1 0.197.
- These rules were refined by reading the checker's mistakes on this same
  set, so this is a development score. Changes made and why:
  1. a number with a unit is not supported by the same number with no unit
     or another unit;
  2. only approximation words are hedges, and only in the answer;
  3. loose matches need a shared context word;
  4. loose unit spellings in passages ("375 degree F", "250 F", "79 degrees")
     and ranges with "or"/"and";
  5. number words in the passages ("five to seven hours").
  A context-conflict rule was also tried (F1 0.936 -> 0.937) and left off.
- Remaining misses: the changed value appears elsewhere in the passage for
  another thing (context errors), and passages with no scale ("79 degrees").
- Unseen data:
  - Real RAGTruth numerical errors (150 hand-labelled spans): 54.7% caught;
    invented numbers about 69%. Correct conversions that RAGTruth marked as
    hallucinations are accepted on purpose, which explains most misses.
  - 1,427 RAGTruth train answers with no hallucination label and a number:
    5.8% flagged (false alarms, or errors the annotators missed).
  - SIGIR 461: only 4 of the 191 failures contain a number missing from the
    sources, so a number check alone cannot recover them (F1 0.05 on all 461,
    precision 0.71). The published 0.616 comes from flagging every answer
    with a number (precision = share of failures). The hybrid with a
    meaning-based detector is needed here; scored by `python -m src.hybrid`.

## 14 Dec 2026 - Detectors and hybrid on SIGIR (461)
- Ran LettuceDetect, HHEM and MiniCheck on the 461 SIGIR answers in Colab
  (notebook section 6), saved as results/detector_predictions/sigir_*.csv.
  `python -m src.hybrid` scores everything into results/hybrid_scores.csv.
- All 461 answers (F1 / false alarm rate): numcheck 0.051 / 0.007,
  LettuceDetect 0.126 / 0.007, HHEM 0.239 / 0.030, MiniCheck 0.393 / 0.126.
  Best hybrid: numcheck OR MiniCheck 0.403 / 0.130; numcheck OR HHEM 0.253 / 0.033.
- The 157 answers where my extractor finds a number (the paper counts 164),
  69 of them failures:
  - flag every answer with a number: P 0.439, R 1.0, F1 0.611, false alarms 100%.
    This matches the published 0.445 / 1.0 / 0.616, so the published number
    detector is this trivial baseline.
  - numcheck: P 0.714, R 0.072, F1 0.132, false alarms 2.3%.
  - numcheck OR MiniCheck: P 0.564, R 0.319, F1 0.407, false alarms 19.3%.
- Meaning: SIGIR's FAILURE label is about the whole answer (wrong, incomplete,
  off-topic), not about number faithfulness; only 4 of 191 failures hold a
  number missing from the sources. Every detector scores low here. A high F1
  on SIGIR only comes from flagging everything, which is useless in practice
  (every correct answer with a number is also flagged). This is why an
  error-typed benchmark with controls is needed.

## 14 Dec 2026 - Tolerance sensitivity
- `python -m src.sensitivity` changes one tolerance at a time and re-scores
  the test set, the real RAGTruth errors and the clean RAGTruth answers
  (results/tolerance_sensitivity.csv).
- Hedge tolerance 5% / 10% / 15% / 20%: test F1 0.937 / 0.935 / 0.934 / 0.934,
  false alarms 4.7% throughout, rounding errors caught 77.9 -> 77.2%, real
  errors caught 54.7% and clean false alarms 5.8% unchanged.
- Conversion tolerance 1% / 3% / 5%: 1% wrongly flags more correct
  conversions (8.7% vs 6.5%) and gives test false alarms 5.2%; 3% and 5% are equal.
- So the results do not hinge on the exact values: few answers are hedged,
  and a loose match also needs a shared context word. 10% and 3% are kept.
- The 4 correct "about" roundings that are flagged are not tolerance problems:
  in 2 the flag is on another number in the answer (the original answer is
  flagged too), in 2 the rounded number has no shared context word with the
  passage (for example the answer is only "about $75,000").

## 14 Dec 2026 - Error analysis of the checker's misses (benchmark checks)
- 53 planted errors are missed: rounding 32, unit 11, value 10. Reading them:
  - Most are context errors: the changed number exists in the passage for
    another thing ("10 minutes to prep" supports a changed cook time of 10).
  - About 10 planted errors are not really errors: the new value is the other
    end of a range in the passage ("simmer for 15 to 20 minutes", 15 -> 20;
    "20 to 25 minutes", 25 -> 20). These labels should be CORRECT.
  - "79 degrees Fahrenheit" -> "Celsius" where the passage gives no scale.
- Some "correct conversion" controls are rounded to whole units, which is too
  coarse for small numbers: "2 feet (1 meters)" (really 0.61 m), "6 feet
  (2 meters)" (1.83 m), "5 feet (2 meters)". The checker accepts them because
  it compares at the answer's precision. A stricter rule for converted values
  (3% after conversion) was tried: it fixes "2 meters" being matched to
  "8 feet" (2.44 m) but flags these weak controls (ok_conversion 6.5% -> 28.3%),
  so it was reverted until the controls are fixed.
- Benchmark version 2 (planned): drop range-endpoint changes, write
  conversions to one decimal place for numbers under 10, rerun the three
  detectors in Colab, then apply the stricter conversion rule.

## 15 Dec 2026 - 2023 models vs current models (Llama-3.1-8B added)
Script: `python -m src.compare_models` (results/model_comparison.csv)
- Llama-3.1-8B-Instruct answered the same 300 questions (Colab, 4-bit, same
  prompt and temperature as RAGTruth). It says "Unable to answer based on
  given passages" in 156 of 300 answers (52%), so only 52 answers contain a number.
- The number checker was run on all eight models' answers to these 300
  questions. % of answers with numbers that it flags:
  - 2023: GPT-4 0.0%, GPT-3.5 2.6%, Llama-2-70B 12.2%, Llama-2-13B 17.0%,
    Llama-2-7B 22.7%, Mistral-7B 24.6%.
  - Current: Qwen3-8B 2.6% (3 flags, all real by hand), Llama-3.1-8B 0.0%.
- The checker's rates follow RAGTruth's human labels for the 2023 models
  (answers with a marked span containing a number: 0.7% to 23.1%).
- So current 8B open models make far fewer number errors than 2023 open
  models of the same size (2.6% and 0% vs 13-25%), close to GPT-3.5/GPT-4.
  Llama-3.1 mostly avoids errors by refusing to answer.
- Reading Llama's answers found one real error the checker misses: Job 1 is
  given the price of Job 4 (£180.00), a context error. So 0% flagged is a
  lower bound; a full hand check of all current-model answers with numbers
  (115 Qwen + 52 Llama) is still to do.
- Bug found and fixed on this new data: a price right after dots
  ("materials……..£180.00") was not read. After the fix all earlier results
  are unchanged; two 2023 models lose one flag each. Test added (34 pass).
