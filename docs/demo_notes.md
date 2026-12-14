# Progress demo - 15 Dec 2026

## What to show (pick by the time you get)

| Time given | Show |
|---|---|
| 3-5 min | Slides 2, 5, 6, 8 (problem, detectors, my checker, what is left) + `python -m src.demo` |
| 8-10 min | All 8 slides + live demo (recommended) |
| They ask for detail | `docs/research_explained.md` (every step and result) and the two charts in `results/charts/` |
| Live demo fails | Screenshot or screen recording of `python -m src.demo` made the night before |

Slides (8): cover · problem · Objective 1 SIGIR · Objective 2 benchmark · Objective 3 detectors ·
Objective 4 my checker · honest evaluation · live demo and what is left. Speaker notes are under each slide.

## Order of the demo (about 8-10 minutes)

1. **Problem (1 min).** RAG answers can get numbers wrong in ways that sound right:
   45 minutes becomes 45 hours, 2015 becomes 2018, $23,373 becomes $20,000.
   General detectors judge meaning, and a changed number barely changes meaning.

2. **Objective 1 - reproducing SIGIR 2026 (1 min).**
   - Table 2 reproduces exactly from the released predictions.
   - The released "number detector" flags every answer that contains a number:
     recall 1.0, precision 0.445 = just the share of failures. The exact-match
     heuristic as the paper describes it reaches F1 0.05-0.10.
   - Table 3: GPT-4o-mini catches 22/73 = 0.301, the paper prints 0.257 (= 49/191).
   - Only 4 of the 191 SIGIR failures contain a number missing from the sources.
   - I ran all detectors on SIGIR too. On the 157 answers with numbers,
     "flag every answer with a number" gives P 0.439 / R 1.0 / F1 0.611, the
     same as the published 0.445 / 1.0 / 0.616, but with 100% false alarms.
     Every real detector scores low (best: numcheck OR MiniCheck, F1 0.41),
     because SIGIR's FAILURE label is about the whole answer, not numbers.
     So SIGIR cannot measure number checking - the reason for my benchmark.

3. **Objective 2 - the benchmark (2 min).**
   - 949 examples: 303 correct answers (RAGTruth test split + SIGIR), each with
     one planted error per type: value 231, unit 173, rounding 145, date 18.
   - Controls that must NOT be flagged: "about" roundings (33) and correct unit
     conversions (46). This is what SIGIR did not have.
   - Real errors: 666 RAGTruth hallucinated spans contain a number; 200 labelled,
     150 are numerical errors (101 invented numbers, 18 correct conversions that
     the annotators still marked).
   - Current model: Qwen3-8B answered 300 questions with the RAGTruth prompt.
     3 of 115 answers with numbers have a number problem (2.6%).

4. **Objective 3 - existing detectors (2 min).** Show `results/charts/flagged_by_error_type.png`.
   - LettuceDetect and HHEM catch only ~17% of unit errors.
   - MiniCheck catches most errors but flags 52% of correct answers and 87% of
     correct conversions, and is about 200x slower.
   - LettuceDetect flags 70% of correct conversions.

5. **Objective 4 - my number checker (2 min).** Show `results/charts/overall_f1_false_alarms.png`,
   then run the demo live:
   ```
   python -m src.demo
   python -m src.demo --qwen
   ```
   - F1 0.935, false alarms 4.7%, ~5 ms per answer (development score).
   - Unseen data: 55% of real RAGTruth numerical errors caught; 5.8% false
     alarms on 1,427 correct RAGTruth answers; Qwen: flags exactly the 3 real cases.

6. **What is left (1 min)** - see below.

## Honest limitations to say before anyone asks

- The checker's rules were refined on the 949 test set, so 0.935 is a
  development score. The unseen-data results are the fair ones.
- Context errors: a number that exists in the passage but belongs to something
  else is accepted. This needs a meaning-based model - the reason for the hybrid.
- The labels of the 200 real spans were pre-filled with AI help and are being
  checked by me; a second person labels 30 for Cohen's kappa.
- Date errors are few (18).
- The planted errors are made by rules, so they may be easier than real ones.

## Likely viva questions

- *Why not just use GPT-4 / Claude as a judge?* Cost and reproducibility; free
  models only. An LLM judge is an optional extension.
- *Why accept correct conversions when RAGTruth marks them as hallucinations?*
  "450°F (232°C)" says the same thing as the passage; flagging it would make the
  detector fire on correct, helpful answers. This is a stated design choice.
- *Why 10% for "about"?* Planted correct roundings are within 2.5%, planted
  rounding errors are 10% or more away; 10% sits at that boundary. I tested
  5%, 10%, 15% and 20%: test F1 stays 0.934-0.937, false alarms stay 4.7%, and
  real-error and clean-answer results do not change. The conversion tolerance
  (1/3/5%) only matters at 1%, where more correct conversions get flagged.
- *Your F1 on SIGIR (0.13) is lower than the paper's 0.616 - why?* The 0.616
  comes from flagging every answer with a number (I reproduce it: 0.611). It
  flags 100% of correct answers too. SIGIR failures are mostly not number
  errors, so no number checker can score high there; precision 0.71 with 2%
  false alarms is the meaningful part.
- *Do current models still make number errors?* Fewer, but yes: Qwen3-8B
  invented a count and changed 375 to 350 degrees.

## What is left (the remaining ~20%)

(Done today: all detectors and the hybrid on SIGIR 461, compared with the
published F1 0.616.)

1. Hand-check all current-model answers with numbers (Llama-3.1-8B done: refuses 52%, 0% flagged, 1 context error found by hand).
2. Check the 200 labels myself; second labeller for 30 rows; Cohen's kappa.
3. Literature table: how each detector handles numbers.
4. Better context matching (tolerance sensitivity done: results are stable).
5. Report and paper writing.
