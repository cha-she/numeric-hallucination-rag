# My research, explained simply (step by step, with every result)

(The full, illustrated version is `docs/research_explained.pdf`.)

Read this the night before the demo. Each step says **what I did, why, and what I found**.

---

## 0. The problem in one minute

**RAG** (Retrieval-Augmented Generation) = a chatbot first finds some passages (for example,
web pages), then an AI model writes an answer using those passages.

The danger: the AI can **change a number** while the sentence still sounds right.

| Passage says | AI answer says | Error type |
|---|---|---|
| bake for 45 minutes | bake for 45 **hours** | unit error |
| founded in 2015 | founded in **2018** | date error |
| costs $23,373 | costs **$20,000** | rounding error |
| 1,191 workers | **1,911** workers | value error |

Such an answer is a **numerical hallucination**: a number that the passages do not support.

**Why existing tools miss them:** most hallucination detectors compare *meaning*. "45 minutes"
and "45 hours" have almost the same meaning to such a model, so the error slips through.

**My research question:** how well do current detectors catch number errors, and can a
number-aware detector do better?

---

## 1. Objective 1: checking the SIGIR 2026 paper (the starting point)

**What SIGIR 2026 did:** a recent paper tested detectors on 461 RAG answers
(270 CORRECT, 191 FAILURE). It reported a "number detector" with F1 0.616 (precision 0.445,
recall 1.0) and said number errors are a big problem.

**What I did:** downloaded their released data and predictions and recomputed everything.

**What I found:**
1. Their tables reproduce exactly from their files. Good.
2. **But their number detector simply flags every answer that contains a number.**
   All 164 answers with a number are flagged, none of the others. Recall is 1.0
   automatically, and precision 0.445 is just "how many of those answers happen to be failures".
3. When I implemented the number check the way the paper *describes* it (compare each
   number with the sources), it gets **F1 only 0.05-0.10**.
4. Reason: **only 4 of the 191 SIGIR failures contain a number that is not in the sources.**
   Most SIGIR failures are incomplete or wrong answers, not number errors.
5. One printed value is wrong: GPT-4o-mini's recall in Table 3 should be 22/73 = 0.301, but
   0.257 is printed (that is 49/191, its recall on all failures).

**Conclusion:** SIGIR cannot be used to measure number-error detection. A proper test set
with labelled number errors is needed. This is the gap my work fills.

---

## 2. Objective 2: building the benchmark (test data with number errors)

### 2a. Real number errors in RAGTruth
**RAGTruth** is a big public dataset (2024): 5,934 answers written by 6 AI models
(GPT-4, GPT-3.5, Llama-2 7B/13B/70B, Mistral) in 2023, where humans marked every
hallucinated part of each answer.

- I searched all marked hallucinations: **666 contain a number**.
- I labelled a sample of **200** (with AI help, to be checked by me plus a second person):
  **150 are real number errors**, 50 are not (step numbers, names and so on).
  - 101 are **invented numbers** (the most common error).
  - 18 are correct unit conversions that the annotators still marked, for example
    "450°F (232°C)" where the passage only says 450°F.

### 2b. The error-typed test set (my main benchmark)
Real data has few errors of each kind, so I also **planted errors on purpose**:
- I took **303 correct answers** that contain a number from the passages.
- For each, I made a copy with **one** number changed, one copy per error type:
  - **value** 231 (1,191 → 1,911)
  - **unit** 173 (45 minutes → 45 hours)
  - **rounding** 145 ($23,373 → $20,000, at least 10% off)
  - **date** 18 (2015 → 2018)
- **Controls** that are still correct, which a good detector must **not** flag:
  - "about" roundings: 33 ("about $23,000")
  - correct unit conversions: 46 ("450°F (232°C)")
- **Total: 949 examples** (567 wrong, 382 correct).

**Why this matters:** SIGIR had no error types and no controls. With my test set I can say
*which kind* of number error each detector misses, and whether it wrongly flags correct
roundings or conversions.

### 2c. Do current models still make number errors?
My supervisor asked for current models, not only the 2023 ones.
- **Qwen3-8B** (2025, free) answered **300 RAGTruth questions** with the same prompt RAGTruth used.
- 115 answers contain numbers. **3 have a real number problem (2.6%):** an invented count
  ("25 area codes"), an oven temperature and time not in the passages, and 350° where the
  passage says 375°. I checked all three by hand.
- **Llama-3.1-8B** (2024) answered the same 300 questions. It refuses 156 of them (52%); 52 answers have numbers;
  the checker flags none. By hand I found one context error (a price given to the wrong job).
- On the same 300 questions, the 2023 open models (Llama-2, Mistral) have 12-25% of answers with numbers flagged,
  GPT-3.5 2.6%, GPT-4 0%. **Current small models make far fewer number errors than 2023 ones.**
  (`python -m src.compare_models`, chart `results/charts/models_2023_vs_current.png`.)

---

## 3. Objective 3: testing existing detectors (not mine)

### The three detectors I tested
These are **published, free, popular detectors from other researchers**. SIGIR did **not**
test them (SIGIR tested semantic similarity, BERTScore and GPT-4o-mini). I chose them because
each works differently:

| Detector | Made by | How it works, simply |
|---|---|---|
| **LettuceDetect** (2025) | KRLabs | A ModernBERT model trained on RAGTruth. It reads the passage and the answer and marks **which words** of the answer are not supported. |
| **HHEM-2.1-Open** | Vectara | Gives one **score from 0 to 1** for "is the answer consistent with the passage?". Below 0.5 = hallucination. |
| **MiniCheck** (2024, flan-t5-large) | Tang et al. | A **fact-checker**: checks whether each sentence of the answer is supported by the passage. |

I also scored two simple baselines: "flag every answer with a number" (what SIGIR's
released predictions do) and "exact match" (the SIGIR heuristic as described).

### Results on my 949-example test set
F1 = balance of catching errors (recall) and being right when flagging (precision); 1.0 is perfect.
False alarm rate = share of **correct** answers wrongly flagged (lower is better).

| Detector | Precision | Recall | F1 | False alarms | Time per answer |
|---|---|---|---|---|---|
| exact match (SIGIR heuristic) | 0.887 | 0.111 | 0.197 | 2.1% | - |
| LettuceDetect | 0.770 | 0.390 | 0.518 | 17.3% | 63 ms |
| HHEM | 0.797 | 0.291 | 0.426 | 11.0% | 54 ms |
| MiniCheck | 0.698 | 0.933 | 0.798 | **59.9%** | 1,152 ms |
| **My number checker** | **0.966** | **0.907** | **0.935** | **4.7%** | **~5 ms** |

### Percent flagged, by type
| Type | LettuceDetect | HHEM | MiniCheck | My checker |
|---|---|---|---|---|
| value errors (should be high) | 51% | 38% | 97% | 96% |
| unit errors | **17%** | **17%** | 88% | 94% |
| date errors | 61% | 56% | 89% | 100% |
| rounding errors | 43% | 26% | 95% | 78% |
| correct originals (should be low) | 8% | 5% | **52%** | 4% |
| correct "about" roundings | 30% | 30% | 94% | 12% |
| correct conversions | **70%** | 39% | 87% | 7% |

**What it means:**
- LettuceDetect and HHEM **miss most unit errors** (only 17% caught): "45 hours" vs
  "45 minutes" looks the same to a meaning-based model.
- MiniCheck catches most errors but **flags half of all correct answers**. It is
  suspicious of everything, and it is about 200 times slower than my checker.
- LettuceDetect flags 70% of **correct** conversions: it treats any new number as a hallucination.

---

## 4. Objective 4: my number-aware detector

### 4a. The number checker (stage 1), how it works
For each answer:
1. **Find every quantity**: number + unit / currency / percent / year
   ("45 minutes", "$23,373", "2015", "12%"). It ignores step numbers ("1)"),
   phone numbers, "Passage 2" and so on.
2. **Convert units** with the `pint` library, so "450°F (232°C)" and "2 hours = 120 minutes" can be compared.
3. **Look for support in the passages** (and the question):
   - plain numbers must match **at the precision written** ("23.7" matches 23.70);
   - hedged numbers ("**about** 260,000") may be within **10%**, but only if they share a
     context word with the passage number;
   - a conversion in brackets must be within **3%** of the exact conversion;
   - years and days must be exactly equal;
   - "45 hours" is **not** supported by "45 minutes" (same number, wrong unit = contradiction).
4. Each quantity gets **SUPPORTED / CONTRADICTED / UNSUPPORTED** with a reason.
   If any quantity is not supported, the answer is **FAILURE**.

It is rules, not a neural network, so it is fast (~5 ms), free, and **explains itself**
("passages have 375 degrees").

### 4b. The hybrid detector (stage 1 + stage 2)
The checker only looks at numbers. For other kinds of errors, a meaning-based detector is
added as stage 2. Two ways to combine:
- **route**: if the answer has numbers, my checker decides; if not, the other detector decides.
- **either**: FAILURE if either one says FAILURE.

Results on my test set (F1 / false alarms):

| | alone | hybrid route | hybrid either |
|---|---|---|---|
| my checker | 0.935 / 4.7% | | |
| + LettuceDetect | 0.518 / 17.3% | 0.936 / 4.7% | 0.907 / 18.6% |
| + HHEM | 0.426 / 11.0% | 0.937 / 4.7% | 0.910 / 14.7% |
| + MiniCheck | 0.798 / 59.9% | **0.938 / 4.7%** | 0.827 / 60.2% |

**Meaning:** for number errors, my checker does the work. "Either" catches a few more errors
but adds many false alarms. "Route" keeps the low false alarms. On this test set all answers
contain numbers, so the stage-2 detector matters only for answers without numbers.

### 4c. Tests on data the checker was NOT built on (the fair test)
I improved the checker's rules by studying its mistakes on the 949 test set, so 0.935 is a
**development score**. To be honest, I also tested on unseen data:

| Unseen data | Result |
|---|---|
| 150 **real** RAGTruth number errors | **54.7% caught** (invented numbers: 68%). Most misses are correct conversions that RAGTruth still marked; my checker accepts them on purpose. |
| 1,427 **correct** RAGTruth answers with numbers | **5.8% false alarms** |
| 300 **Qwen3-8B** answers | flags 3, and **all 3 are real** errors |
| **SIGIR** 461 | see below |

### 4d. SIGIR, compared with the published F1 0.616
On the 157 SIGIR answers that contain a number:

| | Precision | Recall | F1 | False alarms |
|---|---|---|---|---|
| flag every answer with a number | 0.439 | 1.0 | **0.611** | **100%** |
| published SIGIR number detector | 0.445 | 1.0 | 0.616 | - |
| my checker | **0.714** | 0.072 | 0.132 | **2.3%** |
| my checker OR MiniCheck | 0.564 | 0.319 | 0.407 | 19.3% |

**Meaning:** I reproduced 0.616 with "flag everything", which also flags every correct answer.
All real detectors score low on SIGIR, because SIGIR failures are not number errors. When my
checker flags something, it is usually right (precision 0.71).

### 4e. Is the result sensitive to my chosen tolerances?
I re-ran everything with the "about" tolerance at 5%, 10%, 15% and 20%:
test F1 0.937 / 0.935 / 0.934 / 0.934, false alarms 4.7% each time, and the unseen results do
not change. Conversion tolerance: only 1% is worse (more correct conversions flagged).
**The results do not depend on the exact numbers I picked.**

### 4f. Error analysis: why does it still miss 9%?
I read all 53 missed errors:
- **Context errors (most):** the changed number exists in the passage but for something else
  ("10 minutes to prep" makes a changed cook time of "10 minutes" look supported). This needs
  understanding of meaning, so it is future work.
- **About 10 planted "errors" are actually still correct:** the passage says "simmer for 15 to
  20 minutes" and the answer was changed from 15 to 20. My test set should label them correct.
- **Some conversion controls are rounded too coarsely** ("2 feet (1 meter)"; really 0.61 m).
- **No scale in the passage** ("79 degrees", F or C?).

The last three are found problems in my own benchmark, to be fixed in **version 2** (see below).
Finding and reporting these is part of doing the research properly.

---

## 5. What is left, and future ideas

**To finish (planned):**
1. Hand-check all current-model answers with numbers (115 Qwen + 52 Llama).
2. Benchmark version 2: fix the about 10 range labels and the coarse conversions, re-run the detectors.
3. Check the 200 real-error labels myself; a second person labels 30 for **Cohen's kappa** (agreement).
4. Literature table: how each published detector treats numbers.
5. Report / paper writing.

**Future ideas (beyond this project):**
- **Context matching:** check that the number belongs to the same thing (for example with a
  small NLI model on just the sentence containing the number).
- **Calculations:** answers that add or compare numbers ("3 + 4 = 7 days total").
- **More languages and number formats** (1.234,5 in European style, lakhs/crores).
- **Other domains** such as medicine (doses) and finance, where number errors are dangerous.
- **An LLM judge** (GPT-4o / Claude) as a stage-2 option, if cost allows.

---

## 6. One-sentence summary for the panel

> "SIGIR 2026's number detector just flags every answer with a number, so I built an
> error-typed benchmark of 949 examples, showed that current detectors miss most unit errors or
> flag half of all correct answers, and built a fast, explainable number checker that reaches
> F1 0.935 with 4.7% false alarms, and on unseen data catches 55% of real RAGTruth number errors
> with 5.8% false alarms."
