# Labelling guide: real numerical errors in RAGTruth QA

Used for `data/processed/ragtruth_numeric_labels.csv` (200 rows, sample in
`ragtruth_numeric_to_label.csv`). A second person uses the same guide on 30 rows
so that agreement (Cohen's kappa) can be reported.

## Column 1: is_numeric_error

**yes** if the hallucinated span makes a claim about a quantity, date or other
number, and that number is what is wrong or unsupported.

**no** if the number is only:
- a step or list reference ("Step 4", "repeat steps 4-6", "(2)")
- a passage or chapter citation ("Passage 2", "Chapter 3")
- part of a name (Windows 7, iPhone 6, 401(k), MP3, P60)
- a made-up example value ("if the length is 50 feet ...")
- incidental to a different error (wrong passage cited, invented tips, wrong
  person) while the number itself is right

## Column 2: error_type (only when yes)

| Type | Meaning | Example from the data |
|---|---|---|
| unsupported | number invented, nothing in the sources to compare with | "rest for 10-15 minutes" |
| value | a different number from the one in the sources | source $6,000, answer $7,000 |
| rounding | source number widened, narrowed or approximated | source 20 minutes, answer 20-25 |
| unit | wrong unit or wrong unit conversion | 35% became $35; 185 F written as 110 C |
| date | wrong date or time | source 0 am, answer 1 am |
| calculation | wrong result of arithmetic on source numbers | passages imply 13 hours, answer 14 |
| context | right number from the sources, attached to the wrong thing | $5.88 of one product given to another |
| conversion | correct unit conversion that is not in the sources | 450 F (232 C) |
| derived | correct arithmetic that is not in the sources | $0.49 + $0.22 = $0.71 |

`conversion` and `derived` are marked as hallucinations by the RAGTruth
annotators, but the number is true. A number-aware detector should ideally not
flag them, so they are kept apart from the real errors.
