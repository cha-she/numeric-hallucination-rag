"""Baseline detectors.

exact_match_heuristic follows the description in Section 3.3 of the SIGIR 2026
paper (Singha Roy): extract numbers, look for each answer number as an exact
string in the sources, and flag the answer if more than half are missing.
The paper's own code was not released, so this is our implementation.
"""
import re

# The pattern printed in the paper. Taken literally it only matches numbers
# that contain a decimal point ("3.5", "12."), so "1250" or "2023" are missed.
PAPER_PATTERN = r"\d+\.\d*"

# Our reading of what was intended: whole numbers, decimals and thousands
# separators, kept as one token ("1,250", "3.5", "2023").
NUMBER_PATTERN = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def find_numbers(text, pattern=NUMBER_PATTERN):
    return re.findall(pattern, text or "")


def exact_match_heuristic(answer, sources, pattern=NUMBER_PATTERN, threshold=0.5):
    """Returns "FAILURE", "CORRECT", or "NO_NUMBERS" when the answer has no number."""
    answer_numbers = find_numbers(answer, pattern)
    if not answer_numbers:
        return "NO_NUMBERS"
    source_numbers = set(find_numbers(sources, pattern))
    missing = sum(1 for n in answer_numbers if n not in source_numbers)
    return "FAILURE" if missing / len(answer_numbers) > threshold else "CORRECT"
