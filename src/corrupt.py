"""Controlled corruption of correct answers (Objective 2).

Take an answer that is correct and whose numbers appear in the sources, change
exactly one number in one known way, and record what was changed. This gives
test examples where the error type is known, so each detector can be scored
error type by error type.

Error types (the answer becomes a FAILURE):
    value     the number is changed           1,250 -> 1,520   or 40 -> 56
    unit      the unit after it is changed     45 minutes -> 45 hours
    date      a year is shifted                2015 -> 2018
    rounding  rounded so far it is wrong       23,373 -> 20,000

Controls (the answer stays CORRECT, a good detector must NOT flag them):
    ok_rounding    "about" + a close rounding  23,373 -> about 23,000
    ok_conversion  a correct conversion added  450°F -> 450°F (232°C)

Every function takes a random.Random so the whole test set can be rebuilt exactly.
"""
import re

from src.ragtruth_numeric_spans import LIST_MARKER, PASSAGE_REFERENCE

# A number that stands on its own: not part of a word, a range, a time, a
# fraction or a phone number ("A1", "4-5", "10:00", "1/2", "1-800-...").
NUMBER = re.compile(r"(?<![\w.,\-/:$])\$?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w\-/:]|\.\d|,\d|\(k\))")

# Unit swaps for the 'unit' error: each unit becomes a different but plausible one.
UNIT_SWAPS = {
    "degrees Fahrenheit": "degrees Celsius", "degrees Celsius": "degrees Fahrenheit",
    "°F": "°C", "°C": "°F",
    "seconds": "minutes", "minutes": "hours", "hours": "days", "days": "weeks",
    "weeks": "months", "months": "years", "years": "months",
    "second": "minute", "minute": "hour", "hour": "day", "day": "week",
    "week": "month", "month": "year", "year": "month",
    "milligrams": "grams", "grams": "kilograms", "kilograms": "pounds", "pounds": "kilograms",
    "mg": "g", "kg": "lbs", "lbs": "kg",
    "inches": "feet", "inch": "foot", "feet": "meters", "foot": "meter", "meters": "feet",
    "miles": "kilometers", "mile": "kilometer", "kilometers": "miles", "km": "miles",
    "mph": "km/h", "cups": "tablespoons", "cup": "tablespoon",
    "tablespoons": "teaspoons", "tablespoon": "teaspoon", "teaspoons": "tablespoons", "teaspoon": "tablespoon",
}
_UNIT_NAMES = sorted(UNIT_SWAPS, key=len, reverse=True)
UNIT_AFTER = re.compile(r"\s?(" + "|".join(re.escape(u) for u in _UNIT_NAMES) + r")(?![A-Za-z])")

# Correct conversions for the 'ok_conversion' control: unit -> (other unit, function)
CONVERSIONS = {
    "°F": ("°C", lambda x: (x - 32) * 5 / 9),
    "°C": ("°F", lambda x: x * 9 / 5 + 32),
    "degrees Fahrenheit": ("degrees Celsius", lambda x: (x - 32) * 5 / 9),
    "degrees Celsius": ("degrees Fahrenheit", lambda x: x * 9 / 5 + 32),
    "miles": ("km", lambda x: x * 1.609),
    "pounds": ("kg", lambda x: x * 0.4536),
    "inches": ("cm", lambda x: x * 2.54),
    "feet": ("meters", lambda x: x * 0.3048),
}


def to_float(text):
    return float(text.replace(",", ""))


def format_like(value, original):
    """Write value with the same style as original: decimals and thousands commas."""
    decimals = len(original.split(".")[1]) if "." in original else 0
    text = f"{value:,.{decimals}f}" if "," in original else f"{value:.{decimals}f}"
    return text


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
MONTH_BEFORE = re.compile(r"(?:" + "|".join(MONTHS) + r")\s$")


def is_year(text):
    return re.fullmatch(r"\d{4}", text) is not None and 1000 <= int(text) <= 2099


def is_day(answer, start, text):
    """A day of the month written after a month name, as in 'June 22'."""
    return text.isdigit() and 1 <= int(text) <= 31 and MONTH_BEFORE.search(answer[:start]) is not None


# Numbers after these words are names or references, not quantities ("Form 1040", "Step 3")
NAME_WORD_BEFORE = re.compile(r"\b(?:Form|Section|Chapter|Line|Step|Route|Highway|Interstate|Schedule|Title|"
                              r"form|section|chapter|line|step|route|No\.)\s$")


def find_numbers_with_positions(text):
    """(start, end, number_text) for each content number, skipping citations, list markers and names."""
    masked = PASSAGE_REFERENCE.sub(lambda m: " " * len(m.group()), text)
    masked = LIST_MARKER.sub(lambda m: " " * len(m.group()), masked)
    return [(m.start(1), m.end(1), m.group(1)) for m in NUMBER.finditer(masked)
            if not NAME_WORD_BEFORE.search(masked[:m.start(1)])]


def supported_numbers(answer, sources):
    """Numbers in the answer that also appear in the sources (so the original claim is grounded)."""
    source_numbers = {n for _, _, n in find_numbers_with_positions(sources)}
    return [(s, e, n) for s, e, n in find_numbers_with_positions(answer) if n in source_numbers]


def unit_after(answer, end):
    """The unit right after a number (e.g. ' minutes'), as (unit_start, unit_end, unit) or None."""
    m = UNIT_AFTER.match(answer, end)
    return (m.start(1), m.end(1), m.group(1)) if m else None


# ---- one function per type. Each returns (new_answer, old_text, new_text) or None ----

def corrupt_value(answer, number, sources, rng):
    start, end, text = number
    if is_year(text) or is_day(answer, start, text) or to_float(text) == 0:
        return None
    digits = [i for i, c in enumerate(text) if c.isdigit()]
    swaps = [(a, b) for a, b in zip(digits, digits[1:]) if text[a] != text[b] and b == a + 1]
    if swaps and rng.random() < 0.5:
        a, b = rng.choice(swaps)                     # 1250 -> 1520 style digit swap
        new = text[:a] + text[b] + text[a] + text[b + 1:]
        if new[0] == "0":
            return None
    else:
        factor = rng.choice([0.5, 0.6, 0.7, 1.3, 1.4, 1.5, 2.0])
        new = format_like(to_float(text) * factor, text)
    if new == text or new in sources:
        return None
    return answer[:start] + new + answer[end:], text, new


def corrupt_unit(answer, number, sources, rng):
    _, end, text = number
    unit = unit_after(answer, end)
    if unit is None:
        return None
    u_start, u_end, u = unit
    new_answer = answer[:u_start] + UNIT_SWAPS[u] + answer[u_end:]
    return new_answer, answer[number[0]:u_end], new_answer[number[0]:u_start + len(UNIT_SWAPS[u])]


def corrupt_date(answer, number, sources, rng):
    start, end, text = number
    if is_year(text):
        new = str(int(text) + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]))
    elif is_day(answer, start, text):
        new = str(rng.choice([d for d in range(1, 29) if d != int(text)]))   # June 22 -> June 9
    else:
        return None
    if new in sources:
        return None
    return answer[:start] + new + answer[end:], text, new


def corrupt_rounding(answer, number, sources, rng):
    """Round to one significant figure, kept only if that moves the value by 10% or more."""
    start, end, text = number
    value = to_float(text)
    if is_year(text) or is_day(answer, start, text) or value < 10:
        return None
    rounded = float(f"{value:.1g}")
    if abs(rounded - value) / value < 0.10:
        return None
    new = format_like(rounded, text.split(".")[0])
    return answer[:start] + new + answer[end:], text, new


def control_rounding(answer, number, sources, rng):
    """'about' + rounding to two significant figures, kept only if within 2.5%: still correct."""
    start, end, text = number
    value = to_float(text)
    if is_year(text) or value < 100:
        return None
    rounded = float(f"{value:.2g}")
    if rounded == value or abs(rounded - value) / value > 0.025:
        return None
    new = format_like(rounded, text.split(".")[0])
    currency = answer[start - 1:start]
    if currency in ("$", "£", "€"):                  # "$257,000" -> "about $260,000"
        start, text, new = start - 1, currency + text, currency + new
    new = "about " + new
    return answer[:start] + new + answer[end:], text, new


def control_conversion(answer, number, sources, rng):
    """Add a correct conversion in brackets after a number with a unit: still correct."""
    start, end, text = number
    unit = unit_after(answer, end)
    if unit is None or unit[2] not in CONVERSIONS:
        return None
    u_end = unit[1]
    if answer[u_end:u_end + 2].strip()[:1] in ("(", ")") or answer[max(0, start - 2):start].strip().endswith("("):
        return None                                  # already part of a conversion
    other, convert = CONVERSIONS[unit[2]]
    added = f" ({round(convert(to_float(text))):,} {other})".replace(" °", "°")
    return answer[:u_end] + added + answer[u_end:], answer[start:u_end], answer[start:u_end] + added


ERROR_TYPES = {"value": corrupt_value, "unit": corrupt_unit, "date": corrupt_date, "rounding": corrupt_rounding}
CONTROL_TYPES = {"ok_rounding": control_rounding, "ok_conversion": control_conversion}


def apply_type(answer, sources, kind, rng):
    """Try kind on the supported numbers of the answer in random order; first that works wins."""
    function = {**ERROR_TYPES, **CONTROL_TYPES}[kind]
    numbers = supported_numbers(answer, sources)
    rng.shuffle(numbers)
    for number in numbers:
        result = function(answer, number, sources, rng)
        if result is not None:
            return result
    return None
