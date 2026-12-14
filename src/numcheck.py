"""Number checker: the first part of the hybrid detector (Objective 4).

For every quantity in an answer, look for the same quantity in the passages.
A quantity is a number together with what it measures: its unit, a currency,
a percent sign, or a year. Before comparing, each quantity is put in a standard
form, so "450°F" and "232°C" are the same temperature and "2.5 million" is
2,500,000.

Each quantity in the answer gets one status:
    SUPPORTED     the passages (or the question) contain the same quantity
    CONTRADICTED  the passages contain a quantity of the same kind, but a different value
    UNSUPPORTED   the passages contain nothing that matches

Answer verdict: FAILURE if any quantity is not SUPPORTED, CORRECT if all are,
NO_NUMBERS if the answer has no quantity (then another detector has to decide).

Matching rules:
    plain number      must be equal at the precision it is written with:
                      "3.14" matches 3.14159, "1,243" does not match 1,234
    hedged number     an answer that says "about / around / approximately / roughly ..."
                      may be 10% away, but such a loose match must also share a
                      context word with the passage ("costs", "delegates", ...), so a
                      different number that happens to be close does not count.
                      Limits ("at least", "over", "up to") are not hedges.
    conversion        a value in brackets right after another one, as in
                      "450°F (232°C)", may also match that value, within 3%
    year or date      must be equal
"""
import re
from dataclasses import dataclass

import pint

from src.corrupt import NAME_WORD_BEFORE
from src.ragtruth_numeric_spans import LIST_MARKER, PASSAGE_REFERENCE

UREG = pint.UnitRegistry()

HEDGE_TOLERANCE = 0.10
CONVERSION_TOLERANCE = 0.03
USE_CONTEXT = False    # context-conflict rule: tested, F1 0.936 -> 0.937, so off by default
CONTEXT_MIN = 2

# Unit as written -> pint unit. Longer spellings are tried first.
UNITS = {
    "degrees fahrenheit": "degF", "degrees celsius": "degC", "degrees f": "degF", "degrees c": "degC",
    "degree fahrenheit": "degF", "degree celsius": "degC", "degree f": "degF", "degree c": "degC",
    "°f": "degF", "°c": "degC", "° f": "degF", "° c": "degC", "fahrenheit": "degF", "celsius": "degC",
    "f": "degF", "degrees": "degrees", "degree": "degrees", "°": "degrees",
    "millimeters": "millimeter", "millimeter": "millimeter", "millimetres": "millimeter", "mm": "millimeter",
    "centimeters": "centimeter", "centimeter": "centimeter", "centimetres": "centimeter", "cm": "centimeter",
    "kilometers": "kilometer", "kilometer": "kilometer", "kilometres": "kilometer", "km": "kilometer",
    "meters": "meter", "meter": "meter", "metres": "meter", "metre": "meter",
    "inches": "inch", "inch": "inch", "feet": "foot", "foot": "foot", "ft": "foot",
    "yards": "yard", "yard": "yard", "miles": "mile", "mile": "mile",
    "milligrams": "milligram", "milligram": "milligram", "mg": "milligram",
    "kilograms": "kilogram", "kilogram": "kilogram", "kg": "kilogram",
    "grams": "gram", "gram": "gram", "g": "gram",
    "pounds": "pound", "pound": "pound", "lbs": "pound", "lb": "pound",
    "ounces": "ounce", "ounce": "ounce", "oz": "ounce",
    "milliliters": "milliliter", "milliliter": "milliliter", "ml": "milliliter",
    "liters": "liter", "liter": "liter", "litres": "liter", "litre": "liter",
    "gallons": "gallon", "gallon": "gallon", "cups": "cup", "cup": "cup",
    "tablespoons": "tablespoon", "tablespoon": "tablespoon", "tbsp": "tablespoon",
    "teaspoons": "teaspoon", "teaspoon": "teaspoon", "tsp": "teaspoon",
    "seconds": "second", "second": "second", "minutes": "minute", "minute": "minute", "mins": "minute",
    "min": "minute", "hours": "hour", "hour": "hour", "hrs": "hour", "days": "day", "day": "day",
    "weeks": "week", "week": "week", "months": "month", "month": "month", "years": "year", "year": "year",
    "mph": "mile / hour", "km/h": "kilometer / hour", "kph": "kilometer / hour",
    "calories": "kilocalorie", "calorie": "kilocalorie", "kcal": "kilocalorie",
}
UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
CURRENCIES = {"$": "USD", "£": "GBP", "€": "EUR"}

NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
QUANTITY = re.compile(
    # a currency sign may follow a dot ("materials……..£180.00"); a bare number may not (".5")
    r"(?:(?<![\w,\-/:$£€])(?=[$£€])|(?<![\w.,\-/:$£€]))(?P<cur>[$£€])?(?P<num>" + NUMBER + r")"
    r"(?:\s?(?:-|–|to|or|and)\s?(?P<cur2>[$£€])?(?P<num2>" + NUMBER + r"))?"
    r"(?:\s(?P<scale>thousand|million|billion|trillion)\b)?"
    r"(?P<pct>\s?(?:%|percent\b|per cent\b))?"
    r"(?:\s?(?P<unit>" + UNIT_PATTERN + r")(?![A-Za-z]))?",
    re.I)

HEDGE_BEFORE = re.compile(r"(?<![A-Za-z])(?:about|approximately|approx\.|around|roughly|nearly|almost|"
                          r"close to|an estimated|estimated)\s+$|~\s*$", re.I)
STOP_WORDS = set("""the a an of in on at to for and or is are was were be been by with from as this that it its
their there about approximately around roughly nearly than more less up per each which who can will may
also into your you they he she has have had not but if then so such these those passage passages""".split())
INLINE_STEP = re.compile(r"(?:^|(?<=[\s.:]))\d{1,2}\)(?=\s)")    # "1) Go to ... 2) Click ..."
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split()) if i >= 2}
NUMBER_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
                     "ninety": 90, "hundred": 100, "dozen": 12})
NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.I)
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
MONTH_BEFORE = re.compile(r"\b(?:" + "|".join(MONTHS) + r")\.?\s$", re.I)


@dataclass
class Quantity:
    text: str          # as written, e.g. "450°F"
    start: int
    end: int
    number: float      # the number as written, with scale words applied
    decimals: int      # decimals written, used for precision-aware matching
    kind: str          # "count", "year", "day", "percent", "currency:USD" or a pint dimension
    unit: str = ""     # pint unit name, if any
    hedged: bool = False
    context: frozenset = frozenset()   # content words near the number
    converts: object = None   # for "450°F (232°C)": the 232°C quantity points at the 450°F one


def mask(text):
    """Blank out passage references, list markers and step numbers, keeping positions."""
    for pattern in (PASSAGE_REFERENCE, LIST_MARKER, INLINE_STEP):
        text = pattern.sub(lambda m: " " * len(m.group()), text)
    return text


def unit_kind(unit):
    """'length', 'mass', 'temperature', ... for a pint unit name."""
    if unit.startswith("deg"):     # degF, degC, and "degrees" with no scale given
        return "temperature"
    dimension = str(UREG(unit).dimensionality)
    return {"[length]": "length", "[mass]": "mass", "[time]": "time", "[length] ** 3": "volume",
            "[length] / [time]": "speed", "[temperature]": "temperature"}.get(dimension, dimension)


def in_unit(quantity, unit):
    """The value of a quantity expressed in another unit of the same kind."""
    return UREG.Quantity(quantity.number, quantity.unit).to(unit).magnitude


def make_quantity(text, masked, start, end, number_text, match):
    number = float(number_text.replace(",", ""))
    decimals = len(number_text.split(".")[1]) if "." in number_text else 0
    scale = (match.group("scale") or "").lower()
    if scale:                       # "2.5 million" is written to the nearest 100,000
        number *= SCALES[scale]
        decimals -= len(str(int(SCALES[scale]))) - 1
    before = masked[:start]
    hedged = HEDGE_BEFORE.search(before[-25:].rstrip("$£€")) is not None    # "about $260,000"
    currency = match.group("cur") or match.group("cur2")
    if currency:
        kind, unit = "currency:" + CURRENCIES[currency], ""
    elif match.group("pct"):
        kind, unit = "percent", ""
    elif match.group("unit"):
        unit = UNITS[match.group("unit").lower()]
        kind = unit_kind(unit)
    elif re.fullmatch(r"\d{4}", number_text) and 1000 <= number <= 2099:
        kind, unit = "year", ""
    elif re.fullmatch(r"\d{1,2}", number_text) and MONTH_BEFORE.search(before):
        kind, unit = "day", ""
    else:
        kind, unit = "count", ""
    return Quantity(text[start:end], start, end, number, decimals, kind, unit, hedged,
                    context_words(text, match.start(), match.end()))


def context_words(text, start, end, width=8):
    left = re.findall(r"[A-Za-z]+", text[max(0, start - 80):start])[-width:]
    right = re.findall(r"[A-Za-z]+", text[end:end + 80])[:width]
    return frozenset(w.lower() for w in left + right if len(w) > 2 and w.lower() not in STOP_WORDS)


def extract_quantities(text):
    """Every quantity in text, in order of appearance."""
    text = text or ""
    masked = mask(text)
    found = []
    for m in QUANTITY.finditer(masked):
        after = masked[m.end():m.end() + 1]
        if after.isalnum() or after in (":", "/", "-"):     # "1st", "4x4", "10:30", "1/2", "1-800-..."
            continue
        if NAME_WORD_BEFORE.search(masked[:m.start()]):     # "Form 1040", "Step 3"
            continue
        first_end = m.end("num") if m.group("num2") else m.end()     # "20-30 minutes": "20", then "30 minutes"
        found.append(make_quantity(text, masked, m.start("num"), first_end, m.group("num"), m))
        if m.group("num2"):                                 # a range: "20-30 minutes" gives two
            found.append(make_quantity(text, masked, m.start("num2"), m.end(), m.group("num2"), m))
    for previous, current in zip(found, found[1:]):        # "450°F (232°C)"
        between = text[previous.end:current.start]
        if between.strip() == "(" and previous.kind == current.kind and current.unit:
            current.converts = previous
    return found


def same_value(answer_q, value, tolerance):
    """Is value (already in the answer's unit) the answer's quantity?"""
    if tolerance:
        return abs(answer_q.number - value) <= tolerance * max(abs(value), 1e-9)
    return round(value, answer_q.decimals) == round(answer_q.number, answer_q.decimals)


def source_value(answer_q, source_q):
    """The source quantity in the answer's unit, or None if they cannot be the same thing."""
    if answer_q.kind in ("year", "day") or source_q.kind in ("year", "day"):
        return source_q.number if {answer_q.kind, source_q.kind} <= {"year", "day", "count"} else None
    if answer_q.unit or source_q.unit:
        if answer_q.kind != source_q.kind:
            return None          # "24 days" is not supported by "24 hours"
        if "degrees" in (answer_q.unit, source_q.unit):
            return source_q.number        # "79 degrees": scale unknown, compare the number only
        return in_unit(source_q, answer_q.unit)
    if answer_q.kind == "count" or source_q.kind == "count" or answer_q.kind == source_q.kind:
        return source_q.number
    return None


def matches(answer_q, source_q):
    """Does a source quantity support an answer quantity?"""
    value = source_value(answer_q, source_q)
    if value is None:
        return False
    if answer_q.kind in ("year", "day"):
        return value == answer_q.number
    if same_value(answer_q, value, 0.0):
        return True
    return (answer_q.hedged and same_value(answer_q, value, HEDGE_TOLERANCE)
            and bool(answer_q.context & source_q.context))


def context_conflict(answer_q, found, source_qs):
    """The value is in the passages, but only in an unrelated place, while a different value
    of the same kind sits next to the same words as in the answer ("stand for 10 minutes"
    when the passage says "stand for 12 minutes" and mentions 10 minutes for another step)."""
    if any(len(answer_q.context & q.context) >= 1 for q in found):
        return None
    rivals = [q for q in source_qs if q.kind == answer_q.kind and answer_q.kind not in ("count", "year", "day")
              and q not in found and len(answer_q.context & q.context) >= CONTEXT_MIN]
    return rivals[0] if rivals else None


def status_of(answer_q, source_qs, question_qs):
    if any(matches(answer_q, q) for q in question_qs):
        return "SUPPORTED", "number taken from the question"
    found = [q for q in source_qs if matches(answer_q, q)]
    if found:
        if USE_CONTEXT:
            rival = context_conflict(answer_q, found, source_qs)
            if rival is not None:
                return "CONTRADICTED", f"in the same context the passages say {rival.text}"
        return "SUPPORTED", ""
    if answer_q.converts is not None:
        converted = in_unit(answer_q.converts, answer_q.unit)
        if same_value(answer_q, converted, CONVERSION_TOLERANCE):
            return "SUPPORTED", f"correct conversion of {answer_q.converts.text}"
    same_kind = [q for q in source_qs if q.kind == answer_q.kind and answer_q.kind != "count"]
    unit_conflict = [q for q in same_kind if q.number == answer_q.number]
    if unit_conflict:                                     # "24 days" when the passage says "24 hours"
        return "CONTRADICTED", "passages have " + ", ".join(sorted({q.text for q in unit_conflict})[:4])
    if answer_q.unit and any(q.kind == "count" and q.number == answer_q.number for q in source_qs):
        return "SUPPORTED", "number found, the passages give no unit for it"
    if same_kind:
        return "CONTRADICTED", "passages have " + ", ".join(sorted({q.text for q in same_kind})[:4])
    return "UNSUPPORTED", "no matching quantity in the passages"


def words_to_digits(text):
    """'five to seven hours' -> '5 to 7 hours'. Used on the passages only: in answers,
    words like 'two' are too often not quantities to be checked."""
    return NUMBER_WORD.sub(lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text or "")


def check_answer(answer, passages, question=""):
    """{'verdict': FAILURE | CORRECT | NO_NUMBERS, 'quantities': [(text, status, reason), ...]}"""
    answer_qs = extract_quantities(answer)
    if not answer_qs:
        return {"verdict": "NO_NUMBERS", "quantities": []}
    source_qs = extract_quantities(passages) + extract_quantities(words_to_digits(passages))
    question_qs = extract_quantities(question)
    results = [(q.text,) + status_of(q, source_qs, question_qs) for q in answer_qs]
    failed = any(status != "SUPPORTED" for _, status, _ in results)
    return {"verdict": "FAILURE" if failed else "CORRECT", "quantities": results}
