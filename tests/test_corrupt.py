import random

from src.corrupt import (apply_type, control_conversion, control_rounding, corrupt_date, corrupt_rounding,
                         corrupt_unit, corrupt_value, find_numbers_with_positions, supported_numbers)

SOURCES = "The trial ran from 2015 for 45 minutes a day. It enrolled 23,373 patients. Bake at 450°F."


def number(answer, text):
    return next(n for n in find_numbers_with_positions(answer) if n[2] == text)


def test_skips_citations_list_markers_and_ranges():
    found = [n for _, _, n in find_numbers_with_positions("1. Cook 4-5 minutes (Passage 2) on model A1 for 30 minutes.")]
    assert found == ["30"]
    # Known limitation: a number after a space in a product name is still found
    assert [n for _, _, n in find_numbers_with_positions("an iPhone 6")] == ["6"]


def test_only_numbers_found_in_sources_are_supported():
    answer = "It enrolled 23,373 patients and 99 nurses."
    assert [n for _, _, n in supported_numbers(answer, SOURCES)] == ["23,373"]


def test_value_changes_the_number_and_keeps_the_format():
    answer = "It enrolled 23,373 patients."
    new_answer, old, new = corrupt_value(answer, number(answer, "23,373"), SOURCES, random.Random(1))
    assert old == "23,373" and new != old and "," in new
    assert new_answer == f"It enrolled {new} patients."


def test_unit_swaps_the_unit_only():
    answer = "Exercise for 45 minutes a day."
    new_answer, _, _ = corrupt_unit(answer, number(answer, "45"), SOURCES, random.Random(1))
    assert new_answer == "Exercise for 45 hours a day."


def test_date_shifts_only_years():
    answer = "It started in 2015 with 45 people."
    assert corrupt_date(answer, number(answer, "45"), SOURCES, random.Random(1)) is None
    new_answer, _, new = corrupt_date(answer, number(answer, "2015"), SOURCES, random.Random(1))
    assert new != "2015" and new_answer == f"It started in {new} with 45 people."


def test_rounding_error_is_far_and_rounding_control_is_close():
    answer = "It enrolled 23,373 patients."
    _, _, wrong = corrupt_rounding(answer, number(answer, "23,373"), SOURCES, random.Random(1))
    assert wrong == "20,000"                         # 14% away: an error
    _, _, ok = control_rounding(answer, number(answer, "23,373"), SOURCES, random.Random(1))
    assert ok == "about 23,000"                      # 1.6% away: still correct


def test_conversion_control_adds_a_correct_conversion():
    answer = "Bake at 450°F until golden."
    new_answer, _, _ = control_conversion(answer, number(answer, "450"), SOURCES, random.Random(1))
    assert new_answer == "Bake at 450°F (232°C) until golden."


def test_apply_type_returns_none_when_nothing_fits():
    assert apply_type("No numbers here.", SOURCES, "value", random.Random(1)) is None


def test_old_years_and_days_are_dates_not_values():
    answer = "The Stamp Act took effect on November 1, 1765."
    assert corrupt_rounding(answer, number(answer, "1765"), SOURCES, random.Random(1)) is None
    _, old, new = corrupt_date(answer, number(answer, "1"), SOURCES, random.Random(1))
    assert old == "1" and new != "1"


def test_about_goes_before_the_dollar_sign():
    answer = "The salary is $23,373 a year."
    new_answer, _, _ = control_rounding(answer, number(answer, "23,373"), SOURCES, random.Random(1))
    assert new_answer == "The salary is about $23,000 a year."


def test_no_conversion_inside_an_existing_conversion():
    answer = "It reaches 35 °C (95 °F) in summer."
    assert control_conversion(answer, number(answer, "95"), SOURCES, random.Random(1)) is None


def test_form_and_step_numbers_are_not_quantities():
    assert [n for _, _, n in find_numbers_with_positions("Use Form 4835 at Step 3 for 30 minutes.")] == ["30"]
