from src.baselines import PAPER_PATTERN, exact_match_heuristic, find_numbers

SOURCES = "The hospital treated 1,250 patients in 2023. The average stay was 4.5 days."


def test_finds_whole_decimal_and_comma_numbers():
    assert find_numbers("1,250 patients, 4.5 days, in 2023") == ["1,250", "4.5", "2023"]


def test_paper_pattern_misses_whole_numbers():
    # documents why the literal pattern from the paper cannot be what was used
    assert find_numbers("1,250 patients in 2023", PAPER_PATTERN) == []
    assert find_numbers("4.5 days", PAPER_PATTERN) == ["4.5"]


def test_all_numbers_found_is_correct():
    assert exact_match_heuristic("It treated 1,250 patients in 2023.", SOURCES) == "CORRECT"


def test_invented_number_is_failure():
    assert exact_match_heuristic("The drive takes 4 hours.", SOURCES) == "FAILURE"


def test_half_missing_is_not_enough():
    # 1 of 2 numbers missing = 50%, and the rule needs MORE than 50%
    assert exact_match_heuristic("It treated 1,520 patients in 2023.", SOURCES) == "CORRECT"


def test_no_numbers():
    assert exact_match_heuristic("The hospital is well known.", SOURCES) == "NO_NUMBERS"


def test_exact_match_cannot_see_rounding():
    # a correct rounding is flagged: the weakness our project addresses
    assert exact_match_heuristic("The stay was about 5 days.", SOURCES) == "FAILURE"
