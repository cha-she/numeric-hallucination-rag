from src.numcheck import check_answer, extract_quantities

PASSAGES = ("Bake at 450°F for 45 minutes. The house cost $257,000 in 2015. "
            "Pi is 3.14159. It weighs 5 pounds. The town has 2,512,000 people.")


def verdict(answer, passages=PASSAGES, question=""):
    return check_answer(answer, passages, question)["verdict"]


def test_copied_numbers_are_supported():
    assert verdict("Bake at 450°F for 45 minutes.") == "CORRECT"


def test_changed_value_is_caught():
    assert verdict("Bake for 54 minutes.") == "FAILURE"
    assert verdict("The house cost $275,000.") == "FAILURE"


def test_changed_unit_is_caught():
    assert verdict("Bake for 45 hours.") == "FAILURE"


def test_changed_year_is_caught():
    assert verdict("The house was sold in 2018.") == "FAILURE"


def test_correct_conversion_is_accepted():
    assert verdict("Bake at 450°F (232°C).") == "CORRECT"
    assert verdict("It weighs 5 pounds (2 kg).") == "CORRECT"


def test_wrong_conversion_is_caught():
    assert verdict("Bake at 450°F (300°C).") == "FAILURE"


def test_hedged_rounding_is_accepted_but_big_rounding_is_not():
    assert verdict("It cost about $260,000.") == "CORRECT"
    assert verdict("It cost about $200,000.") == "FAILURE"
    assert verdict("It cost $260,000.") == "FAILURE"        # no "about": must be exact


def test_fewer_decimals_and_scale_words():
    assert verdict("Pi is 3.14.") == "CORRECT"
    assert verdict("The town has 2.5 million people.") == "CORRECT"


def test_limit_words_are_not_hedges():
    passages = "A candidate must win at least 1,191 delegates."
    assert verdict("A candidate needs at least 1,119 delegates.", passages) == "FAILURE"


def test_unit_must_not_be_supported_by_another_unit():
    passages = "It stays in the blood for 24 complete hours, and 24 hours is the usual time."
    assert verdict("It stays in the blood for 24 days.", passages) == "FAILURE"


def test_loose_passage_spellings():
    assert verdict("Preheat to 375°F.", "Preheat the oven to 375 degree F.") == "CORRECT"
    assert verdict("Wait 3-4 weeks.", "You will wait 3 or 4 weeks.") == "CORRECT"


def test_numbers_from_the_question_are_fine():
    assert verdict("To uninstall it on Windows 10, open Settings.", "Open Settings.",
                   "how to uninstall on windows 10") == "CORRECT"


def test_steps_phone_numbers_and_forms_are_not_quantities():
    assert extract_quantities("1) Go to settings. 2) Click save.") == []
    assert extract_quantities("Call 1-800-555-1234.") == []
    assert extract_quantities("Report it on Form 1040.") == []


def test_no_numbers():
    assert verdict("It depends on the oven.") == "NO_NUMBERS"


def test_price_after_dots_is_found():
    passage = "A small amount of materials……..£180.00."
    assert [q.number for q in extract_quantities(passage)] == [180.0]
    assert verdict("It costs £180.00.", passage) == "CORRECT"
    assert extract_quantities("It is .5 cm thick") == []     # unchanged: a bare number after a dot is skipped
