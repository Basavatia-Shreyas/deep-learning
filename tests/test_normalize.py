from sunoasr.normalize import (ATOM_SEP, atomize, deatomize, normalize_for_scoring,
                               normalize_pipeline)

n = normalize_for_scoring


def test_units_and_numbers():
    assert n("Take ten milligrams of Lisinopril twice a day.") == \
        "take 10 mg of lisinopril twice a day"
    assert n("two point five milligrams") == "2.5 mg"
    assert n("one and a half tablets") == "1.5 tab"
    assert n("Started on hydrochlorothiazide 12.5mg") == \
        "started on hydrochlorothiazide 12.5 mg"


def test_digit_group_commas_survive_punctuation_strip():
    # Regression: '1,000' once became '1 000' because the comma was stripped
    # to a space before the digit-group rule ran.
    assert n("1,000 units") == "1000 unit"


def test_spoken_hundreds_not_added():
    # Regression: 'one twenty' parsed additively as 1 + 20 = 21.
    assert n("blood pressure one twenty over eighty") == "blood pressure 120 over 80"
    assert n("BP one twenty five over eighty two") == "bp 125 over 82"
    assert n("sats were one oh five") == "sats were 105"
    # Additive order still works
    assert n("twenty five micrograms") == "25 mcg"
    assert n("one hundred and twenty mg") == "120 mg"
    assert n("two thousand units") == "2000 unit"


def test_bracketed_annotations_removed_but_real_speech_kept():
    # Regression: all parenthesised spans were deleted, eating '(two puffs)'.
    assert n("[inaudible] she took the pill") == "she took the pill"
    assert n("Advair Diskus (two puffs) daily") == "advair diskus 2 puff daily"
    assert n("(laughs) no not really") == "no not really"


def test_dotted_acronyms():
    assert n("take it B.I.D.") == "take it bid"
    assert n("p.r.n. for pain") == "prn for pain"


def test_dashes_do_not_survive():
    assert "-" not in n("he takes it daily -- no, twice-daily")


def test_atomize_longest_first():
    phrases = ["advair diskus", "insulin glargine", "insulin"]
    assert atomize("she uses advair diskus daily", phrases) == \
        "she uses advair" + ATOM_SEP + "diskus daily"
    assert atomize("on insulin glargine at night", phrases) == \
        "on insulin" + ATOM_SEP + "glargine at night"


def test_deatomize_roundtrip():
    s = atomize("uses advair diskus", ["advair diskus"])
    assert deatomize(s) == "uses advair diskus"


def test_pipeline_order():
    out = normalize_pipeline("Patient uses Advair Diskus two puffs daily",
                             ["advair diskus"])
    assert out == "patient uses advair" + ATOM_SEP + "diskus 2 puff daily"


def test_fillers_opt_in_only():
    assert n("uh she took it") == "uh she took it"
    assert n("uh she took it", drop_fillers=True) == "she took it"


def test_idempotent():
    for s in ["take 10 mg of lisinopril", "bp 120 over 80", "1.5 tab"]:
        assert n(n(s)) == n(s)


def test_reference_drug_misspellings_fold_to_lexicon_spelling():
    assert normalize_for_scoring("Paracetemol and lisonopril") == "paracetamol and lisinopril"
    assert normalize_for_scoring("amoxycillin") == "amoxicillin"


def test_spelling_conventions_folded():
    from sunoasr.normalize import normalize_for_scoring as n
    assert n("All right, okay.") == n("Alright OK") == "alright ok"
    assert n("o k all right") == "ok alright"
    # 'right' on its own is untouched (it may be laterality)
    assert n("my right knee") == "my right knee"


def test_uhm_is_a_filler():
    from sunoasr.normalize import normalize_for_scoring as n
    # Fareez transcribes the filler as "uhm"; it must drop like "um"
    assert n("uhm I take uh umm aspirin", drop_fillers=True) == "i take aspirin"
