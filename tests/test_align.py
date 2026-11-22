"""Tests for the Fareez forced aligner.

The text side (decoding, turn parsing, number spelling, tokenization) needs no
torch. The Viterbi test needs torch but no model download: it builds a toy
emission matrix whose best path is known by construction.
"""

import math

import pytest

from sunoasr.data.align import (
    Turn, build_targets, number_to_words, parse_turns, read_transcript_bytes,
    spoken_form,
)

# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

def test_reads_utf16_with_bom():
    raw = "D: What brings you in?\nP: Pain.\n".encode("utf-16")
    assert read_transcript_bytes(raw).splitlines()[0] == "D: What brings you in?"


def test_reads_utf16_without_bom():
    raw = "D: Hello.\n".encode("utf-16-le")
    assert read_transcript_bytes(raw).strip() == "D: Hello."


def test_reads_cp1252_fallback_and_curly_apostrophe():
    raw = "P: I don\x92t know.\n".encode("latin-1")   # 0x92 is cp1252 right quote
    assert read_transcript_bytes(raw).strip() == "P: I don't know."


def test_strips_utf8_bom():
    raw = "\ufeffD: Hi.\n".encode("utf-8")
    assert read_transcript_bytes(raw).strip() == "D: Hi."


# --------------------------------------------------------------------------
# Turn parsing
# --------------------------------------------------------------------------

def test_parse_basic_turns():
    turns = parse_turns("D: What brings you in?\n\nP: Pain in my belly.\n")
    assert turns == [Turn("doctor", "What brings you in?"),
                     Turn("patient", "Pain in my belly.")]


@pytest.mark.parametrize("line,speaker,text", [
    ("p: lower case label", "patient", "lower case label"),
    ('D" OK. And. Um I think', "doctor", "OK. And. Um I think"),
    ("P No, no, that's been normal.", "patient", "No, no, that's been normal."),
    ("D; semicolon typo", "doctor", "semicolon typo"),
    ("  P :  spaced out", "patient", "spaced out"),
])
def test_parse_malformed_labels(line, speaker, text):
    assert parse_turns(line) == [Turn(speaker, text)]


def test_words_starting_with_d_or_p_are_not_labels():
    turns = parse_turns("D: Hello.\nDo you smoke?\nPlease sit.\n")
    assert turns == [Turn("doctor", "Hello. Do you smoke? Please sit.")]


def test_unlabelled_line_continues_previous_turn():
    turns = parse_turns("D: Any exposure at\nworkplace or home?\nP: No.")
    assert turns == [Turn("doctor", "Any exposure at workplace or home?"),
                     Turn("patient", "No.")]


def test_text_before_first_label_is_unknown_speaker():
    assert parse_turns("hello there\nD: Hi.") == [
        Turn("unknown", "hello there"), Turn("doctor", "Hi.")]


def test_empty_turns_dropped():
    assert parse_turns("D:\nP: Yes.\nD:   \n") == [Turn("patient", "Yes.")]


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n,words", [
    (0, "zero"), (7, "seven"), (10, "ten"), (14, "fourteen"), (20, "twenty"),
    (48, "forty eight"), (100, "one hundred"), (120, "one hundred twenty"),
    (1000, "one thousand"), (2500, "two thousand five hundred"),
    (10000, "ten thousand"),
])
def test_number_to_words(n, words):
    assert number_to_words(n) == words


@pytest.mark.parametrize("token,spoken", [
    ("48", ["forty", "eight"]),
    ("10,", ["ten"]),                         # trailing punctuation
    ("7.", ["seven"]),
    ("60s.", ["sixties"]),
    ("50s", ["fifties"]),
    ("1990s", ["nineteen", "nineties"]),
    ("38.5", ["thirty", "eight", "point", "five"]),
    ("5%", ["five", "percent"]),
    ("1st", ["first"]), ("2nd", ["second"]), ("3rd", ["third"]),
    ("21st", ["twenty", "first"]), ("12th", ["twelfth"]),
    ("1985", ["nineteen", "eighty", "five"]),
    ("2005", ["two", "thousand", "five"]),
    ("2019", ["twenty", "nineteen"]),
    ("10,000", ["ten", "thousand"]),
    ("2:30", ["two", "thirty"]),
    ("24/7", ["twenty", "four", "seven"]),
    ("5-6", ["five", "six"]),
])
def test_spoken_form_numbers(token, spoken):
    assert spoken_form(token) == spoken


@pytest.mark.parametrize("token,spoken", [
    ("Hello,", ["hello"]),
    ("I'm", ["i'm"]),
    ("don’t", ["don't"]),
    ("well-controlled", ["well", "controlled"]),
    ("and/or", ["and", "or"]),
    ('"quoted"', ["quoted"]),
    ("café", ["cafe"]),
    ("&", ["and"]),
    ("COVID", ["covid"]),
    ("OK,", ["ok"]),          # not "okay": the model spells it O-K
    ("OK.", ["ok"]),
    ("...", []),
    ("-", []),
])
def test_spoken_form_words(token, spoken):
    assert spoken_form(token) == spoken


@pytest.mark.parametrize("tok,expected", [
    ("Uh,", True), ("um", True), ("Uhm", True), ("uhh", True), ("err", True),
    ("Mm-hmm", False), ("OK", False), ("under", False), ("I", False),
])
def test_is_filler(tok, expected):
    from sunoasr.data.align import is_filler
    assert is_filler(tok) is expected


def test_summary_ignores_fillers():
    from sunoasr.data.align import summarize
    rec = {"stem": "x", "turns": [{"start": 0.0, "end": 1.0, "words": [
        {"text": "Uh,", "score": 0.01}, {"text": "pain", "score": 0.9},
        {"text": "here.", "score": 0.7}]}]}
    s = summarize(rec)
    assert s["words"] == 2 and s["low_frac"] == 0.0 and s["mean_score"] == 0.8


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------

VOCAB = {"<pad>": 0, "|": 1, "'": 2,
         **{c: i + 3 for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}}


def test_build_targets_layout():
    turns = [Turn("doctor", "Hi, 2."), Turn("patient", "No.")]
    t = build_targets(turns, VOCAB, star_id=99)
    # star | hi | two || star | no | star -- word delimiters between words only
    letters = "".join("*" if i == 99 else ("|" if i == 1 else
                      next(k for k, v in VOCAB.items() if v == i))
                      for i in t.ids)
    assert letters == "*HI|TWO*NO*"
    # Every char token points at the original word it came from.
    words = [(w.turn, w.text) for w in t.words]
    assert words == [(0, "Hi,"), (0, "2."), (1, "No.")]
    char_owner = [t.owner[i] for i, tok in enumerate(t.ids) if tok not in (1, 99)]
    assert char_owner == [0, 0, 1, 1, 1, 2, 2]


def test_build_targets_unspeakable_word_has_no_chars():
    turns = [Turn("doctor", "Yes ... ok")]
    t = build_targets(turns, VOCAB, star_id=99)
    assert [w.text for w in t.words] == ["Yes", "...", "ok"]
    assert 1 not in [t.owner[i] for i in range(len(t.ids))]


def test_build_targets_no_turn_star():
    turns = [Turn("doctor", "a"), Turn("patient", "b")]
    t = build_targets(turns, VOCAB, star_id=99, star_between_turns=False)
    assert t.ids == [99, VOCAB["A"], VOCAB["|"], VOCAB["B"], 99]


# --------------------------------------------------------------------------
# Viterbi
# --------------------------------------------------------------------------

def test_viterbi_recovers_planted_path():
    torch = pytest.importorskip("torch")
    from sunoasr.data.align import ctc_viterbi

    # Vocab: 0 blank, 1 'A', 2 'B'. Target "A A B" (repeat needs a blank).
    # Plant: frames 0-1 blank, 2 A, 3 blank, 4-5 A, 6 B, 7 blank.
    planted = [0, 0, 1, 0, 1, 1, 2, 0]
    logp = torch.full((len(planted), 3), math.log(0.05))
    for t, k in enumerate(planted):
        logp[t, k] = math.log(0.9)
    tokens = [1, 1, 2]
    frames = ctc_viterbi(logp, tokens, blank=0)
    # frames[i] = list of frame indices assigned to target token i
    assert frames == [[2], [4, 5], [6]]


def test_viterbi_raises_when_too_few_frames():
    torch = pytest.importorskip("torch")
    from sunoasr.data.align import ctc_viterbi

    logp = torch.zeros((2, 3))
    with pytest.raises(ValueError):
        ctc_viterbi(logp, [1, 1, 2], blank=0)   # needs >= 4 frames
