import textwrap

import pytest

from sunoasr.data.textgrid import (Interval, parse_textgrid, utterances)

LONG = textwrap.dedent('''\
    File type = "ooTextFile"
    Object class = "TextGrid"

    xmin = 0
    xmax = 12.5
    tiers? <exists>
    size = 2
    item []:
        item [1]:
            class = "IntervalTier"
            name = "doctor"
            xmin = 0
            xmax = 12.5
            intervals: size = 3
            intervals [1]:
                xmin = 0
                xmax = 2.5
                text = "so what brings you in today"
            intervals [2]:
                xmin = 2.5
                xmax = 3.0
                text = ""
            intervals [3]:
                xmin = 8.0
                xmax = 11.0
                text = "and you take <UNSURE> metoprolol fifty milligrams"
        item [2]:
            class = "IntervalTier"
            name = "patient"
            xmin = 0
            xmax = 12.5
            intervals: size = 2
            intervals [1]:
                xmin = 3.0
                xmax = 7.5
                text = "i've had this cough for about <UNIN/> weeks"
            intervals [2]:
                xmin = 11.0
                xmax = 11.1
                text = "yeah"
    ''')

SHORT = textwrap.dedent('''\
    File type = "ooTextFile"
    "TextGrid"
    0
    5
    <exists>
    1
    "IntervalTier"
    "spk"
    0
    5
    2
    0
    2.5
    "hello there"
    2.5
    5
    "take warfarin"
    ''')


@pytest.fixture
def long_file(tmp_path):
    p = tmp_path / "c1.TextGrid"
    p.write_text(LONG)
    return p


def test_parses_two_tiers(long_file):
    tiers = parse_textgrid(long_file)
    assert [t.name for t in tiers] == ["doctor", "patient"]
    assert len(tiers[0].intervals) == 3
    assert len(tiers[1].intervals) == 2


def test_interval_fields(long_file):
    iv = parse_textgrid(long_file)[0].intervals[0]
    assert (iv.xmin, iv.xmax) == (0.0, 2.5)
    assert iv.text == "so what brings you in today"
    assert iv.duration == 2.5
    assert not iv.is_empty


def test_tags_detected_and_stripped(long_file):
    doc = parse_textgrid(long_file)[0].intervals[2]
    pat = parse_textgrid(long_file)[1].intervals[0]
    assert doc.is_unsure and not doc.has_unintelligible
    assert doc.clean() == "and you take metoprolol fifty milligrams"
    assert pat.has_unintelligible
    assert pat.clean() == "i've had this cough for about weeks"


def test_utterances_filters_and_sorts(long_file):
    us = utterances(long_file, min_duration=0.3, drop_unintelligible=True)
    assert [u[0] for u in us] == ["doctor", "doctor"]      # patient's are dropped
    assert [u[1].xmin for u in us] == [0.0, 8.0]           # time order


def test_utterances_keeps_unintelligible_when_asked(long_file):
    us = utterances(long_file, drop_unintelligible=False, min_duration=0.3)
    assert any(iv.has_unintelligible for _, iv in us)


def test_short_duration_dropped(long_file):
    us = utterances(long_file, min_duration=0.3, drop_unintelligible=False)
    assert all(iv.duration >= 0.3 for _, iv in us)
    assert not any(iv.text == "yeah" for _, iv in us)      # 0.1s


def test_max_duration_is_whisper_window(long_file):
    us = utterances(long_file, max_duration=3.0, drop_unintelligible=False)
    assert all(iv.duration <= 3.0 for _, iv in us)


def test_short_form(tmp_path):
    p = tmp_path / "s.TextGrid"
    p.write_text(SHORT)
    tiers = parse_textgrid(p)
    assert len(tiers) == 1 and tiers[0].name == "spk"
    assert [iv.text for iv in tiers[0].intervals] == ["hello there", "take warfarin"]


def test_rejects_non_textgrid(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("just some words")
    with pytest.raises(ValueError, match="does not look like"):
        parse_textgrid(p)


def test_empty_interval_helper():
    assert Interval(0, 1, "   ").is_empty
    assert not Interval(0, 1, "x").is_empty


def test_clean_strips_closing_unsure_tag():
    # Regression: only "<UNSURE>" was removed, leaving "</UNSURE>" in every
    # reference, which normalized to a fake word "/unsure".
    iv = Interval(0, 1, "<UNSURE>Hello how</UNSURE> um. Good morning")
    assert iv.clean() == "Hello how um. Good morning"
    assert iv.is_unsure
    assert Interval(0, 1, "<UNSURE>Okay</UNSURE>.").clean() == "Okay."
    assert Interval(0, 1, "night <UNSURE>sweats</UNSURE>? No?").clean() == "night sweats? No?"
    assert "<" not in Interval(0, 1, "a <UNIN/> b </UNSURE> c").clean()
