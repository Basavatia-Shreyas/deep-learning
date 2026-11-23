"""PriMock57: doctor and patient are separate files of ONE consultation."""

import textwrap

import pytest

from sunoasr.data.segment import primock_stem_parts, segment_primock


def tg(text: str) -> str:
    return textwrap.dedent(f'''\
        File type = "ooTextFile"
        Object class = "TextGrid"

        xmin = 0
        xmax = 10
        tiers? <exists>
        size = 1
        item []:
            item [1]:
                class = "IntervalTier"
                name = "Speaker"
                xmin = 0
                xmax = 10
                intervals: size = 1
                intervals [1]:
                    xmin = 1.0
                    xmax = 3.0
                    text = "{text}"
        ''')


@pytest.mark.parametrize("stem,cons,role", [
    ("day1_consultation01_doctor", "day1_consultation01", "doctor"),
    ("day1_consultation01_patient", "day1_consultation01", "patient"),
    ("day3_consultation07-Patient", "day3_consultation07", "patient"),
])
def test_stem_parts(stem, cons, role):
    assert primock_stem_parts(stem, "Speaker") == (cons, role)


def test_stem_without_role_falls_back_to_tier():
    assert primock_stem_parts("day1_consultation01", "Doctor") == \
        ("day1_consultation01", "doctor")


def test_two_files_one_encounter(tmp_path):
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "audio").mkdir()
    for role, text in (("doctor", "any medications"), ("patient", "just metformin")):
        stem = f"day1_consultation01_{role}"
        (tmp_path / "transcripts" / f"{stem}.TextGrid").write_text(tg(text))
        (tmp_path / "audio" / f"{stem}.wav").write_bytes(b"")
    utts = segment_primock(tmp_path)
    assert {u.encounter_id for u in utts} == {"primock_day1_consultation01"}
    by_role = {u.speaker: u for u in utts}
    assert set(by_role) == {"doctor", "patient"}
    assert by_role["patient"].audio_path.endswith("day1_consultation01_patient.wav")
    assert by_role["doctor"].uid == "primock_day1_consultation01_doctor_0001"
