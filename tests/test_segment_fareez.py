"""Cutting align.py output into manifest utterances (no torch, no audio)."""

import json

from sunoasr.data.segment import segment_fareez_aligned, split_at_pauses


def W(text, start, end, score=0.9):
    return {"text": text, "start": start, "end": end, "score": score}


def write_rec(tmp_path, turns, stem="RES0001", duration=600.0):
    d = tmp_path / "align"
    d.mkdir(exist_ok=True)
    rec = {"stem": stem, "audio_path": f"data/raw/fareez/{stem}.mp3",
           "duration_s": duration, "turns": turns}
    (d / f"{stem}.json").write_text(json.dumps(rec))
    (d / "_summary.tsv").write_text("ignored\n")
    return d


def turn(speaker, words):
    return {"speaker": speaker, "text": " ".join(w["text"] for w in words),
            "words": words}


def test_short_turn_is_one_padded_utterance(tmp_path):
    d = write_rec(tmp_path, [turn("doctor", [W("Any", 1.0, 1.2), W("meds?", 1.3, 1.8)])])
    [u] = segment_fareez_aligned(d)
    assert u.uid == "fareez_RES0001_doctor_0001"
    assert u.encounter_id == "fareez_RES0001"
    assert (u.start, u.end) == (0.9, 1.9)
    assert u.text == "Any meds?"
    assert u.flags == []


def test_long_turn_splits_at_widest_pause_and_fits_window():
    # 40 s of speech, a 1.5 s pause after a sentence at ~20 s.
    words = [W(f"w{i}", i, i + 0.8) for i in range(20)]
    words[-1]["text"] = "end."
    words += [W(f"v{i}", 21.5 + i, 22.3 + i) for i in range(20)]
    pieces = split_at_pauses(words, 29.8)
    assert len(pieces) == 2
    assert pieces[0][-1]["text"] == "end."
    assert all(p[-1]["end"] - p[0]["start"] <= 29.8 for p in pieces)
    assert sum(len(p) for p in pieces) == len(words)  # no word lost


def test_split_avoids_slivers():
    # Widest gap is right after the first word; it must not produce a
    # 0.5 s fragment when a reasonable cut exists.
    words = [W("Okay.", 0, 0.5)] + [W(f"w{i}", 3 + i, 3.8 + i) for i in range(35)]
    pieces = split_at_pauses(words, 29.8)
    assert all(p[-1]["end"] - p[0]["start"] >= 2.0 for p in pieces)
    assert all(p[-1]["end"] - p[0]["start"] <= 29.8 for p in pieces)


def test_low_confidence_dropped_unless_kept(tmp_path):
    d = write_rec(tmp_path, [
        turn("patient", [W("metoprolol", 5.0, 5.8, score=0.1)]),
        turn("doctor", [W("okay", 6.0, 6.4)]),
    ])
    kept = segment_fareez_aligned(d)
    assert [u.speaker for u in kept] == ["doctor"]
    both = segment_fareez_aligned(d, keep_low_align=True)
    assert both[0].flags == ["low_align"]


def test_fillers_do_not_drag_score_down(tmp_path):
    d = write_rec(tmp_path, [turn("patient", [
        W("um", 1.0, 1.2, score=0.01), W("lisinopril", 1.3, 2.0, score=0.9)])])
    [u] = segment_fareez_aligned(d)
    assert "low_align" not in u.flags


def test_untimed_turn_and_clip_to_file(tmp_path):
    d = write_rec(tmp_path, [
        {"speaker": "doctor", "text": "--", "words": [
            {"text": "--", "start": None, "end": None, "score": None}]},
        turn("patient", [W("bye", 9.6, 9.95)]),
    ], duration=10.0)
    [u] = segment_fareez_aligned(d)
    assert u.end == 10.0
    assert u.uid.endswith("patient_0001")
