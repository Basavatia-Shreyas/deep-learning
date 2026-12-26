"""Kazi draft sheets: only hand-checked rows may reach the test set."""

import csv
import json

from sunoasr.data import kazi as K


def word(t, s, e, c=0.99):
    return {"word": t, "punctuated_word": t, "start": s, "end": e, "confidence": c}


def sheet(path, marks):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(K.COLS)
        for i, m in enumerate(marks):
            w.writerow([i, i * 2, i * 2 + 1.5, "doctor", "low", m, f'he said "hi" {i}', ""])


def test_only_checked_rows_are_used(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "SHEETS", tmp_path)
    sheet(tmp_path / "D1.tsv", ["y", ""])
    sheet(tmp_path / "D2.tsv", ["y", "x", "Y", "c"])
    us = K.checked_utts({"kazi_D2|doctor": "v1"})
    assert [u.uid for u in us] == ["kazi_D1_doctor_0000", "kazi_D2_doctor_0000",
                                   "kazi_D2_doctor_0002", "kazi_D2_doctor_0003"]
    assert ["not_heard" in u.flags for u in us] == [False, False, False, True]
    assert us[1].text == 'he said "hi" 0' and us[1].speaker_id == "v1"
    assert [t["verified"] for t in K.all_turns("D1")] == [True, False]
    assert len(K.all_turns("D2")) == 3


def test_rows_join_split_and_keep_every_word():
    long = [word(f"w{i}", i, i + 0.5) for i in range(70)]
    d = {"results": {"utterances": [
        {"channel": 1, "start": 0, "end": 69.5, "words": long},
        {"channel": 0, "start": 70, "end": 71, "words": [word("a", 70, 71)]},
        {"channel": 0, "start": 71.5, "end": 72, "words": [word("b", 71.5, 72)]}]}}
    rows = K.rows_from_deepgram(d)
    assert rows[-1]["text"] == "a b"
    assert " ".join(r["text"] for r in rows[:-1]).split() == [w["word"] for w in long]
    assert all(r["end"] - r["start"] <= 30 for r in rows)


def test_google_differences_land_on_the_right_row():
    rows = [{"text": "I take prozac"}, {"text": "and I sleep"}]
    assert K._google_diffs(rows, "I take pros and I sleep") == {0: ["prozac > pros"]}


def test_focus_finds_misspelled_and_misheard_drugs():
    from sunoasr.catalog.lexicon import DrugEntry
    med = [DrugEntry(n, None, None) for n in ("ephedrine", "klonopin", "wellbutrin", "aleve")]
    med.append(DrugEntry("asthma", None, None, category="condition"))
    s = K.Suspects(med, set("i take the for my cold and it in morning would rather leave sorry".split()))
    rows = [{"text": t, "google_differs": g} for t, g in [
        ("I take the efedrine", ""), ("sorry", ""), ("the copaplane in my morning", ""),
        ("rather leave it", "leave > aleve"), ("I take klonopin", ""), ("I doesn't", "")]]
    got = s.session(rows, "i take the ephedrine sorry the klonopin in my morning rather leave it "
                          "i take klonopin i doesn t")
    assert {i: g["why"] for i, g in got.items()} == {0: "drug", 2: "drug", 3: "drug", 4: "drug_name"}
    assert got[2]["script"] == "klonopin" and got[0]["suspect"] == ["efedrine"]


def test_recheck_card_shows_again_until_answered(tmp_path):
    from sunoasr.data.kazi_cards import Deck
    sheet(tmp_path / "D1.tsv", ["y"])
    card = {"id": "D1_0000", "session": "D1", "row": 0, "recheck": "2026-01-01T00:00:00"}
    (tmp_path / "_cards.json").write_text(json.dumps([card]))
    (tmp_path / "_log.jsonl").write_text(json.dumps({"id": "D1_0000", "time": "2025-12-31T00:00:00"}) + "\n")
    deck = Deck(tmp_path)
    assert deck.state()[0]["checked"] == ""
    deck.save("D1_0000", "y", "he said ephedrine")
    assert deck.state()[0]["checked"] == "y" and deck.state()[0]["text"] == "he said ephedrine"
