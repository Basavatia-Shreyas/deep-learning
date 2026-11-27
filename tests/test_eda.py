"""EDA + external-data plumbing (no network, no spaCy, no torch)."""

import json

import pytest

pd = pytest.importorskip("pandas")

from sunoasr.data.extend import build_extended, extend_splits
from sunoasr.data.external import _finish, make_utt, pick_column, safe_id, write_fragment
from sunoasr.data.segment import Utt
from sunoasr.eda import analysis as A
from sunoasr.eda.categories import category_for
from sunoasr.eda.llm import chunk_key, make_chunks, validate
from sunoasr.eda.vocab import clean_name, is_common_word


# ---------------------------------------------------------------- categories
def test_category_priority_prefers_drug_over_substance():
    assert category_for(["T109", "T121"]) == "medication"
    assert category_for(["T184"]) == "symptom"
    assert category_for(["T033"]) is None          # "Finding" deliberately unmapped


# ---------------------------------------------------------------- external
def test_pick_column_case_insensitive_and_loud():
    assert pick_column(["Transcript", "x"], ["text", "transcript"]) == "Transcript"
    with pytest.raises(KeyError, match="columns are"):
        pick_column(["a"], ["text"], what="text")
    assert pick_column(["a"], ["text"], required=False) is None


def test_make_utt_ids_and_finish_filters():
    u = make_utt("syn_med", "clip 01/a", "voice-3", __import__("pathlib").Path("x.flac"), 3.21, " take  aspirin ")
    assert u.uid == "syn_med_clip_01_a" and u.encounter_id == "syn_med_voice_3"
    assert u.text == "take aspirin" and u.end == 3.21 and "external" in u.flags
    assert safe_id("..") == "x"
    df = pd.DataFrame({"clip_id": ["a", "b", "c", "a"],
                       "text": ["one two three", "", "x " * 200, "dup"],
                       "duration": [None, 2.0, None, 1.0], "speaker": None, "ref": "r"})
    out = _finish(df)
    assert list(out.clip_id) == ["a"]               # empty, >30 s and duplicate dropped
    assert out.duration_estimated.iloc[0]


def _utt(uid, enc, corpus="fareez", dur=2.0, text="hello"):
    return Utt(uid, enc, corpus, "a.wav", 0.0, dur, dur, "doctor", text)


def test_extend_adds_external_to_train_only(tmp_path):
    base = [_utt("f1", "fareez_1"), _utt("f2", "fareez_2"), _utt("p1", "primock_1", "primock57")]
    man = tmp_path / "manifest.jsonl"
    man.write_text("".join(json.dumps(u.__dict__) + "\n" for u in base))
    sp = tmp_path / "splits_t.json"
    sp.write_text(json.dumps({"train": ["fareez_1"], "val": ["fareez_2"], "test": ["primock_1"]}))
    frag = write_fragment("kaggle_medspeech", [_utt("kaggle_medspeech_a", "kaggle_medspeech_s1", "kaggle_medspeech")],
                          tmp_path / "ext")
    meta = build_extended(man, sp, [frag], tmp_path / "m_ext.jsonl", tmp_path / "s_ext.json")
    out = json.loads((tmp_path / "s_ext.json").read_text())
    assert out["val"] == ["fareez_2"] and out["test"] == ["primock_1"]
    assert out["train"] == ["fareez_1", "kaggle_medspeech_s1"]
    assert meta["n_external_utts"] == 1
    assert len((tmp_path / "m_ext.jsonl").read_text().splitlines()) == 4
    with pytest.raises(ValueError, match="collide"):
        extend_splits({"train": ["x"]}, [_utt("u", "x")])


# ---------------------------------------------------------------- llm helpers
def test_chunks_respect_encounters_and_size():
    utts = [{"uid": f"u{i}", "encounter_id": "e1" if i < 5 else "e2", "text": "t"} for i in range(8)]
    chunks = make_chunks(utts, max_lines=3)
    assert [len(c) for c in chunks] == [3, 2, 3]
    assert all(len({u["encounter_id"] for u in c}) == 1 for c in chunks)
    assert chunk_key(chunks[0], "m") != chunk_key(chunks[0], "other-model")


def test_validate_keeps_only_verbatim_terms():
    chunk = [{"uid": "a", "text": "I take Paracetemol daily"}, {"uid": "b", "text": "my knee hurts"}]
    terms = [
        {"line": 1, "text": "paracetemol", "category": "medication", "canonical": "Paracetamol", "misspelled": True},
        {"line": 2, "text": "knee", "category": "anatomy", "canonical": "knee", "misspelled": False},
        {"line": 2, "text": "ankle", "category": "anatomy", "canonical": "ankle", "misspelled": False},
        {"line": 9, "text": "x", "category": "anatomy", "canonical": "x", "misspelled": False},
    ]
    kept, rejected = validate(chunk, terms)
    assert rejected == 2
    assert kept[0]["text"] == "Paracetemol" and kept[0]["canonical"] == "paracetamol"
    assert (kept[1]["uid"], kept[1]["start"]) == ("b", 3)


# ---------------------------------------------------------------- vocab
def test_clean_name_and_common_words():
    assert clean_name("Tylenol") == "tylenol"
    assert clean_name("4-aminobenzoate") is None
    assert clean_name("insulin glargine") == "insulin glargine"
    assert is_common_word("today", set()) and not is_common_word("today", {"today"})


# ---------------------------------------------------------------- analysis
@pytest.fixture
def frames(tmp_path):
    utts = pd.DataFrame({
        "uid": ["u1", "u2", "u3"], "corpus": ["fareez", "fareez", "primock57"],
        "split": ["test", "test", "test"], "encounter_id": ["e1", "e1", "e2"],
        "duration": [3600.0, 1800.0, 1800.0],
        "text": ["I take Tylenol for my headache", "no meds", "ramipril and asthma"]})
    terms = pd.DataFrame({
        "uid": ["u1", "u1", "u3", "u3"], "text": ["Tylenol", "headache", "ramipril", "asthma"],
        "category": ["medication", "symptom", "medication", "condition"],
        "canonical": ["acetaminophen", "headache", "ramipril", "asthma"], "source": "x"})
    terms = A._attach(terms, utts)
    hyps = tmp_path / "h.jsonl"
    hyps.write_text("".join(json.dumps(r) + "\n" for r in [
        {"uid": "u1", "hyp": "I take tylenol for my head ache"},
        {"uid": "u3", "hyp": "Ramipril and asthma."}]))
    return utts, terms, hyps


def test_inventory_and_recall(frames):
    utts, terms, hyps = frames
    inv = A.inventory(terms, utts)
    f = inv.loc[("fareez", "test")]
    assert f["hours"] == 1.5 and f["medication"] == 1 and f["medication/h"] == pytest.approx(0.67, abs=0.01)
    summary, per = A.term_recall(terms, hyps)
    assert summary.loc[("fareez", "symptom"), "recall_%"] == 0.0      # "head ache" != headache
    assert summary.loc[("primock57", "medication"), "recall_%"] == 100.0
    missed = A.most_missed(per, "symptom")
    assert missed.index[0] == "headache"


def test_merge_sources_dedupes(frames):
    _, terms, _ = frames
    other = terms.iloc[:1].assign(source="y", category="substance")
    m = A.merge_sources(terms, other)
    assert len(m) == 4
    row = m[m.term == "tylenol"].iloc[0]
    assert row.sources == "x+y" and row.category == "medication"   # first frame wins


def test_select_clips_budget_and_speaker_cap():
    clips = pd.DataFrame({"clip_id": [f"c{i}" for i in range(6)], "duration": [10.0] * 6,
                          "speaker": ["s1", "s1", "s1", "s2", "s3", "s4"]})
    terms = pd.DataFrame({"uid": ["c0", "c1", "c2", "c3"], "category": "medication",
                          "term": ["a", "b", "c", "d"]})
    scored = A.clip_scores(clips, terms)
    assert scored.set_index("clip_id").loc["c0", "n_medication"] == 1
    sel = A.select_clips(scored, target_hours=40 / 3600, per_speaker_max_s=20,
                         random_fraction=0.25)
    assert sel["duration"].sum() == 40
    assert (sel["speaker"] == "s1").sum() <= 2
