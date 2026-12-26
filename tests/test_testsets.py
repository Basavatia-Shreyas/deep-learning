"""Test-set building: AfriSpeech parsing, speaker-disjoint splits, patient records."""

import datetime as dt
import json
import random

import pytest

from sunoasr.catalog.fhir import parse_simple_record
from sunoasr.catalog import testset_records as R
from sunoasr.data.segment import Utt, read_manifest
from sunoasr.data import testsets as T


def utt(enc, spk, dur=10.0, corpus="primock57", uid=None, **kw):
    kw.setdefault("accent", "UK")
    return Utt(uid=uid or f"{enc}_{spk}", encounter_id=enc, corpus=corpus, audio_path="x.wav",
               start=0.0, end=dur, duration=dur, speaker="doctor", text="hello", speaker_id=spk,
               **kw)


def test_old_manifests_without_the_new_fields_still_load(tmp_path):
    row = {"uid": "a", "encounter_id": "e", "corpus": "fareez", "audio_path": "x", "start": 0.0,
           "end": 1.0, "duration": 1.0, "speaker": "doctor", "text": "hi", "flags": []}
    (tmp_path / "m.jsonl").write_text(json.dumps(row) + "\n")
    [u] = read_manifest(tmp_path / "m.jsonl")
    assert (u.accent, u.speaker_id) == ("", "")


def test_afrispeech_turns_drop_every_timestamp_style():
    raw = ("00:00:98\n[Speaker 1]: How is the swelling?00:36:99\n00:01:100\n\n"
           "[Speaker 2]: I don't have.  [02:57:98\n[ Speaker 1]: Do you smoke? -1:48:-301:35:98\n"
           "Speaker 2: No\"")
    turns = T.afrispeech_turns(raw)
    assert turns == [("1", "How is the swelling?"), ("2", "I don't have."),
                     ("1", "Do you smoke?"), ("2", "No")]
    assert T.doctor_label(turns) == "1"


def test_afrispeech_marker_with_semicolon():
    assert T.afrispeech_turns("[Speaker 2]: No. [Speaker 1]; Do you drink?") == [
        ("2", "No."), ("1", "Do you drink?")]


def test_dev_clips_repeating_test_text_are_dropped():
    def read(enc, text):
        u = utt(enc, enc, corpus="eka", accent="Indian", flags=["read_speech"])
        u.text = text
        return u
    long = "this tablet is used to treat high blood pressure and also heart failure"
    us = [read("t", long), read("d1", long + " daily"), read("d2", "a different sentence"),
          read("t2", long)]
    assert [u.encounter_id for u in T.drop_repeated_from_dev(us, {"t", "t2"})] == ["t", "d2", "t2"]


def test_code_switched_clips_are_detected():
    assert T.is_code_switched("okay, ek kaam karte hain")
    assert T.is_code_switched("Okay \u0c28\u0c3e?")
    assert not T.is_code_switched("Give Dolo 650 tablet 3 times a day.")


def test_shared_speaker_keeps_encounters_together():
    us = [utt("a", "d1"), utt("b", "d1"), utt("b", "p2"), utt("c", "p2"), utt("d", "d9")]
    assert sorted(map(sorted, T.speaker_components(us))) == [["a", "b", "c"], ["d"]]


def test_split_is_speaker_disjoint_and_respects_forced_test():
    us = [utt(f"e{i}", f"s{i // 2}", uid=f"u{i}") for i in range(40)]
    sp = T.split_encounters(us, force_test={"e0"})
    T.check(us, sp)
    assert sp["train"] == [] and "e0" in sp["test"]
    assert 0.10 <= len(sp["val"]) / 40 <= 0.25


def test_check_rejects_speaker_leak_and_training_corpora():
    us = [utt("a", "d1", uid="1"), utt("b", "d1", uid="2")]
    with pytest.raises(ValueError, match="both test and dev"):
        T.check(us, {"train": [], "val": ["a"], "test": ["b"]})
    with pytest.raises(ValueError, match="training corpus"):
        T.check([utt("a", "d", corpus="multimed_en")], {"test": ["a"]})


# -- records ---------------------------------------------------------------

@pytest.fixture(scope="module")
def terms():
    return R.Terms()


def D(t):
    return {"speaker": "doctor", "text": t}


def P(t):
    return {"speaker": "patient", "text": t}


VISIT = [D("Do you have asthma?"), P("Yes, since I was a kid."),
         D("Do you have diabetes?"), P("No."),
         P("I have hypertension and I take amlodipine. I also take metoprolol."),
         P("My father had gout."), P("I think it could be migraine."),
         D("I'll prescribe amoxicillin today.")]


def names(x):
    return {f["name"] for f in x["facts"].values()}


def test_only_confirmed_facts_are_extracted(terms):
    x = R.extract(VISIT, terms)
    assert {"asthma", "hypertension", "amlodipine", "metoprolol"} <= names(x)
    assert not names(x) & {"diabetes", "gout", "migraine", "amoxicillin"}
    assert terms.key("diabetes") in x["denied"]


def test_relative_in_the_reply_is_not_the_patient(terms):
    x = R.extract([D("Any history of asthma?"), P("Yeah, his mom has asthma.")], terms)
    assert not x["facts"]


def test_record_rules_hold_for_many_visits(terms):
    for i in range(60):
        rec, prov = R.build_fresh(f"enc{i}", VISIT, terms)
        for k in R.LISTS:
            for e in rec[k]:
                for f in ("authored_on", "stopped_on", "date"):
                    assert e.get(f, "0") < rec["visit_date"]
        assert prov["confirmed_left_out"] and prov["spoken_in_record"]
        assert prov["unspoken_in_record"]
        have = {terms.key(e["name"]) for k in R.LISTS for e in rec[k]}
        assert not have & {terms.key(n) for n in ("diabetes", "gout", "migraine", "amoxicillin")}
        assert not have & {terms.key(n) for n in prov["confirmed_left_out"]}


def test_versions(terms):
    rec, prov = R.build_fresh("enc1", VISIT, terms)
    names_of = lambda r: {e["name"] for k in R.LISTS for e in r[k]}
    gone = names_of(rec) - names_of(R.missing(rec, prov, random.Random(0)))
    assert gone and gone <= {r["recorded_as"] for r in prov["spoken_in_record"]}
    cut = dt.date(2023, 6, 1).isoformat()
    old = R.stale(rec)
    assert all(R._date(e) < cut and e.get("stopped_on", "0") < cut
               for k in R.LISTS for e in old[k])
    assert R.messy(rec, terms, random.Random(1)) != rec


def test_simple_parser_reads_the_records(terms):
    rec, _ = R.build_fresh("enc1", VISIT, terms)
    p = parse_simple_record(rec)
    assert len(p.medications) == len(rec["medications"])
    assert all(isinstance(c, str) for c in p.conditions + p.procedures + p.tests + p.allergies)
    assert all(m.authored_on < R.VISIT_DATE for m in p.medications)


def test_kazi_records_only_use_the_hand_read_facts(terms):
    talk = [P("Sidney's depression is worse and he takes amlodipine."), P("I take klonopin.")]
    rec, prov = R.build_fresh("kazi_D0425-S1-T01", talk, terms)
    assert not prov["spoken_in_record"]
    have = {terms.key(e["name"]) for k in R.LISTS for e in rec[k]}
    assert not have & {terms.key("depression"), terms.key("amlodipine")}
    rec, prov = R.build_fresh("kazi_D0424-S2-T06", talk, terms)
    assert {r["spoken"] for r in prov["spoken_in_record"]} <= {"wellbutrin", "lexapro", "celexa"}
