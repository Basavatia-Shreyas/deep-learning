import datetime as dt
import json
import warnings

import pytest

from sunoasr.catalog.build import (CatalogSpec, ConfusableIndex, oracle_catalog,
                                   similarity, simulated_record, targets_for)
from sunoasr.catalog.fhir import (parse_fhir_bundle, parse_simple_record,
                                  staleness_variant)
from sunoasr.catalog.lexicon import DrugMatcher, default_lexicon
from sunoasr.catalog.sampler import SENTINEL, CatalogSampler, SamplerConfig, summarize


@pytest.fixture(scope="module")
def matcher():
    return DrugMatcher(default_lexicon())


@pytest.fixture(scope="module")
def index(matcher):
    return ConfusableIndex(matcher.entries)


# ------------------------------------------------------------------ lexicon

def test_multiword_beats_prefix(matcher):
    assert matcher.names_in("started insulin glargine") == ["insulin glargine"]
    assert matcher.names_in("started insulin") == ["insulin"]


def test_matcher_normalizes_input(matcher):
    assert matcher.names_in("She takes LISINOPRIL 10mg.") == ["lisinopril"]


def test_phrases_are_multiword_only(matcher):
    assert all(" " in p for p in matcher.phrases())


# ------------------------------------------------------------------ FHIR

FHIR_BUNDLE = {
    "resourceType": "Bundle",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pat-1"}},
        {"resource": {
            "resourceType": "MedicationRequest", "status": "active",
            "authoredOn": "2024-02-01",
            "medicationCodeableConcept": {"coding": [{
                "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                "code": "6918", "display": "Metoprolol"}]},
            "dosageInstruction": [{"text": "50 mg twice daily"}]}},
        {"resource": {
            "resourceType": "MedicationRequest", "status": "stopped",
            "authoredOn": "2021-05-01",
            "medicationCodeableConcept": {"text": "Atenolol"}}},
        {"resource": {
            "resourceType": "MedicationStatement", "status": "active",
            "effectiveDateTime": "2024-06-15T09:00:00Z",
            "medicationCodeableConcept": {"text": "Ibuprofen"}}},
        {"resource": {
            "resourceType": "AllergyIntolerance",
            "code": {"text": "Penicillin"}}},
        {"resource": {
            "resourceType": "Condition",
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "code": {"text": "Hypertension"}}},
        {"resource": {
            "resourceType": "Condition",
            "clinicalStatus": {"coding": [{"code": "resolved"}]},
            "code": {"text": "Bronchitis"}}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active"}},
    ],
}


def test_fhir_parses_rxnorm_and_status():
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    assert rec.patient_id == "pat-1"
    names = {m.name for m in rec.medications}
    assert {"metoprolol", "atenolol", "ibuprofen"} <= names
    met = next(m for m in rec.medications if m.name == "metoprolol")
    assert met.rxcui == "6918"
    assert met.authored_on == dt.date(2024, 2, 1)
    assert met.dose_text == "50 mg twice daily"
    assert met.is_active
    assert not next(m for m in rec.medications if m.name == "atenolol").is_active


def test_fhir_drops_unnamed_resources_instead_of_inventing():
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    assert all(m.name for m in rec.medications)
    assert parse_fhir_bundle.dropped == 1          # the status-only MedicationRequest


def test_fhir_resolved_conditions_excluded():
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    assert "hypertension" in rec.conditions
    assert "bronchitis" not in rec.conditions


def test_fhir_contained_medication_reference():
    bundle = {"resourceType": "Bundle", "entry": [{"resource": {
        "resourceType": "MedicationRequest", "status": "active",
        "medicationReference": {"reference": "#med1"},
        "contained": [{"resourceType": "Medication", "id": "med1",
                       "code": {"text": "Warfarin"}}]}}]}
    rec = parse_fhir_bundle(bundle)
    assert [m.name for m in rec.medications] == ["warfarin"]


def test_catalog_active_only_and_cap():
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    cat = rec.to_catalog(active_only=True)
    assert "metoprolol" in cat and "atenolol" not in cat
    assert "penicillin" in cat                      # allergies included
    assert len(rec.to_catalog(max_entries=1)) == 1


def test_catalog_as_of_prevents_leaking_the_encounter():
    """A med prescribed AT the visit must not be in the catalog for that visit."""
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    cat = rec.to_catalog(as_of=dt.date(2024, 3, 1))
    assert "metoprolol" in cat                      # prescribed Feb, fine
    assert "ibuprofen" not in cat                   # recorded June, must be dropped


def test_catalog_ordering_is_recency():
    rec = parse_fhir_bundle(FHIR_BUNDLE)
    cat = rec.to_catalog(active_only=True, include_allergies=False)
    assert cat.index("ibuprofen") < cat.index("metoprolol")


def test_simple_record_accepts_bare_strings():
    rec = parse_simple_record({"patient_id": "p", "medications":
                               ["Lisinopril", {"name": "Metformin",
                                               "status": "stopped"}]})
    assert [m.name for m in rec.medications] == ["lisinopril", "metformin"]
    assert rec.active_medications()[0].name == "lisinopril"


# ------------------------------------------------------------------ staleness

def test_staleness_modes(matcher, index):
    ref = "I have you on metoprolol fifty milligrams and lisinopril ten milligrams"
    enc = dt.date(2024, 6, 1)
    rec = simulated_record(ref, encounter_date=enc, matcher=matcher,
                           index=index, seed=3)
    fresh = staleness_variant(rec, mode="fresh", encounter_date=enc)
    stale = staleness_variant(rec, mode="stale", encounter_date=enc)
    hist = staleness_variant(rec, mode="all_history", encounter_date=enc)
    empty = staleness_variant(rec, mode="empty", encounter_date=enc)

    assert empty == []
    assert set(stale) <= set(fresh)                 # stale can only lose entries
    assert set(fresh) <= set(hist)                  # history is a superset
    assert len(hist) > len(fresh)                   # it contains stopped meds


def test_staleness_dropped_removes_exactly_one(matcher, index):
    enc = dt.date(2024, 6, 1)
    rec = simulated_record("on metoprolol daily", encounter_date=enc,
                           matcher=matcher, index=index, seed=1)
    fresh = staleness_variant(rec, mode="fresh", encounter_date=enc)
    dropped = staleness_variant(rec, mode="dropped", encounter_date=enc)
    assert len(dropped) == len(fresh) - 1


def test_unknown_staleness_mode_raises(matcher, index):
    rec = simulated_record("x", encounter_date=dt.date(2024, 1, 1),
                           matcher=matcher, index=index)
    with pytest.raises(ValueError):
        staleness_variant(rec, mode="nonsense")


# ------------------------------------------------------------------ confusables

def test_confusable_prefers_same_class(index):
    conf = index.confusable("metoprolol", 4)
    assert {"atenolol", "carvedilol", "bisoprolol", "propranolol"} & set(conf)
    assert "metoprolol" not in conf


def test_similarity_bounds():
    assert similarity("abc", "abc") == 1.0
    assert 0.0 <= similarity("metoprolol", "metolazone") < 1.0


# ------------------------------------------------------------------ catalogs

def test_oracle_catalog_contains_truth(matcher, index):
    ref = "metoprolol fifty milligrams and lisinopril"
    cat, truth = oracle_catalog(ref, CatalogSpec(size=12, seed=1),
                                matcher=matcher, index=index)
    assert len(cat) == 12
    assert set(truth) == {"metoprolol", "lisinopril"} <= set(cat)


def test_oracle_catalog_without_truth(matcher, index):
    """Regression: the spoken drug leaked back in as a 'distractor'.

    include_truth=False only removed it from `truth`; both distractor pools
    drew from the full lexicon and could re-add it, so a catalog built as
    negative silently contained the answer.
    """
    ref = "metoprolol fifty milligrams"
    for seed in range(30):
        cat, truth = oracle_catalog(
            ref, CatalogSpec(size=10, include_truth=False, seed=seed),
            matcher=matcher, index=index)
        assert truth == []
        assert "metoprolol" not in cat, f"leaked at seed {seed}"
        assert targets_for(cat, ref, matcher) == [0] * len(cat)


def test_targets_align_with_catalog_order(matcher):
    cat = ["aspirin", "metoprolol", "warfarin"]
    assert targets_for(cat, "take metoprolol daily", matcher) == [0, 1, 0]


def test_catalog_spec_validates():
    with pytest.raises(ValueError):
        CatalogSpec(size=0)
    with pytest.raises(ValueError):
        CatalogSpec(confusable_fraction=1.5)


# ------------------------------------------------------------------ sampler

def test_sentinel_is_index_zero(matcher, index):
    s = CatalogSampler(SamplerConfig(seed=1), matcher, index)
    c = s.sample("take metoprolol daily", epoch=0, idx=0)
    entries, targets = c.with_sentinel()
    assert entries[0] == SENTINEL
    assert len(entries) == len(targets)
    assert targets[0] == c.sentinel_target


def test_sentinel_target_is_one_exactly_when_negative(matcher, index):
    s = CatalogSampler(SamplerConfig(p_negative=1.0, seed=1), matcher, index)
    c = s.sample("take metoprolol daily", epoch=0, idx=0)
    assert c.is_negative and c.sentinel_target == 1 and sum(c.targets) == 0


def test_p_negative_one_never_includes_truth(matcher, index):
    s = CatalogSampler(SamplerConfig(p_negative=1.0, seed=5), matcher, index)
    for i in range(50):
        c = s.sample("on lisinopril and metformin", epoch=0, idx=i)
        assert sum(c.targets) == 0
        assert "lisinopril" not in c.entries and "metformin" not in c.entries


def test_p_negative_zero_always_includes_truth(matcher, index):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CatalogSampler(SamplerConfig(p_negative=0.0, seed=5), matcher, index)
    for i in range(30):
        c = s.sample("on lisinopril daily", epoch=0, idx=i)
        assert sum(c.targets) >= 1


def test_p_negative_zero_warns():
    with pytest.warns(RuntimeWarning, match="p_negative=0.0"):
        SamplerConfig(p_negative=0.0)


def test_sampler_is_deterministic(matcher, index):
    a = CatalogSampler(SamplerConfig(seed=11), matcher, index)
    b = CatalogSampler(SamplerConfig(seed=11), matcher, index)
    for i in range(10):
        ca = a.sample("on warfarin", epoch=2, idx=i)
        cb = b.sample("on warfarin", epoch=2, idx=i)
        assert ca.entries == cb.entries and ca.targets == cb.targets


def test_sampler_varies_across_epochs(matcher, index):
    s = CatalogSampler(SamplerConfig(seed=11), matcher, index)
    assert s.sample("on warfarin", epoch=0, idx=0).entries != \
        s.sample("on warfarin", epoch=1, idx=0).entries


def test_drugless_utterance_is_a_free_negative(matcher, index):
    s = CatalogSampler(SamplerConfig(p_negative=0.0, seed=2), matcher, index) \
        if False else CatalogSampler(SamplerConfig(p_negative=0.3, seed=2), matcher, index)
    c = s.sample("how has the pain been since we last spoke", epoch=0, idx=0)
    assert c.spoken == [] and c.is_negative and c.sentinel_target == 1
    assert len(c.entries) > 0                 # the catalog is still populated


def test_catalog_never_empty(matcher, index):
    s = CatalogSampler(SamplerConfig(p_negative=1.0, size_choices=(1,),
                                     size_weights=(1.0,), seed=3), matcher, index)
    for i in range(20):
        assert len(s.sample("on metoprolol", epoch=0, idx=i).entries) >= 1


def test_summarize_matches_configured_p_negative(matcher, index):
    refs = ["on metoprolol daily", "and lisinopril", "we will add atorvastatin"] * 60
    s = CatalogSampler(SamplerConfig(p_negative=0.3, seed=9), matcher, index)
    out = summarize(s, refs)
    assert out["frac_drugless_reference"] == 0.0
    assert 0.22 < out["frac_negative"] < 0.40     # ~0.3, sampling noise
    assert out["mean_positives_when_positive"] >= 1.0


def test_sampler_config_validates():
    with pytest.raises(ValueError):
        SamplerConfig(p_negative=1.5)
    with pytest.raises(ValueError):
        SamplerConfig(size_choices=(5, 10), size_weights=(1.0,))


# ------------------------------------------------------------------ B4 baseline

from sunoasr.infer.baselines import b4_fuzzy_postcorrect, write_hotwords_file  # noqa: E402

B4_CAT = ["metoprolol", "lisinopril", "hydrochlorothiazide", "advair diskus",
          "warfarin"]


def test_b4_corrects_a_near_miss():
    out, subs = b4_fuzzy_postcorrect("and you take metroprolol daily", B4_CAT)
    assert "metoprolol" in out
    assert subs == [("metroprolol", "metoprolol")]


def test_b4_corrects_multiword_entry():
    out, _ = b4_fuzzy_postcorrect("she uses advair diskin twice a day", B4_CAT)
    assert "advair diskus" in out


def test_b4_does_not_swallow_the_dose():
    """REGRESSION. The span 'metroprolol 50' once matched 'metoprolol' and the
    dose was deleted outright -- a silent clinical error, not a WER blip."""
    out, subs = b4_fuzzy_postcorrect("take metroprolol 50 mg daily", B4_CAT)
    assert "metoprolol" in out
    assert "50" in out.split(), f"dose deleted: {out!r}"
    assert "mg" in out.split()
    assert all("50" not in a for a, _ in subs)


def test_b4_word_counts_must_match():
    out, _ = b4_fuzzy_postcorrect("take warfarin 5 mg", B4_CAT)
    assert out.split() == ["take", "warfarin", "5", "mg"]


def test_b4_leaves_ordinary_speech_alone():
    for t in ["how has the pain been since we last spoke",
              "we discussed your blood pressure readings",
              "any shortness of breath or chest tightness"]:
        out, subs = b4_fuzzy_postcorrect(t, B4_CAT)
        assert subs == [], f"{t!r} -> {subs}"


def test_b4_empty_catalog_is_identity():
    assert b4_fuzzy_postcorrect("take metroprolol", []) == ("take metroprolol", [])


def test_b4_threshold_controls_aggressiveness():
    _, strict = b4_fuzzy_postcorrect("take metrop daily", B4_CAT, threshold=0.95)
    _, loose = b4_fuzzy_postcorrect("take metrop daily", B4_CAT, threshold=0.6)
    assert len(loose) >= len(strict)


def test_hotwords_file_format(tmp_path):
    p = tmp_path / "hw.txt"
    write_hotwords_file(str(p), ["advair diskus", "warfarin"], per_word_score=3.5)
    lines = p.read_text().strip().splitlines()
    assert lines == ["ADVAIR DISKUS :3.5", "WARFARIN :3.5"]
    write_hotwords_file(str(p), ["warfarin"])
    assert p.read_text().strip() == "WARFARIN"


def test_as_of_is_exclusive_by_default():
    """REGRESSION: a drug prescribed ON the encounter date leaked in.

    `<=` keeps the prescription written during the consultation you are
    transcribing, handing the model the answer. Invisible in every metric.
    """
    rec = parse_simple_record({"patient_id": "p", "medications": [
        {"name": "Metoprolol", "status": "active", "authored_on": "2024-02-01"},
        {"name": "Amoxicillin", "status": "active", "authored_on": "2024-06-01"},
    ]})
    visit = dt.date(2024, 6, 1)
    cat = rec.to_catalog(as_of=visit)
    assert "metoprolol" in cat
    assert "amoxicillin" not in cat, "same-day prescription leaked into the catalog"
    # Opt in explicitly for a genuinely prospective setting.
    assert "amoxicillin" in rec.to_catalog(as_of=visit, as_of_inclusive=True)


def test_undated_medications_are_kept():
    """A record with no dates must still produce a catalog, not an empty one."""
    rec = parse_simple_record({"patient_id": "p",
                               "medications": ["Warfarin", "Metformin"]})
    assert set(rec.to_catalog(as_of=dt.date(2024, 1, 1))) == {"warfarin", "metformin"}


def test_coverage_scan_additions_are_in_lexicon(matcher):
    for name in ("tylenol", "reactine", "thyroxine", "nurofen", "mebeverine"):
        assert name in matcher.by_name, name


def test_oversample_weights(matcher):
    from sunoasr.catalog.lexicon import oversample_weights
    w = oversample_weights(["take tylenol twice", "how are you"], matcher, 10)
    assert w == [10, 1.0]
    with pytest.raises(ValueError):
        oversample_weights(["x"], matcher, 0.5)
