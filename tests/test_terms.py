"""Multi-category term lexicon, term lists, and the term scorer."""

import datetime as dt
import json
import random
from types import SimpleNamespace

import pytest

from sunoasr.catalog.fhir import staleness_variant
from sunoasr.catalog.lexicon import DrugMatcher, load_lexicon
from sunoasr.catalog.term_catalog import (TermCatalogSampler, TermIndex, TermSamplerConfig,
                                          build_term_catalog, term_catalog, term_record)
from sunoasr.catalog.terms import build_term_lexicon
from sunoasr.eval.score_terms import atomize_terms, report, score_file, term_predicates

LEX = """# toy
# name\tid\tclass\tcategory\tgroup
atorvastatin\t1\tstatin\tmedication\trx:atorvastatin
lipitor\t2\tstatin\tmedication\trx:atorvastatin
simvastatin\t3\tstatin\tmedication\trx:simvastatin
metformin\t4\tbiguanide\tmedication\trx:metformin
metoprolol\t5\tbeta\tmedication\trx:metoprolol
hypertension\tC1\t\tcondition\tcui:C1
high blood pressure\tC1\t\tcondition\tcui:C1
hypotension\tC2\t\tcondition\tcui:C2
diabetes\tC3\t\tcondition\tcui:C3
asthma\tC4\t\tcondition\tcui:C4
colonoscopy\tC5\t\tprocedure\tcui:C5
appendectomy\tC6\t\tprocedure\tcui:C6
blood test\tC7\t\ttest\tcui:C7
headache\tC8\t\tsymptom\tcui:C8
"""


@pytest.fixture()
def lex(tmp_path):
    p = tmp_path / "terms.tsv"
    p.write_text(LEX)
    return load_lexicon(p)


@pytest.fixture()
def index(lex):
    return TermIndex(lex, ("medication", "condition", "procedure", "test"))


def test_three_column_lexicon_still_loads(tmp_path):
    p = tmp_path / "d.tsv"
    p.write_text("aspirin\t1191\tanalgesic\n")
    (e,) = load_lexicon(p)
    assert (e.category, e.group, e.drug_class) == ("medication", None, "analgesic")


def test_index_categories_aliases_and_lookalikes(index):
    assert "headache" not in index.category_of            # symptom not list-able by default
    assert index.aliases("lipitor") == ["atorvastatin"]
    assert index.aliases("hypertension") == ["high blood pressure"]
    assert all(index.category_of[n] == "condition" for n in index.confusable("hypertension", 5))
    assert index.matcher().names_in("high blood pressure and a headache") == ["high blood pressure"]


def test_catalog_contains_truth_and_aliases(index):
    m = index.matcher()
    cat, truth = term_catalog("he takes lipitor for high blood pressure", size=10,
                              rng=random.Random(0), matcher=m, index=index)
    assert set(truth) == {"lipitor", "high blood pressure"}
    assert {"lipitor", "atorvastatin", "high blood pressure", "hypertension"} <= set(cat)
    assert len(cat) == 10 and len(set(cat)) == 10


def test_absent_removes_spoken_and_their_aliases(index):
    m = index.matcher()
    for seed in range(20):
        cat, truth = term_catalog("he takes lipitor for high blood pressure", size=12,
                                  rng=random.Random(seed), matcher=m, index=index, absent=True)
        assert truth == []
        assert not {"lipitor", "atorvastatin", "high blood pressure", "hypertension"} & set(cat)


def test_sampler_targets_align_and_partial_negatives(index):
    m = index.matcher()
    s = TermCatalogSampler(TermSamplerConfig(p_negative=0.5, seed=1), m, index)
    kinds = set()
    for i in range(200):
        c = s.sample("metformin for diabetes", epoch=0, idx=i)
        assert len(c.entries) == len(c.targets)
        assert c.sentinel_target == (0 if any(c.targets) else 1)
        for e, t in zip(c.entries, c.targets):
            assert t == (e in {"metformin", "diabetes"})
        kinds.add(sum(c.targets))
    assert kinds == {0, 1, 2}                 # full negative, partial, full positive
    # deterministic per (epoch, idx)
    assert s.sample("asthma", epoch=2, idx=7).entries == s.sample("asthma", epoch=2, idx=7).entries


def test_record_has_every_category_and_staleness_works(index):
    m = index.matcher()
    rec = term_record("lipitor and a colonoscopy", encounter_date=dt.date(2024, 6, 1),
                      matcher=m, index=index, seed=3)
    cats = {e.source for e in rec.medications}
    assert {"medication", "condition", "procedure", "test"} <= cats
    names = {e.name for e in rec.medications}
    assert names & {"lipitor", "atorvastatin"} and "colonoscopy" in names
    for mode in ("fresh", "stale", "all_history", "dropped"):
        staleness_variant(rec, mode=mode, encounter_date=dt.date(2024, 6, 1),
                          rng=random.Random(0), max_entries=40)


def test_decode_alias_expansion_restores_spoken_name(index):
    m = index.matcher()
    utt = SimpleNamespace(text="lipitor", encounter_id="e1")
    args = SimpleNamespace(catalog_source="simulated", visit_date="2024-06-01",
                           staleness="fresh", catalog_size=40, record_scope="utterance",
                           seed=0, no_aliases=False, absent_drug=False, confusable_fraction=0.5)
    for seed in range(10):
        assert "lipitor" in build_term_catalog(utt, args, m, index, rng_seed=seed)
    args.no_aliases = True
    present = [("lipitor" in build_term_catalog(utt, args, m, index, rng_seed=s)) for s in range(30)]
    assert 0 < sum(present) < 30          # recorded under either name half the time


def test_build_term_lexicon_precision_filter(tmp_path):
    rx = tmp_path / "rx.tsv"
    rx.write_text("metformin\t4\tbiguanide\n")
    texts = tmp_path / "texts.jsonl"
    tags = tmp_path / "tags.jsonl"
    rows = [("u1", "my hypertension is bad"), ("u2", "hypertension again"),
            ("u3", "i have a cold"), ("u4", "a cold drink"), ("u5", "it is cold out"),
            ("u6", "cold hands"), ("u7", "the hypertension"), ("u8", "cold weather")]
    texts.write_text("".join(json.dumps({"uid": u, "text": t}) + "\n" for u, t in rows))

    def span(t, cat, cui):
        return {"text": t, "category": cat, "cui": cui, "score": 0.95, "start": 0, "end": 1}
    tagd = {"u1": [span("hypertension", "condition", "C1")],
            "u2": [span("Hypertension", "condition", "C1")],
            "u7": [span("hypertension", "condition", "C1")],
            "u3": [span("cold", "condition", "C9")], "u6": [span("cold", "condition", "C9")]}
    tags.write_text("".join(json.dumps({"uid": u, "spans": tagd.get(u, [])}) + "\n"
                            for u, _ in rows))
    out = tmp_path / "terms.tsv"
    st = build_term_lexicon([tags], [texts], out=out, drug_lexicon=rx,
                            brand_map=tmp_path / "none.tsv")
    names = {e.name: e for e in load_lexicon(out)}
    assert "hypertension" in names and names["hypertension"].category == "condition"
    assert names["hypertension"].group == "cui:C1"
    assert "cold" not in names                   # tagged in 2 of 5 occurrences: ambiguous
    assert names["metformin"].category == "medication"
    assert st["kept"] == 1


def test_score_terms_counts_by_category(lex):
    m = DrugMatcher(lex)
    preds = term_predicates(lex, ["medication", "condition", "procedure", "test"])
    assert atomize_terms("High blood pressure, doc!", m, drop_fillers=True) == ["high_blood_pressure", "doc"]
    U = SimpleNamespace
    by_uid = {"a": U(uid="a", encounter_id="e", text="take metformin for diabetes"),
              "b": U(uid="b", encounter_id="e", text="i have a headache"),
              "c": U(uid="c", encounter_id="e", text="see you next week")}
    hyps = {"a": {"hyp": "take metoprolol for diabetes", "catalog": ["metformin", "asthma"]},
            "b": {"hyp": "i have a headache", "catalog": ["asthma"]},
            "c": {"hyp": "see you next asthma", "catalog": ["asthma"]}}
    r = report(score_file(hyps, by_uid, m, preds, drop_fillers=True),
               ["medical_term", "record_term", "medication", "condition", "symptom"])
    assert r["medication_n"] == 1 and r["medication_er"] == 1.0
    assert r["symptom_n"] == 1 and r["symptom_er"] == 0.0
    assert r["medical_term_n"] == 3                 # metformin, diabetes, headache
    assert r["over_correction_rate"] == 0.5         # b and c are negatives; c says "asthma"


def test_curation_drops_everyday_words_and_negations(tmp_path):
    from sunoasr.catalog.terms import curate_keep, curate_lexicon
    assert curate_keep("hypertension", "condition") and curate_keep("acromegaly", "condition")
    assert not curate_keep("no allergies", "condition")
    assert not curate_keep("depressed", "condition")          # adjective, not a diagnosis
    assert not curate_keep("dish", "condition")
    assert curate_keep("colonoscopy", "test") and not curate_keep("labs", "test")
    assert curate_keep("hysterectomy", "procedure") and not curate_keep("prescribed", "procedure")
    assert curate_keep("metformin", "medication") and not curate_keep("coke", "medication")
    assert not curate_keep("um sore throat", "condition")
    assert curate_keep("headache", "symptom")                 # scored-only categories untouched
    src = tmp_path / "v1.tsv"
    src.write_text("# h1\n# h2\n# name\tid\tclass\tcategory\tgroup\n"
                   "metformin\t1\t\tmedication\trx:metformin\nprescribed\t\t\tprocedure\t\n"
                   "asthma\tC2\t\tcondition\tcui:C2\n")
    st = curate_lexicon(src, tmp_path / "v2.tsv")
    assert st["kept"] == 2 and st["dropped"] == {"procedure": 1}
    assert {e.name for e in load_lexicon(tmp_path / "v2.tsv")} == {"metformin", "asthma"}
