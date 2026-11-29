import math

from sunoasr.metrics import (ErrorCounts, align, combine, corpus_report, count_all,
                             error_table, is_dosage, make_is_medication,
                             over_correction_rate, paired_bootstrap_delta,
                             score_utterance, stat_category, stat_wer,
                             bootstrap_ci)


def test_align_basic():
    ops = align("a b c".split(), "a x c".split())
    assert [o.kind for o in ops] == ["equal", "sub", "equal"]


def test_align_insertion_and_deletion():
    assert [o.kind for o in align("a b".split(), "a b c".split())] == \
        ["equal", "equal", "ins"]
    assert [o.kind for o in align("a b c".split(), "a c".split())] == \
        ["equal", "del", "equal"]


def test_wer_identical_but_dosage_differs():
    """The motivating example: WER cannot tell a dose error from a filler."""
    ref = "take 100 mg of metoprolol daily and rest".split()
    h_dose = "take 10 mg of metoprolol daily and rest".split()
    h_filler = "take 100 mg of metoprolol uh daily and rest".split()

    assert count_all(ref, h_dose).errors == count_all(ref, h_filler).errors == 1
    assert math.isclose(count_all(ref, h_dose).rate, count_all(ref, h_filler).rate)

    # ... but the dosage category separates them cleanly.
    assert count_all(ref, h_dose, is_dosage).attributable_rate == 0.5
    assert count_all(ref, h_filler, is_dosage).attributable_rate == 0.0


def test_empty_reference_is_nan_not_zero():
    c = ErrorCounts(ref_n=0)
    assert math.isnan(c.rate)
    assert math.isnan(c.attributable_rate)


def test_counts_add():
    a, b = ErrorCounts(10, 1, 1, 1, 8), ErrorCounts(5, 1, 0, 0, 4)
    assert combine([a, b]) == ErrorCounts(15, 2, 1, 1, 12)


def test_medication_predicate_atomic():
    is_med = make_is_medication(["advair diskus", "metoprolol"])
    assert is_med("metoprolol")
    assert is_med("advair_diskus")
    assert not is_med("daily")


def test_medication_counted_atomically():
    is_med = make_is_medication(["advair diskus"])
    ref = "uses advair_diskus daily".split()
    hyp = "uses advair_diskin daily".split()
    c = count_all(ref, hyp, is_med)
    assert (c.ref_n, c.sub) == (1, 1)
    assert c.attributable_rate == 1.0        # one drug, got it wrong


def test_hallucinated_drug_counts_as_insertion():
    is_med = make_is_medication(["warfarin"])
    c = count_all("no new medications".split(),
                  "no new warfarin medications".split(), is_med)
    assert c.ins == 1 and c.ref_n == 0


def _scored(uid, enc, ref, hyp, catalog=(), lex=()):
    return score_utterance(uid, enc, ref.split(), hyp.split(),
                           drug_lexicon=lex, catalog=catalog)


def test_over_correction_rate_measured_on_negatives_only():
    lex = ["warfarin", "metoprolol"]
    good = _scored("u1", "e1", "how are you feeling", "how are you feeling",
                   catalog=["warfarin"], lex=lex)
    bad = _scored("u2", "e1", "how are you feeling", "how are you warfarin",
                  catalog=["warfarin"], lex=lex)
    positive = _scored("u3", "e2", "take metoprolol", "take metoprolol",
                       catalog=["metoprolol"], lex=lex)
    assert good.catalog_negative and bad.catalog_negative
    assert not positive.catalog_negative
    # 1 false alarm out of 2 negative utterances; the positive is excluded.
    assert over_correction_rate([good, bad, positive]) == 0.5


def test_over_correction_nan_without_negatives():
    s = _scored("u1", "e1", "take metoprolol", "take metoprolol",
                catalog=["metoprolol"], lex=["metoprolol"])
    assert math.isnan(over_correction_rate([s]))


def test_corpus_report_aggregates_counts_not_rates():
    # A long correct utterance and a short wrong one. The mean of per-utterance
    # rates (0.5) is NOT the corpus rate (1/5).
    a = _scored("u1", "e1", "a b c d", "a b c d")
    b = _scored("u2", "e2", "x", "y")
    rep = corpus_report([a, b])
    assert rep["wer"] == 1 / 5
    assert rep["n_utterances"] == 2


def test_bootstrap_clusters_by_encounter():
    """Clustered resampling must give WIDER intervals than naive resampling.

    Constructed with maximal intra-encounter correlation: every utterance in an
    encounter is either all-correct or all-wrong, which is the realistic case
    (one bad recording ruins a whole consultation). Resampling utterances then
    treats 300 correlated observations as 300 independent ones and understates
    the interval; resampling the 30 encounters does not.
    """
    scored = []
    for e in range(30):
        bad = (e % 10) < 3                       # 30% of encounters are bad
        for u in range(10):
            scored.append(_scored(f"u{e}_{u}", f"e{e}", "a b c",
                                  "a x c" if bad else "a b c"))
    _, lo_c, hi_c = bootstrap_ci(scored, stat_wer, n_boot=400, seed=1, cluster=True)
    _, lo_u, hi_u = bootstrap_ci(scored, stat_wer, n_boot=400, seed=1, cluster=False)
    assert (hi_c - lo_c) > (hi_u - lo_u), (
        f"clustered width {hi_c - lo_c:.4f} should exceed "
        f"unclustered {hi_u - lo_u:.4f}")


def test_bootstrap_point_inside_interval():
    scored = [_scored(f"u{i}", f"e{i % 6}", "a b c", "a b c" if i % 3 else "a x c")
              for i in range(60)]
    point, lo, hi = bootstrap_ci(scored, stat_wer, n_boot=300, seed=1)
    assert lo <= point <= hi


def test_bootstrap_single_group_returns_nan_interval():
    scored = [_scored("u1", "e1", "a b", "a b")]
    point, lo, hi = bootstrap_ci(scored, stat_wer, n_boot=50)
    assert point == 0.0 and math.isnan(lo) and math.isnan(hi)


def test_paired_bootstrap_detects_improvement():
    base = [_scored(f"u{i}", f"e{i % 5}", "take metoprolol daily",
                    "take metoprolol daily" if i % 2 else "take metolazone daily")
            for i in range(40)]
    better = [_scored(f"u{i}", f"e{i % 5}", "take metoprolol daily",
                      "take metoprolol daily") for i in range(40)]
    r = paired_bootstrap_delta(base, better, stat_wer, n_boot=300, seed=2)
    assert r["delta"] < 0          # WER went down
    assert r["hi"] <= 0


def test_paired_bootstrap_rejects_mismatched_sets():
    a = [_scored("u1", "e1", "a", "a")]
    b = [_scored("u9", "e1", "a", "a")]
    try:
        paired_bootstrap_delta(a, b, stat_wer)
    except ValueError as e:
        assert "shared uids" in str(e)
    else:
        raise AssertionError("should have raised")


def test_error_table_lists_confusions():
    s = [_scored("u1", "e1", "take metoprolol", "take metolazone")] * 3
    tbl = error_table(s)
    assert ("metoprolol", "metolazone", 3) in tbl


def test_stat_category_helper():
    s = [_scored("u1", "e1", "100 mg daily", "10 mg daily")]
    assert stat_category("dosage")(s) == 0.5


def test_laterality_needs_side_context():
    from sunoasr.metrics import laterality_flags
    toks = "right ok is that right my right knee on the left left and right i left work bilateral".split()
    flagged = [t for t, f in zip(toks, laterality_flags(toks)) if f]
    # discourse 'right', 'is that right', and the verb 'left' are not laterality
    assert flagged == ["right", "left", "left", "right", "bilateral"]


def test_discourse_right_not_charged_as_laterality():
    from sunoasr.metrics import score_utterance
    s = score_utterance("u", "e", "right ok so your left knee".split(),
                        "alright ok so your left knee".split())
    assert s.per_category["laterality"].ref_n == 1        # only 'left knee'
    assert s.per_category["laterality"].errors == 0
    s = score_utterance("u", "e", "pain in the right knee".split(),
                        "pain in the left knee".split())
    assert s.per_category["laterality"].sub == 1          # real side swap still caught
