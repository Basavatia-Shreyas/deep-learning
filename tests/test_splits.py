"""Encounter-level, per-corpus stratified splits."""

import pytest

from sunoasr.data.segment import Utt
from sunoasr.data.splits import apply_splits, make_splits


def corpus(name, n_enc, utts_per=3):
    return [Utt(uid=f"{name}_{e}_{i}", encounter_id=f"{name}_{e:03d}", corpus=name,
                audio_path="x.wav", start=0, end=1, duration=1, speaker="doctor",
                text="hi")
            for e in range(n_enc) for i in range(utts_per)]


UTTS = corpus("fareez", 272) + corpus("primock57", 57)


def test_exact_counts_per_corpus():
    sp = make_splits(UTTS)
    by = apply_splits(UTTS, sp)
    enc = lambda split, c: len({u.encounter_id for u in by[split] if u.corpus == c})
    assert (enc("train", "fareez"), enc("val", "fareez"), enc("test", "fareez")) == (190, 41, 41)
    assert (enc("train", "primock57"), enc("val", "primock57"), enc("test", "primock57")) == (28, 9, 20)


def test_no_encounter_in_two_splits_and_none_lost():
    sp = make_splits(UTTS)
    all_ids = sp["train"] + sp["val"] + sp["test"]
    assert len(all_ids) == len(set(all_ids)) == 272 + 57


def test_deterministic_and_seed_changes_it():
    assert make_splits(UTTS) == make_splits(list(reversed(UTTS)))
    assert make_splits(UTTS, seed=1)["test"] != make_splits(UTTS)["test"]


def test_adding_a_corpus_does_not_move_the_others():
    a = make_splits(UTTS)
    b = make_splits(UTTS + corpus("other", 10))
    for k in a:
        assert set(a[k]) <= set(b[k])


def test_override_and_exclude():
    sp = make_splits(UTTS, fractions={"primock57": (0.0, 1.0 - 1e-9)},
                     exclude_encounters=("fareez_000",))
    assert "fareez_000" not in sp["train"] + sp["val"] + sp["test"]
    with pytest.raises(ValueError):
        make_splits(UTTS, fractions={"fareez": (0.5, 0.5)})


# --------------------------------------------------------------------------
# holdout scheme
# --------------------------------------------------------------------------

from sunoasr.data.splits import split_tag  # noqa: E402


def test_holdout_corpus_is_test_only():
    sp = make_splits(UTTS, holdout=("primock57",))
    by = apply_splits(UTTS, sp)
    assert not any(u.corpus == "primock57" for u in by["train"] + by["val"])
    test_pm = {u.encounter_id for u in by["test"] if u.corpus == "primock57"}
    assert len(test_pm) == 57
    # the training corpus keeps its in-domain test set, unchanged from mixed
    mixed = make_splits(UTTS)
    fz = lambda s: {e for e in s if e.startswith("fareez")}
    for k in ("train", "val", "test"):
        assert fz(sp[k]) == fz(mixed[k])


def test_holdout_other_direction():
    sp = make_splits(UTTS, holdout=("fareez",))
    assert all(e.startswith("primock57") for e in sp["train"] + sp["val"])
    assert sum(e.startswith("fareez") for e in sp["test"]) == 272


def test_holdout_errors():
    with pytest.raises(ValueError, match="not in manifest"):
        make_splits(UTTS, holdout=("primock",))  # typo
    with pytest.raises(ValueError, match="nothing left"):
        make_splits(UTTS, holdout=("fareez", "primock57"))


def test_tags():
    assert split_tag("mixed") == "mixed"
    assert split_tag("holdout") == "holdout_primock57"
    assert split_tag("holdout", "fareez") == "holdout_fareez"
