"""Catalog construction for the experiments.

The research problem: Fareez and PriMock57 ship transcripts and audio but NO
patient records.  So the catalog has to be constructed, and HOW you construct
it decides whether your result means anything.

    oracle_catalog      drugs actually spoken + distractors.  This is the
                        ceiling: the right answer is always present.  Report it
                        as an upper bound, never as the headline.
    simulated_record    a synthetic PatientRecord built around the encounter,
                        with history and stopped meds.  Use `fhir.staleness_variant`
                        on it for E3.
    distractors         the part that makes the task hard.  Random drugs are
                        too easy -- the model can separate 'metoprolol' from
                        'cetirizine' acoustically.  Confusable distractors
                        (same class, or near in edit distance) are what force
                        the adapter to actually listen.

If your catalogs are random-only, expect a large gain that evaporates on any
realistic record.  Build the confusable set.
"""

from __future__ import annotations

import datetime as _dt
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from ..normalize import normalize_for_scoring
from .fhir import MedEntry, PatientRecord
from .lexicon import DrugEntry, DrugMatcher, default_lexicon


# --------------------------------------------------------------------------
# Confusability
# --------------------------------------------------------------------------

def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1.0 identical, 0.0 maximally different. Length-normalized edit distance."""
    if not a or not b:
        return 0.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


class ConfusableIndex:
    """Nearest neighbours in the drug lexicon by orthographic similarity.

    Orthographic, not phonetic -- deliberately.  A real phonetic index needs
    g2p plus a phone-level distance, which is `models.bias_encoder`'s job at
    training time; for CONSTRUCTING distractors, character similarity picks out
    exactly the pairs that matter ('metoprolol'/'metolazone',
    'clonazepam'/'clonidine') at a fraction of the complexity.

    O(n^2) over the lexicon at build time. Pure Python is fine for the 188-name
    seed list but takes ~10 min for the 7.5k-name RxNorm list, so when
    rapidfuzz is installed the same similarity is computed in C, in row
    chunks (seconds, bounded memory). Both paths give identical neighbours:
    highest similarity first, ties broken by name, descending.
    """

    def __init__(self, entries: Sequence[DrugEntry], top_k: int = 25):
        self.entries = list(entries)
        self.top_k = top_k
        names = [e.name for e in self.entries]
        self._by_name = {e.name: e for e in self.entries}
        self.by_class: dict[str, list[str]] = {}
        for e in self.entries:
            if e.drug_class:
                self.by_class.setdefault(e.drug_class, []).append(e.name)
        try:
            self.neighbours = self._neighbours_fast(names, top_k)
        except ImportError:
            self.neighbours = self._neighbours_slow(names, top_k)

    @staticmethod
    def _neighbours_slow(names: list[str], top_k: int) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i, a in enumerate(names):
            scored = [(similarity(a, b), b) for j, b in enumerate(names) if i != j]
            scored.sort(reverse=True)
            out[a] = [b for _, b in scored[:top_k]]
        return out

    @staticmethod
    def _neighbours_fast(names: list[str], top_k: int,
                         chunk: int = 512) -> dict[str, list[str]]:
        import numpy as np
        from rapidfuzz.distance import Levenshtein
        from rapidfuzz.process import cdist

        out: dict[str, list[str]] = {}
        n = len(names)
        k = min(top_k, n - 1)
        if k <= 0:
            return {a: [] for a in names}
        for start in range(0, n, chunk):
            block = cdist(names[start:start + chunk], names,
                          scorer=Levenshtein.normalized_similarity,
                          dtype=np.float64, workers=-1)
            for r, row in enumerate(block):
                i = start + r
                row[i] = -1.0                              # never your own neighbour
                kth = np.partition(row, n - k)[n - k]      # k-th largest score
                cand = np.nonzero(row >= kth)[0]
                ranked = sorted(cand, key=lambda j: (row[j], names[j]), reverse=True)
                out[names[i]] = [names[j] for j in ranked[:k]]
        return out

    def confusable(self, name: str, k: int) -> list[str]:
        """k distractors: same-class first, then orthographic neighbours."""
        name = normalize_for_scoring(name)
        out: list[str] = []
        entry = self._by_name.get(name)
        if entry and entry.drug_class:
            out += [n for n in self.by_class.get(entry.drug_class, []) if n != name]
        for n in self.neighbours.get(name, []):
            if n not in out:
                out.append(n)
        return out[:k]


# --------------------------------------------------------------------------
# Catalogs
# --------------------------------------------------------------------------

@dataclass
class CatalogSpec:
    """How to build one catalog. Every experiment is a different CatalogSpec."""
    size: int = 20                 # total real entries (sentinel not counted)
    include_truth: bool = True     # is the spoken drug present at all?
    confusable_fraction: float = 0.5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("catalog size must be >= 1")
        if not 0.0 <= self.confusable_fraction <= 1.0:
            raise ValueError("confusable_fraction must be in [0, 1]")


def _names(matcher: DrugMatcher) -> list[str]:
    names = getattr(matcher, "_name_list", None)
    if names is None:
        names = [e.name for e in matcher.entries]
        matcher._name_list = names
    return names


def oracle_catalog(
    reference_text: str,
    spec: CatalogSpec,
    *,
    matcher: DrugMatcher | None = None,
    index: ConfusableIndex | None = None,
) -> tuple[list[str], list[str]]:
    """Build a catalog around the drugs actually spoken.

    Returns (catalog, truth) where `truth` is the subset of `catalog` that the
    reference actually contains.  `truth` is what the bias loss supervises and
    what the over-correction metric treats as "legitimate to output."
    """
    matcher = matcher or DrugMatcher(default_lexicon())
    index = index or ConfusableIndex(matcher.entries)
    rng = random.Random(spec.seed)

    spoken = list(dict.fromkeys(matcher.names_in(reference_text)))
    truth = spoken if spec.include_truth else []

    catalog = list(truth)
    # When building a NEGATIVE catalog, the spoken drugs must be excluded from
    # the distractor pools too, not just left out of `truth`. Both pools draw
    # from the whole lexicon, so without this the correct answer wanders back
    # in as a "distractor" and the catalog is not negative at all -- which
    # silently destroys the p_negative ablation and the absent-drug subset of
    # experiment E3.
    banned = set(catalog) if spec.include_truth else set(spoken)
    n_conf = int(round((spec.size - len(catalog)) * spec.confusable_fraction))

    pool_conf: list[str] = []
    for s in (spoken or [rng.choice(matcher.entries).name]):
        pool_conf += index.confusable(s, spec.size)
    pool_conf = [p for p in dict.fromkeys(pool_conf)
                 if p not in catalog and p not in banned]
    rng.shuffle(pool_conf)
    catalog += pool_conf[:n_conf]

    # Random fill. Sample from the lexicon instead of shuffling all of it: the
    # RxNorm list has 7.5k names and this runs once per training example.
    need = max(0, spec.size - len(catalog))
    if need:
        names = _names(matcher)
        excl = set(catalog) | banned
        draw = rng.sample(names, min(len(names), need + len(excl)))
        catalog += [n for n in draw if n not in excl][:need]

    catalog = catalog[:spec.size]
    rng.shuffle(catalog)                      # position must not encode the answer
    return catalog, [t for t in truth if t in catalog]


def simulated_record(
    reference_text: str,
    *,
    encounter_date: _dt.date,
    n_history: int = 6,
    n_stopped: int = 4,
    matcher: DrugMatcher | None = None,
    index: ConfusableIndex | None = None,
    seed: int = 0,
    patient_id: str = "sim",
) -> PatientRecord:
    """A synthetic patient whose record plausibly explains this encounter.

    Spoken drugs become active prescriptions dated before the encounter;
    confusable and random drugs fill in history and stopped entries.  Feed the
    result to `fhir.staleness_variant` to get the E3 conditions.

    This is a simulation and the paper must say so.  Its purpose is to let the
    staleness curve be measured at all, since no public dialogue corpus ships
    paired records.
    """
    matcher = matcher or DrugMatcher(default_lexicon())
    index = index or ConfusableIndex(matcher.entries)
    rng = random.Random(seed)

    spoken = list(dict.fromkeys(matcher.names_in(reference_text)))
    meds: list[MedEntry] = []

    for name in spoken:
        days = rng.randint(30, 900)
        meds.append(MedEntry(name=name, status="active",
                             authored_on=encounter_date - _dt.timedelta(days=days)))

    pool = []
    for s in (spoken or [rng.choice(matcher.entries).name]):
        pool += index.confusable(s, 12)
    pool += [e.name for e in matcher.entries]
    pool = [p for p in dict.fromkeys(pool) if p not in spoken]
    rng.shuffle(pool)

    for name in pool[:n_history]:
        meds.append(MedEntry(name=name, status="active",
                             authored_on=encounter_date - _dt.timedelta(days=rng.randint(60, 1500))))
    for name in pool[n_history:n_history + n_stopped]:
        meds.append(MedEntry(name=name, status="stopped",
                             authored_on=encounter_date - _dt.timedelta(days=rng.randint(400, 2500))))

    return PatientRecord(patient_id=patient_id, medications=meds,
                         allergies=[], conditions=[])


def targets_for(catalog: Sequence[str], reference_text: str,
                matcher: DrugMatcher | None = None) -> list[int]:
    """Binary supervision vector over `catalog`: 1 where the reference says it.

    Index alignment with `catalog` is a hard requirement -- the bias loss
    indexes straight into this.  Build both in the same place and never sort
    one of them afterwards.
    """
    matcher = matcher or DrugMatcher(default_lexicon())
    spoken = set(matcher.names_in(reference_text))
    return [1 if c in spoken else 0 for c in catalog]
