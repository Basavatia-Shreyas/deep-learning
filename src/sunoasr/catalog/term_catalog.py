"""Patient lists built from a multi-category term lexicon (`catalog.terms`).

The drug-only pipeline (`build.oracle_catalog`, `build.simulated_record`,
`sampler.CatalogSampler`) is untouched. This module is its counterpart for
lists that mix medications, conditions, procedures and tests, the way a
MyChart / Apple Health record or a typed list does:

    TermIndex             per-category lookalike index + alias groups
    term_catalog          oracle list around the terms actually spoken
    TermCatalogSampler    training-time sampler (same interface as
                          CatalogSampler, returns a SampledCatalog)
    term_record           simulated record with entries of every category
    build_term_catalog    decode-time entry point (oracle / simulated)

Differences from the drug-only versions, and why:

* Distractors are drawn from the SAME category as the term they imitate
  ("hypertension" gets "hypotension", not "hydralazine"), and random filler
  is drawn by category weight so a list looks like a record, not 90% drugs
  because RxNorm is the largest category.
* Negatives drop each spoken term independently with probability
  `p_negative`. With several record terms per clip ("diabetes ... metformin")
  that produces the realistic partial case -- some of what is said is on the
  record, some is not -- as well as full negatives. For a clip with one term
  it is exactly the drug-only behaviour.
* Aliases: a record names a concept one way ("atorvastatin", "essential
  hypertension") and the patient often says another ("Lipitor", "high blood
  pressure"). With `aliases=True` every list entry brings up to `max_aliases`
  other names from its alias group. Simulated records store a RANDOM name of
  each spoken concept's group, so turning aliases off (`--no-aliases`) at
  decode time measures what alias expansion is worth.
"""

from __future__ import annotations

import datetime as _dt
import random
import zlib
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .build import ConfusableIndex
from .fhir import MedEntry, PatientRecord, staleness_variant
from .lexicon import DrugEntry, DrugMatcher
from .sampler import SampledCatalog

DEFAULT_CATEGORY_WEIGHTS = {"medication": 0.45, "condition": 0.35,
                            "procedure": 0.10, "test": 0.10,
                            "symptom": 0.15, "substance": 0.05,
                            "anatomy": 0.05, "device": 0.05}

# Entries per category in a simulated record, besides the spoken ones:
# (active, inactive). Inactive = stopped drug / resolved condition / old test.
RECORD_QUOTAS = {"medication": (6, 4), "condition": (4, 2), "procedure": (2, 0),
                 "test": (2, 1), "symptom": (2, 1), "substance": (1, 0),
                 "anatomy": (0, 0), "device": (1, 0)}


def parse_categories(s: str | Sequence[str] | None) -> tuple[str, ...]:
    if s is None:
        from .terms import RECORD_CATEGORIES
        return RECORD_CATEGORIES
    if isinstance(s, str):
        s = [c for c in s.replace(" ", "").split(",") if c]
    return tuple(s)


class TermIndex:
    """Lookalikes within a category, alias groups, and category-weighted filler.

    Only entries whose category is in `categories` are used: those are the
    things a list can contain. Build it once and share it (DataLoader workers
    inherit it by fork).
    """

    def __init__(self, entries: Iterable[DrugEntry], categories: Sequence[str],
                 top_k: int = 25):
        self.categories = tuple(categories)
        self.entries = [e for e in entries if e.category in self.categories]
        if not self.entries:
            raise ValueError(f"no lexicon entries in categories {self.categories}")
        self.category_of = {e.name: e.category for e in self.entries}
        self.by_category: dict[str, list[str]] = {}
        for e in self.entries:
            self.by_category.setdefault(e.category, []).append(e.name)
        self._conf = {c: ConfusableIndex([e for e in self.entries if e.category == c],
                                         top_k=top_k)
                      for c in self.by_category}
        self._group = {e.name: e.group for e in self.entries if e.group}
        self._members: dict[str, list[str]] = {}
        for n, g in self._group.items():
            self._members.setdefault(g, []).append(n)
        for g in self._members:
            self._members[g].sort()

    def matcher(self) -> DrugMatcher:
        """A matcher over the list-able entries only (what targets are made of)."""
        return DrugMatcher(self.entries)

    def confusable(self, name: str, k: int) -> list[str]:
        cat = self.category_of.get(name)
        return self._conf[cat].confusable(name, k) if cat else []

    def aliases(self, name: str) -> list[str]:
        g = self._group.get(name)
        return [n for n in self._members.get(g, []) if n != name] if g else []

    def random_fill(self, rng: random.Random, k: int, exclude: set[str],
                    weights: dict[str, float] | None = None) -> list[str]:
        weights = weights or DEFAULT_CATEGORY_WEIGHTS
        cats = [c for c in self.by_category if weights.get(c, 0) > 0] or list(self.by_category)
        w = [weights.get(c, 1.0) for c in cats]
        out: list[str] = []
        seen = set(exclude)
        tries = 0
        while len(out) < k and tries < 20 * k + 50:
            tries += 1
            pool = self.by_category[rng.choices(cats, weights=w, k=1)[0]]
            n = pool[rng.randrange(len(pool))]
            if n not in seen:
                seen.add(n)
                out.append(n)
        return out


def _spoken(text: str, matcher: DrugMatcher, index: TermIndex) -> list[str]:
    return [n for n in dict.fromkeys(matcher.names_in(text)) if n in index.category_of]


def _expand_aliases(entries: list[str], index: TermIndex, banned: set[str],
                    max_aliases: int, cap: int) -> list[str]:
    """Entries first (so truncation never drops them), then their aliases."""
    out = list(dict.fromkeys(entries))
    seen = set(out)
    for e in entries:
        for a in index.aliases(e)[:max_aliases]:
            if a not in seen and a not in banned:
                seen.add(a)
                out.append(a)
    return out[:cap]


def term_catalog(
    reference_text: str,
    *,
    size: int,
    rng: random.Random,
    matcher: DrugMatcher,
    index: TermIndex,
    p_drop: float = 0.0,
    absent: bool = False,
    confusable_fraction: float = 0.5,
    aliases: bool = True,
    max_aliases: int = 2,
    weights: dict[str, float] | None = None,
) -> tuple[list[str], list[str]]:
    """List around the terms actually spoken. Returns (catalog, truth).

    `absent=True` removes every spoken term AND its aliases (the over-
    correction test set). `p_drop` removes each spoken term independently
    (training negatives).
    """
    spoken = _spoken(reference_text, matcher, index)
    truth = [] if absent else [s for s in spoken if rng.random() >= p_drop]
    banned = set(spoken) - set(truth)
    for b in list(banned):                 # a dropped concept must not return as an alias
        banned.update(index.aliases(b))
    banned -= set(truth)

    catalog = (_expand_aliases(truth, index, banned, max_aliases, size)
               if aliases else list(truth))
    n_conf = int(round(max(0, size - len(catalog)) * confusable_fraction))
    pool: list[str] = []
    for s in spoken:                        # lookalikes of dropped terms are the hard negatives
        pool += index.confusable(s, size)
    pool = [p for p in dict.fromkeys(pool) if p not in catalog and p not in banned]
    rng.shuffle(pool)
    catalog += pool[:n_conf]
    need = max(0, size - len(catalog))
    if need:
        catalog += index.random_fill(rng, need, set(catalog) | banned, weights)
    catalog = catalog[:size]
    rng.shuffle(catalog)                    # position must not encode the answer
    spoken_set = set(spoken)
    return catalog, [c for c in catalog if c in spoken_set]


@dataclass
class TermSamplerConfig:
    p_negative: float = 0.3
    size_choices: tuple[int, ...] = (5, 10, 20, 40, 60, 100)
    size_weights: tuple[float, ...] = (0.10, 0.20, 0.25, 0.20, 0.15, 0.10)
    confusable_fraction: float = 0.5
    aliases: bool = True
    max_aliases: int = 2
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CATEGORY_WEIGHTS))
    seed: int = 0


class TermCatalogSampler:
    """Drop-in for `CatalogSampler` (same `sample` signature and return type)."""

    def __init__(self, config: TermSamplerConfig, matcher: DrugMatcher, index: TermIndex):
        self.cfg = config
        self.matcher = matcher
        self.index = index

    def _rng(self, epoch: int, idx: int) -> random.Random:
        return random.Random((self.cfg.seed * 1_000_003 + epoch * 7919 + idx) & 0xFFFFFFFF)

    def sample(self, reference_text: str, *, epoch: int = 0, idx: int = 0) -> SampledCatalog:
        rng = self._rng(epoch, idx)
        size = rng.choices(self.cfg.size_choices, weights=self.cfg.size_weights, k=1)[0]
        entries, truth = term_catalog(
            reference_text, size=size, rng=rng, matcher=self.matcher, index=self.index,
            p_drop=self.cfg.p_negative, confusable_fraction=self.cfg.confusable_fraction,
            aliases=self.cfg.aliases, max_aliases=self.cfg.max_aliases,
            weights=self.cfg.weights)
        spoken = _spoken(reference_text, self.matcher, self.index)
        truth_set = set(truth)
        targets = [1 if e in truth_set else 0 for e in entries]
        if not entries:
            entries = self.index.random_fill(rng, 1, set(spoken))
            targets = [0]
        return SampledCatalog(entries=entries, targets=targets,
                              sentinel_target=0 if any(targets) else 1,
                              is_negative=not any(targets), spoken=spoken)


def term_record(
    reference_text: str,
    *,
    encounter_date: _dt.date,
    matcher: DrugMatcher,
    index: TermIndex,
    seed: int = 0,
    patient_id: str = "sim",
    quotas: dict[str, tuple[int, int]] | None = None,
) -> PatientRecord:
    """A simulated record with entries of every list category.

    Every entry is stored as a dated `MedEntry` (its `source` field holds the
    category), so `fhir.staleness_variant` applies unchanged: 'stale' misses
    what was added in the last year, 'all_history' adds stopped drugs and
    resolved conditions, 'dropped' removes one active entry. A spoken concept
    is recorded under a random name from its alias group -- the record says
    "atorvastatin" while the patient says "Lipitor" -- which is what alias
    expansion at list-building time has to undo.
    """
    rng = random.Random(seed)
    quotas = quotas or RECORD_QUOTAS
    spoken = _spoken(reference_text, matcher, index)
    entries: list[MedEntry] = []
    used: set[str] = set()

    def add(name: str, status: str, lo: int, hi: int) -> None:
        used.add(name)
        entries.append(MedEntry(name=name, status=status,
                                authored_on=encounter_date - _dt.timedelta(days=rng.randint(lo, hi)),
                                source=index.category_of.get(name, "unknown")))

    for s in spoken:
        names = [s] + index.aliases(s)
        add(rng.choice(names), "active", 30, 900)
        used.update(names)

    for cat in index.by_category:
        n_act, n_inact = quotas.get(cat, (0, 0))
        if n_act + n_inact == 0:
            continue
        pool: list[str] = []
        for s in spoken:
            if index.category_of.get(s) == cat:
                pool += index.confusable(s, 12)
        pool = [p for p in dict.fromkeys(pool) if p not in used]
        rng.shuffle(pool)
        need = max(0, n_act + n_inact - len(pool))
        cat_pool = index.by_category[cat]
        for _ in range(20 * need + 20):
            if need <= 0:
                break
            n = cat_pool[rng.randrange(len(cat_pool))]
            if n not in used and n not in pool:
                pool.append(n)
                need -= 1
        for n in pool[:n_act]:
            add(n, "active", 60, 1500)
        for n in pool[n_act:n_act + n_inact]:
            add(n, "stopped", 400, 2500)

    return PatientRecord(patient_id=patient_id, medications=entries)


_RECORD_CACHE: dict[tuple, list[str]] = {}


def build_term_catalog(utt, args, matcher: DrugMatcher, index: TermIndex, rng_seed: int,
                       encounter_text: dict[str, str] | None = None) -> list[str]:
    """Decode-time list for one utterance (mirrors `eval.decode.build_catalog`)."""
    aliases = not getattr(args, "no_aliases", False)
    if args.catalog_source == "none":
        return []
    if args.catalog_source == "oracle":
        cat, _ = term_catalog(utt.text, size=args.catalog_size, rng=random.Random(rng_seed),
                              matcher=matcher, index=index, absent=args.absent_drug,
                              confusable_fraction=args.confusable_fraction, aliases=aliases)
        return cat
    enc_date = _dt.date.fromisoformat(args.visit_date)

    def _catalog(text: str, seed: int, pid: str) -> list[str]:
        rec = term_record(text, encounter_date=enc_date, matcher=matcher, index=index,
                          seed=seed, patient_id=pid)
        base = staleness_variant(rec, mode=args.staleness, encounter_date=enc_date,
                                 rng=random.Random(seed), max_entries=args.catalog_size)
        return (_expand_aliases(base, index, set(), 2, args.catalog_size)
                if aliases else base)

    if args.record_scope == "encounter":
        key = (utt.encounter_id, args.staleness, aliases)
        if key not in _RECORD_CACHE:
            seed = args.seed * 10_000 + zlib.crc32(utt.encounter_id.encode())
            text = (encounter_text or {}).get(utt.encounter_id, utt.text)
            _RECORD_CACHE[key] = _catalog(text, seed, utt.encounter_id)
        return list(_RECORD_CACHE[key])
    return _catalog(utt.text, rng_seed, utt.encounter_id)
