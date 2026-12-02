"""Drug lexicon loading and surface-form matching."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

from ..normalize import normalize_for_scoring

SEED_LEXICON = Path(__file__).resolve().parents[3] / "data" / "lexicons" / "drugs_seed.txt"
RXNORM_LEXICON = SEED_LEXICON.with_name("rxnorm_prescribable.tsv")
# Default: the RxNorm prescribable list (7.5k names, built by notebook 01 /
# sunoasr.eda.vocab, includes the seed list) when present, else the seed list.
# SUNOASR_LEXICON overrides it for every consumer (scoring, catalogs, Stage 2).
# Keep it the same across arms of one comparison: the medication metric
# depends on it. Results scored before 2026-11-29 used the seed list.
DEFAULT_LEXICON = Path(os.environ.get("SUNOASR_LEXICON")
                       or (RXNORM_LEXICON if RXNORM_LEXICON.exists() else SEED_LEXICON))


@dataclass(frozen=True)
class DrugEntry:
    """One lexicon entry. Despite the name it can be any medical term: the
    optional `category` and `group` columns let the same matcher, confusable
    index and sampler serve a multi-category term lexicon
    (`sunoasr.catalog.terms`). Three-column drug lexicons load exactly as
    before (category "medication", no alias group).
    """
    name: str            # Level-1 normalized
    rxcui: str | None    # concept id (RxCUI for drugs, UMLS CUI for terms)
    drug_class: str | None
    category: str = "medication"
    group: str | None = None   # alias group: entries sharing it name the same concept

    @property
    def n_words(self) -> int:
        return len(self.name.split())


def load_lexicon(path: str | Path = DEFAULT_LEXICON) -> list[DrugEntry]:
    """Load a TSV drug lexicon. Comment lines start with '#'.

    To swap in real RxNorm: take RXNCONSO.RRF, keep rows with SAB=RXNORM and
    TTY in {IN, BN, PIN} (ingredient, brand, precise ingredient), and write
    name/rxcui/class columns here.  ~30k entries; the matcher below handles it.
    """
    entries: list[DrugEntry] = []
    seen: set[str] = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            parts = raw.split("\t")
            name = normalize_for_scoring(parts[0])
            if not name or name in seen:
                continue
            seen.add(name)
            col = lambda k: parts[k].strip() if len(parts) > k and parts[k].strip() else None
            entries.append(DrugEntry(
                name=name, rxcui=col(1), drug_class=col(2),
                category=col(3) or "medication", group=col(4),
            ))
    if not entries:
        raise ValueError(f"lexicon at {path} produced no entries")
    return entries


@lru_cache(maxsize=4)
def _cached(path: str) -> tuple[DrugEntry, ...]:
    return tuple(load_lexicon(path))


def default_lexicon() -> list[DrugEntry]:
    return list(_cached(str(DEFAULT_LEXICON)))


class DrugMatcher:
    """Longest-match-wins multi-word gazetteer over normalized token streams.

    Why not regex alternation: multi-word names must beat their own prefixes
    ('insulin glargine' before 'insulin'), and a token-level trie makes that
    ordering explicit instead of depending on alternation order.
    """

    def __init__(self, entries: Iterable[DrugEntry]):
        self.entries = list(entries)
        self.by_name = {e.name: e for e in self.entries}
        self._first: dict[str, list[DrugEntry]] = {}
        for e in self.entries:
            self._first.setdefault(e.name.split()[0], []).append(e)
        for k in self._first:
            self._first[k].sort(key=lambda e: -e.n_words)
        self.max_len = max(e.n_words for e in self.entries)

    def find(self, tokens: list[str]) -> list[tuple[int, int, DrugEntry]]:
        """Return non-overlapping (start, end, entry) spans, left to right."""
        spans: list[tuple[int, int, DrugEntry]] = []
        i, n = 0, len(tokens)
        while i < n:
            hit = None
            for e in self._first.get(tokens[i], ()):
                k = e.n_words
                if tokens[i:i + k] == e.name.split():
                    hit = (i, i + k, e)
                    break
            if hit:
                spans.append(hit)
                i = hit[1]
            else:
                i += 1
        return spans

    def names_in(self, text: str) -> list[str]:
        """Normalized drug names mentioned in `text` (already Level-1 or raw)."""
        toks = normalize_for_scoring(text).split()
        return [e.name for _, _, e in self.find(toks)]

    def phrases(self) -> list[str]:
        """Every multi-word name -- feed this to `normalize.atomize`."""
        return [e.name for e in self.entries if e.n_words > 1]


def oversample_weights(texts: Iterable[str], matcher: DrugMatcher,
                       factor: float) -> list[float]:
    """Per-utterance sampling weights: `factor` if it mentions a drug, else 1.

    Under 1% of conversational utterances name a drug, so with uniform
    sampling the adapter's bias loss sees ~130 positive clips per epoch and
    learns mostly to abstain. Weighting those clips by `factor` (fed to a
    WeightedRandomSampler) raises that share without changing epoch length.
    """
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    return [factor if matcher.names_in(t) else 1.0 for t in texts]
