"""Training-time catalog sampling.

THE ONE PARAMETER THAT DECIDES WHETHER THIS WORKS
-------------------------------------------------
`p_negative` is the fraction of training catalogs that contain NO correct
entry.  If it is 0, every catalog the adapter ever sees during training
contains the right answer, so "copy something from the catalog" is always a
winning strategy and the model learns it.  At inference, on a stale or
incomplete record, it will confidently substitute a catalog drug for whatever
was actually said.  That failure is not a bug you can patch later -- it is
baked in by the training distribution.

A nonzero `p_negative` makes abstention representable and rewarded.  It is the
training-side counterpart of the no-match sentinel in `models.bias_encoder`:
the sentinel gives the attention somewhere harmless to put its mass, and
negative catalogs are the examples that teach it to go there.

Start at 0.3.  Report the ablation at 0.0 -- that row is the most convincing
single result in the paper, because it shows the over-correction rate blowing
up while the medication error rate barely moves.

Also sampled per-example
------------------------
`size`: catalogs vary from 5 to 100 entries across patients, so training on a
single fixed size produces a model that degrades off that size.  Sample it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from .build import CatalogSpec, ConfusableIndex, oracle_catalog, targets_for
from .lexicon import DrugMatcher, default_lexicon

SENTINEL = "<no_match>"


@dataclass
class SamplerConfig:
    p_negative: float = 0.3
    size_choices: tuple[int, ...] = (5, 10, 20, 40, 60, 100)
    size_weights: tuple[float, ...] = (0.15, 0.25, 0.25, 0.15, 0.10, 0.10)
    confusable_fraction: float = 0.5
    # Catalogs for utterances with no drug mentioned at all. These are the bulk
    # of a consultation and they are where over-correction actually happens, so
    # they must be present in training, not filtered out.
    keep_drugless_utterances: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.p_negative <= 1.0:
            raise ValueError("p_negative must be in [0, 1]")
        if len(self.size_choices) != len(self.size_weights):
            raise ValueError("size_choices and size_weights must be the same length")
        if self.p_negative == 0.0:
            import warnings
            warnings.warn(
                "p_negative=0.0: every training catalog will contain the correct "
                "answer. The adapter will learn to always copy from the catalog "
                "and will over-correct at inference. Use this only as a "
                "deliberate ablation.",
                RuntimeWarning, stacklevel=2)


@dataclass
class SampledCatalog:
    entries: list[str]            # real entries, sentinel NOT included
    targets: list[int]            # len == len(entries)
    sentinel_target: int          # 1 iff no real entry is correct
    is_negative: bool
    spoken: list[str]             # drugs the reference actually contains

    def with_sentinel(self) -> tuple[list[str], list[int]]:
        """Prepend the sentinel. Index 0 is the sentinel, forever.

        Both the bias encoder and the loss assume index 0. Do not re-sort.
        """
        return [SENTINEL] + self.entries, [self.sentinel_target] + self.targets


class CatalogSampler:
    """Stateful per-epoch catalog sampler.

    Deterministic given (seed, epoch, index) so a resumed run reproduces the
    same catalogs -- pass `epoch` and `index` from the DataLoader worker. Using
    a bare global RNG here makes runs irreproducible and the lambda sweep
    uninterpretable, because each lambda would see different catalogs.
    """

    def __init__(self, config: SamplerConfig | None = None,
                 matcher: DrugMatcher | None = None,
                 index: ConfusableIndex | None = None):
        self.cfg = config or SamplerConfig()
        self.matcher = matcher or DrugMatcher(default_lexicon())
        self.index = index or ConfusableIndex(self.matcher.entries)

    def _rng(self, epoch: int, idx: int) -> random.Random:
        return random.Random((self.cfg.seed * 1_000_003 + epoch * 7919 + idx) & 0xFFFFFFFF)

    def sample(self, reference_text: str, *, epoch: int = 0, idx: int = 0
               ) -> SampledCatalog:
        rng = self._rng(epoch, idx)
        spoken = list(dict.fromkeys(self.matcher.names_in(reference_text)))

        size = rng.choices(self.cfg.size_choices, weights=self.cfg.size_weights, k=1)[0]
        force_negative = rng.random() < self.cfg.p_negative

        # An utterance with no drug in it is ALREADY a negative example: the
        # catalog is populated but nothing in it is correct. Those are free
        # negatives and they are the majority of real speech.
        include_truth = bool(spoken) and not force_negative

        spec = CatalogSpec(size=size, include_truth=include_truth,
                           confusable_fraction=self.cfg.confusable_fraction,
                           seed=rng.randrange(1 << 30))
        entries, _ = oracle_catalog(reference_text, spec,
                                    matcher=self.matcher, index=self.index)
        targets = targets_for(entries, reference_text, self.matcher)

        # Belt and braces: when we meant to build a negative, assert we did.
        if force_negative and any(targets):
            keep = [i for i, t in enumerate(targets) if not t]
            entries = [entries[i] for i in keep]
            targets = [0] * len(entries)

        if not entries:                      # degenerate: size 1 and it got dropped
            filler = [e.name for e in self.matcher.entries if e.name not in spoken]
            entries = [rng.choice(filler)]
            targets = [0]

        return SampledCatalog(
            entries=entries,
            targets=targets,
            sentinel_target=0 if any(targets) else 1,
            is_negative=not any(targets),
            spoken=spoken,
        )


def summarize(sampler: CatalogSampler, references: Sequence[str],
              epoch: int = 0) -> dict[str, float]:
    """Audit a sampler before training. Run this; do not trust the config.

    Check that `frac_negative` is near your p_negative plus the drugless share,
    and that `mean_positives_when_positive` is >= 1. If `frac_negative` is 1.0
    your drug matcher is finding nothing -- a lexicon problem, not a sampler
    problem.
    """
    cats = [sampler.sample(r, epoch=epoch, idx=i) for i, r in enumerate(references)]
    n = max(1, len(cats))
    pos = [c for c in cats if not c.is_negative]
    return {
        "n": float(len(cats)),
        "frac_negative": sum(c.is_negative for c in cats) / n,
        "frac_drugless_reference": sum(not c.spoken for c in cats) / n,
        "mean_catalog_size": sum(len(c.entries) for c in cats) / n,
        "mean_positives_when_positive": (sum(sum(c.targets) for c in pos) / len(pos)
                                         if pos else 0.0),
    }
