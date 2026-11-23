"""Encounter-level splits. Read this before you split anything.

THE LEAK YOU WILL OTHERWISE SHIP
--------------------------------
Splitting utterances at random puts utterances from the SAME consultation in
train and test. Those utterances share speakers, microphone, room acoustics,
and the patient's drug list. A model that memorizes "this voice says
metoprolol" scores beautifully and has learned nothing transferable. The
published numbers from that split are wrong and the error is invisible --
the loss curves look perfect.

Split on `encounter_id`. Always.

Two schemes -- pick one per run, and keep the runs apart
--------------------------------------------------------
`mixed` (default): each corpus is split separately into train/val/test by
encounter, so the model trains on both recording setups, validation selects
checkpoints that work on both, and test results are reported per corpus.
PriMock57 is small (57 consultations), so it gets a larger test share
(50/15/35) than Fareez (70/15/15); at 15% its test set would be ~9 encounters.

`holdout`: one corpus (`--holdout`, default primock57) goes ENTIRELY to test
and is never seen in training or checkpoint selection. That is what licenses
an out-of-domain claim. The remaining corpora are still split
train/val/test with their usual fractions, so the same run also has an
in-domain test set to compare against.

Each scheme writes its own file (splits_mixed.json,
splits_holdout_primock57.json), and the Makefile keys checkpoints/ and
results/ on the same tag, so running the second scheme later never
overwrites the first.

Counts are exact, not thresholded: encounters are ordered by a stable hash
and the first n_test go to test, the next n_val to val. With 57 encounters a
per-encounter threshold would give anywhere from ~5 to ~14 test encounters.

THE OVERLAP TO WATCH
--------------------
If you use the Ellis et al. clinician-labelled severity judge set, note that
it is built from 21 PriMock57 consultations. Using it to score a system while
also training on PriMock57 is double-dipping: the judge's labels were derived
from those recordings. Either exclude those 21 encounters
entirely (`--exclude-file`) or report the overlap explicitly in the
paper. Pick one and write it down; do not leave it implicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .segment import Utt, read_manifest


def _stable_hash(s: str) -> float:
    """Deterministic [0, 1) hash. Stable across processes and Python versions.

    `hash()` is salted per process, so a split built with it changes every run
    and your "held-out" set silently reshuffles between the baseline and the
    fine-tune.
    """
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:16], 16) / float(1 << 64)


DEFAULT_FRACTIONS: dict[str, tuple[float, float]] = {
    # corpus: (val_fraction, test_fraction); the rest is train
    "fareez": (0.15, 0.15),
    "primock57": (0.15, 0.35),
}
SPLIT_NAMES = ("train", "val", "test")


def make_splits(
    utts: list[Utt],
    *,
    fractions: dict[str, tuple[float, float]] | None = None,
    default_fraction: tuple[float, float] = (0.15, 0.15),
    holdout: tuple[str, ...] = (),
    exclude_encounters: tuple[str, ...] = (),
    seed: int = 0,
) -> dict[str, list[str]]:
    """Return {'train': [...], 'val': [...], 'test': [...]} of encounter ids.

    Each corpus is split on its own, by encounter, with exact counts:
    n_test = round(test_frac * n), n_val = round(val_frac * n), rest train.
    Corpora in `holdout` go entirely to test. No encounter appears in two
    splits.
    """
    fractions = {**DEFAULT_FRACTIONS, **(fractions or {})}
    excluded = set(exclude_encounters)
    by_corpus: dict[str, set[str]] = {}
    for u in utts:
        if u.encounter_id not in excluded:
            by_corpus.setdefault(u.corpus, set()).add(u.encounter_id)

    unknown = set(holdout) - set(by_corpus)
    if unknown:
        raise ValueError(f"holdout corpus not in manifest: {sorted(unknown)}; "
                         f"have {sorted(by_corpus)}")
    if by_corpus and set(by_corpus) <= set(holdout):
        raise ValueError("every corpus is held out; nothing left to train on")

    splits: dict[str, list[str]] = {k: [] for k in SPLIT_NAMES}
    for corpus, encs in sorted(by_corpus.items()):
        if corpus in holdout:
            splits["test"] += sorted(encs)
            continue
        val_f, test_f = fractions.get(corpus, default_fraction)
        if val_f < 0 or test_f < 0 or val_f + test_f >= 1:
            raise ValueError(f"bad fractions for {corpus}: val={val_f} test={test_f}")
        order = sorted(encs, key=lambda e: (_stable_hash(f"{seed}:{e}"), e))
        n_test = round(test_f * len(order))
        n_val = round(val_f * len(order))
        splits["test"] += order[:n_test]
        splits["val"] += order[n_test:n_test + n_val]
        splits["train"] += order[n_test + n_val:]
    for k in splits:
        splits[k].sort()

    seen: set[str] = set()
    for k in SPLIT_NAMES:
        dup = seen & set(splits[k])
        assert not dup, f"encounters in more than one split: {sorted(dup)[:5]}"
        seen |= set(splits[k])
    return splits


def split_tag(scheme: str, holdout: str = "primock57") -> str:
    """Name used for the splits file and for checkpoint/result directories."""
    return f"holdout_{holdout}" if scheme == "holdout" else "mixed"


def apply_splits(utts: list[Utt], splits: dict[str, list[str]]) -> dict[str, list[Utt]]:
    where = {enc: name for name, encs in splits.items() for enc in encs}
    out: dict[str, list[Utt]] = {k: [] for k in splits}
    for u in utts:
        name = where.get(u.encounter_id)
        if name is not None:
            out[name].append(u)
    return out


def describe(by_split: dict[str, list[Utt]]) -> dict:
    d = {}
    for name, us in by_split.items():
        durs = [u.duration for u in us if u.duration > 0]
        d[name] = {
            "utterances": len(us),
            "encounters": len({u.encounter_id for u in us}),
            "hours": round(sum(durs) / 3600, 3) if durs else None,
            "corpora": dict(Counter(u.corpus for u in us)),
        }
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.jsonl"))
    ap.add_argument("--scheme", choices=["mixed", "holdout"], default="mixed",
                    help="mixed: every corpus in train/val/test. holdout: "
                         "--holdout corpus is test-only, never trained on")
    ap.add_argument("--holdout", default="primock57",
                    help="corpus held out entirely (with --scheme holdout)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: data/processed/splits_<tag>.json")
    ap.add_argument("--fraction", nargs=3, action="append", default=[],
                    metavar=("CORPUS", "VAL", "TEST"),
                    help="override per-corpus fractions, e.g. "
                         "--fraction primock57 0.15 0.35 (repeatable)")
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help="newline-separated encounter ids to drop entirely "
                         "(e.g. the 21 PriMock57 consultations in the Ellis judge set)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    utts = read_manifest(a.manifest)
    excl = tuple(
        l.strip() for l in a.exclude_file.read_text().splitlines() if l.strip()
    ) if a.exclude_file else ()

    fr = {c: (float(v), float(t)) for c, v, t in a.fraction}
    holdout = (a.holdout,) if a.scheme == "holdout" else ()
    tag = split_tag(a.scheme, a.holdout)
    out = a.out or Path(f"data/processed/splits_{tag}.json")
    splits = make_splits(utts, fractions=fr, holdout=holdout,
                         exclude_encounters=excl, seed=a.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2))
    print(f"scheme={a.scheme}" + (f" holdout={a.holdout}" if holdout else ""))
    print(json.dumps(describe(apply_splits(utts, splits)), indent=2))
    print(f"\nwrote {out}  -- COMMIT THIS FILE. Results from a different "
          "split are not comparable.")


if __name__ == "__main__":
    main()
