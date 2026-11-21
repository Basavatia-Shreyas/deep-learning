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

PriMock57 is held out whole, as out-of-domain test
--------------------------------------------------
Different country, different clinicians, different recording setup from
Fareez. Keeping it entirely unseen is what lets you make a generalization
claim instead of an in-domain one.

THE OVERLAP TO WATCH
--------------------
If you use the Ellis et al. clinician-labelled severity judge set, note that
it is built from 21 PriMock57 consultations. Using it to score a system while
also holding PriMock57 out as unseen test data is double-dipping: the judge's
labels were derived from those recordings. Either exclude those 21 encounters
from the test set (`--exclude-file`) or report the overlap explicitly in the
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


def make_splits(
    utts: list[Utt],
    *,
    val_fraction: float = 0.15,
    ood_corpora: tuple[str, ...] = ("primock57",),
    exclude_encounters: tuple[str, ...] = (),
    seed: int = 0,
) -> dict[str, list[str]]:
    """Return {'train': [...], 'val': [...], 'test_ood': [...]} of encounter ids.

    In-domain corpora are split train/val by a stable hash of the encounter id.
    `ood_corpora` are held out entirely as test. No encounter appears twice.
    """
    excluded = set(exclude_encounters)
    encounters: dict[str, str] = {}
    for u in utts:
        if u.encounter_id not in excluded:
            encounters[u.encounter_id] = u.corpus

    splits: dict[str, list[str]] = {"train": [], "val": [], "test_ood": []}
    for enc, corpus in sorted(encounters.items()):
        if corpus in ood_corpora:
            splits["test_ood"].append(enc)
        else:
            r = _stable_hash(f"{seed}:{enc}")
            splits["val" if r < val_fraction else "train"].append(enc)

    overlap = (set(splits["train"]) & set(splits["val"])) | \
              (set(splits["train"]) & set(splits["test_ood"])) | \
              (set(splits["val"]) & set(splits["test_ood"]))
    assert not overlap, f"encounters in more than one split: {sorted(overlap)[:5]}"
    return splits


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
    ap.add_argument("--out", type=Path, default=Path("data/processed/splits.json"))
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--ood", nargs="*", default=["primock57"])
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help="newline-separated encounter ids to drop entirely "
                         "(e.g. the 21 PriMock57 consultations in the Ellis judge set)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    utts = read_manifest(a.manifest)
    excl = tuple(
        l.strip() for l in a.exclude_file.read_text().splitlines() if l.strip()
    ) if a.exclude_file else ()

    splits = make_splits(utts, val_fraction=a.val_fraction,
                         ood_corpora=tuple(a.ood), exclude_encounters=excl,
                         seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(splits, indent=2))
    print(json.dumps(describe(apply_splits(utts, splits)), indent=2))
    print(f"\nwrote {a.out}  -- COMMIT THIS FILE. Results from a different "
          "split are not comparable.")


if __name__ == "__main__":
    main()
