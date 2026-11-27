"""Merge external-corpus fragments into a versioned manifest + splits pair.

    python -m sunoasr.data.extend --tag holdout_primock57 --name ext

reads
    data/processed/manifest.jsonl                 (Fareez + PriMock57)
    data/processed/splits_<tag>.json              (the committed base split)
    data/interim/external/*.jsonl                 (or --corpora a b c)
writes
    data/processed/manifest_<name>.jsonl
    data/processed/splits_<tag>_<name>.json       (commit this)
    data/processed/splits_<tag>_<name>.meta.json  (hours per corpus, inputs)

External encounters go to TRAIN only. val and test are copied unchanged from
the base split, so a model trained on `<tag>_<name>` is evaluated on exactly
the same utterances as one trained on `<tag>` -- the comparison "did the
extra data help?" is then paired and valid. Validation stays in-domain
(conversational), so checkpoint selection still tracks the target domain.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .segment import Utt, read_manifest

PROCESSED = Path("data/processed")
FRAGMENTS = Path("data/interim/external")


def extend_splits(base_splits: dict[str, list[str]], ext_utts: list[Utt]
                  ) -> dict[str, list[str]]:
    base_ids = {e for v in base_splits.values() for e in v}
    ext_ids = sorted({u.encounter_id for u in ext_utts})
    clash = base_ids.intersection(ext_ids)
    if clash:
        raise ValueError(f"external encounter ids collide with base ids: {sorted(clash)[:3]}")
    out = {k: list(v) for k, v in base_splits.items()}
    out["train"] = list(base_splits["train"]) + ext_ids
    return out


def build_extended(base_manifest: Path, base_splits: Path, fragments: list[Path],
                   out_manifest: Path, out_splits: Path) -> dict:
    base = read_manifest(base_manifest)
    ext: list[Utt] = []
    for f in fragments:
        ext += read_manifest(f)
    uids = [u.uid for u in base] + [u.uid for u in ext]
    if len(uids) != len(set(uids)):
        raise ValueError("duplicate uids between base manifest and fragments")
    long = [u.uid for u in ext if u.duration > 30.0]
    if long:
        raise ValueError(f"{len(long)} external clips exceed 30 s, e.g. {long[0]}")

    splits = extend_splits(json.loads(base_splits.read_text()), ext)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as fh:
        for u in base + ext:
            fh.write(json.dumps(asdict(u)) + "\n")
    out_splits.write_text(json.dumps(splits, indent=1) + "\n")

    hours = defaultdict(float)
    train = set(splits["train"])
    for u in base + ext:
        if u.encounter_id in train:
            hours[u.corpus] += u.duration / 3600
    meta = {"base_manifest": str(base_manifest), "base_splits": str(base_splits),
            "fragments": [str(f) for f in fragments],
            "train_hours_by_corpus": {k: round(v, 2) for k, v in sorted(hours.items())},
            "n_external_utts": len(ext)}
    out_splits.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="base split tag, e.g. holdout_primock57")
    ap.add_argument("--name", default="ext", help="data version name")
    ap.add_argument("--corpora", nargs="*", default=None,
                    help="fragment names to include (default: every *.jsonl)")
    ap.add_argument("--base-manifest", type=Path, default=PROCESSED / "manifest.jsonl")
    a = ap.parse_args()

    if a.corpora:
        frags = [FRAGMENTS / f"{c}.jsonl" for c in a.corpora]
    else:
        frags = sorted(FRAGMENTS.glob("*.jsonl"))
    missing = [f for f in frags if not f.exists()]
    if missing or not frags:
        raise SystemExit(f"no fragments / missing: {missing or FRAGMENTS}")
    meta = build_extended(a.base_manifest, PROCESSED / f"splits_{a.tag}.json", frags,
                          PROCESSED / f"manifest_{a.name}.jsonl",
                          PROCESSED / f"splits_{a.tag}_{a.name}.json")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
