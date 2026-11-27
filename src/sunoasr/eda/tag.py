"""Tag medical terms with scispaCy + its UMLS linker. Runs in the `med-eda` env.

    conda run -n med-eda python -m sunoasr.eda.tag \\
        --in data/interim/eda/texts_base.jsonl --out data/interim/eda/tags_base.jsonl

Input: JSON lines {"uid": ..., "text": ...}. Output: one line per input with
{"uid", "spans": [{"start", "end", "text", "cui", "name", "tuis", "category",
"score"}]}. Resumable: uids already in --out are skipped.

Why scispaCy: its UMLS linker ships a knowledge base of ~3M concepts built
from the licence-free part of UMLS, so every mention gets a concept id and a
semantic type (drug / disease / symptom / body part / procedure ...) without
a UMLS licence. `categories.TUI_CATEGORY` maps semantic types to our
categories; mentions that map to nothing are dropped.

The KB (~1 GB) downloads on first use into $SCISPACY_CACHE -- the notebook
points that at ~/scratch so it does not fill the home quota. Expect ~6-8 GB
RAM for the linker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .categories import STOP_MENTIONS, category_for


def build_nlp(model: str = "en_core_sci_md", threshold: float = 0.85):
    import spacy
    from scispacy.linking import EntityLinker  # noqa: F401  registers the factory

    nlp = spacy.load(model, exclude=["parser"])
    nlp.add_pipe("scispacy_linker", config={
        "resolve_abbreviations": False, "linker_name": "umls",
        "threshold": threshold, "max_entities_per_mention": 1})
    return nlp


def spans_for(doc, linker) -> list[dict]:
    out = []
    for ent in doc.ents:
        t = ent.text.strip()
        if len(t) < 3 or t.lower() in STOP_MENTIONS:
            continue
        if not ent._.kb_ents:
            continue
        cui, score = ent._.kb_ents[0]
        concept = linker.kb.cui_to_entity[cui]
        cat = category_for(concept.types)
        if cat is None:
            continue
        out.append({"start": ent.start_char, "end": ent.end_char, "text": t,
                    "cui": cui, "name": concept.canonical_name,
                    "tuis": list(concept.types), "category": cat,
                    "score": round(float(score), 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="en_core_sci_md")
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="linker similarity cutoff; raise to trade recall for precision")
    ap.add_argument("--batch-size", type=int, default=512)
    a = ap.parse_args()

    os.environ.setdefault("SCISPACY_CACHE", str(Path("~/scratch/scispacy").expanduser()))
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["uid"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["uid"] not in done]
    print(f"{len(rows)} texts, {len(done)} already tagged, {len(todo)} to go", flush=True)
    if not todo:
        return

    t0 = time.time()
    nlp = build_nlp(a.model, a.threshold)
    linker = nlp.get_pipe("scispacy_linker")
    print(f"pipeline loaded in {time.time() - t0:.0f}s", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fh:
        texts = (r["text"] for r in todo)
        for i, (r, doc) in enumerate(zip(todo, nlp.pipe(texts, batch_size=a.batch_size)), 1):
            fh.write(json.dumps({"uid": r["uid"], "spans": spans_for(doc, linker)}) + "\n")
            if i % 5000 == 0:
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)}  ({rate:.0f}/s, "
                      f"~{(len(todo) - i) / rate / 60:.1f} min left)", flush=True)
    print(f"done -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
