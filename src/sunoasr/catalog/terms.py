"""Multi-category medical term lexicon: medications + conditions + procedures + ...

The drug-only experiments use RxNorm (`data/lexicons/rxnorm_prescribable.tsv`),
which contains medications ONLY: generic ingredients and brand names. A record
also lists the patient's conditions, procedures and tests, and a visit is full
of lay terms ("blood thinner", "high blood pressure"). This module builds one
lexicon covering all of them, in the same TSV format the drug lexicon uses
plus two columns, so the existing matcher / confusable index / sampler code
works on it unchanged:

    name    id    class    category    group

    name      Level-1 normalized surface form ("high blood pressure")
    id        RxCUI for RxNorm drugs, UMLS CUI for tagged terms
    class     drug class for RxNorm drugs (used for same-class distractors),
              empty otherwise
    category  medication | condition | symptom | procedure | test | ...
              (the scheme in `sunoasr.eda.categories`)
    group     alias group. Entries sharing a group name the same concept:
              "rx:atorvastatin" for atorvastatin and lipitor, "cui:C0020538"
              for hypertension and high blood pressure. Used to put a
              patient's other names for a record entry into their list.

Where the non-drug terms come from
----------------------------------
Notebook 01 already tagged every transcript with scispaCy + its UMLS linker
(`data/interim/eda/tags_{base,ext}.jsonl`). Every tagged surface form becomes
a candidate, and three filters keep the ones that work as context-free
strings, which is how the matcher, the sampler and the scorer all use them:

1. score >= `min_score` (the linker's confidence) and not a stop word;
2. tagged at least `min_tagged` times (drops one-off linker noise);
3. tag PRECISION >= `min_precision`: of all the places the string occurs in
   the corpus, the fraction where scispaCy tagged it. "cold" or "back" occur
   constantly but are only sometimes medical; a string matcher would treat
   every occurrence as a term, so they are dropped. "hypertension" is tagged
   wherever it occurs and is kept.

RxNorm entries always win: a drug keeps its RxNorm row and category.

Honest caveat for the write-up: the vocabulary is derived by running a tagger
over the corpus transcripts (all splits by default, so test-set terms are
scorable). That is the same thing the EDA's term-recall table does. It is a
vocabulary, not labels, and the adapter never sees test text, but say so.
Pass `allowed_uids` to restrict it to training transcripts instead.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from ..eda.categories import CATEGORIES, STOP_MENTIONS
from ..normalize import normalize_for_scoring
from .lexicon import RXNORM_LEXICON, DrugEntry, DrugMatcher, load_lexicon

LEX_DIR = RXNORM_LEXICON.parent
DEFAULT_OUT = LEX_DIR / "terms_v1.tsv"
BRAND_MAP = LEX_DIR / "rxnorm_brand_map.tsv"

# What a patient record (MyChart / Apple Health / typed list) actually lists.
# Symptoms, body parts and devices are scored but not put in the list by
# default: records rarely list them and they are everyday words Whisper
# already gets right, so biasing toward them mostly adds false picks.
RECORD_CATEGORIES = ("medication", "condition", "procedure", "test")

# Tagged as medical with high precision but meaningless as a record entry.
GENERIC_TERMS = {
    "tablet", "tablets", "pill", "pills", "drug", "drugs", "medicine",
    "medicines", "dose", "doses", "dosage", "cream", "injection", "injections",
    "treatment", "therapy", "prescription", "prescriptions", "capsule",
    "capsules", "symptom", "symptoms", "condition", "conditions", "disease",
    "diseases", "illness", "infection", "pain killer", "scan", "scans",
    "result", "results", "check", "appointment", "surgery", "operation",
}

_NUMERIC = re.compile(r"^[\d\s.,/%-]+$")


def load_brand_groups(path: Path = BRAND_MAP) -> dict[str, str]:
    """name -> alias group for RxNorm drugs: a brand and its ingredient(s)
    share "rx:<ingredients>" (multi-ingredient brands get the joined list)."""
    groups: dict[str, str] = {}
    if not Path(path).exists():
        return groups
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        brand, ing = line.split("\t", 1)
        ings = sorted(normalize_for_scoring(i) for i in ing.split(";") if i.strip())
        if not ings:
            continue
        key = "rx:" + "+".join(ings)
        groups[normalize_for_scoring(brand)] = key
        if len(ings) == 1:
            groups.setdefault(ings[0], key)
    return groups


def _read_texts(paths: Iterable[Path], allowed: set[str] | None) -> dict[str, str]:
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if allowed is None or r["uid"] in allowed:
                    out[r["uid"]] = r["text"]
    return out


def _keep_surface(term: str, max_words: int) -> bool:
    return (len(term) >= 3 and not _NUMERIC.match(term)
            and len(term.split()) <= max_words
            and term not in STOP_MENTIONS and term not in GENERIC_TERMS)


def build_term_lexicon(
    tag_files: Iterable[Path],
    text_files: Iterable[Path],
    *,
    out: Path = DEFAULT_OUT,
    drug_lexicon: Path = RXNORM_LEXICON,
    brand_map: Path = BRAND_MAP,
    categories: Iterable[str] = CATEGORIES,
    min_score: float = 0.85,
    min_tagged: int = 2,
    min_precision: float = 0.5,
    max_words: int = 4,
    allowed_uids: set[str] | None = None,
) -> dict:
    """Write the combined lexicon to `out` and return summary statistics."""
    categories = set(categories)
    drugs = load_lexicon(drug_lexicon)
    brand_groups = load_brand_groups(brand_map)
    drug_names = {d.name for d in drugs}

    texts = _read_texts(text_files, allowed_uids)

    tagged: Counter[str] = Counter()
    cat_votes: dict[str, Counter[str]] = defaultdict(Counter)
    cui_votes: dict[str, Counter[str]] = defaultdict(Counter)
    for p in tag_files:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["uid"] not in texts:
                continue
            for s in rec["spans"]:
                if s.get("score", 0) < min_score or s.get("category") not in categories:
                    continue
                term = normalize_for_scoring(s["text"])
                if not _keep_surface(term, max_words) or term in drug_names:
                    continue
                tagged[term] += 1
                cat_votes[term][s["category"]] += 1
                if s.get("cui"):
                    cui_votes[term][s["cui"]] += 1

    cands = [t for t, n in tagged.items() if n >= min_tagged]
    # Precision: how often the bare string occurs at all, matched the way
    # every consumer will match it (longest match wins, so "chest pain" does
    # not count as an occurrence of "pain").
    occ: Counter[str] = Counter()
    if cands:
        m = DrugMatcher([DrugEntry(t, None, None) for t in cands]
                        + [DrugEntry(d, None, None) for d in drug_names])
        cand_set = set(cands)
        for text in texts.values():
            for name in m.names_in(text):
                if name in cand_set:
                    occ[name] += 1

    kept, dropped_precision = {}, []
    for t in cands:
        prec = tagged[t] / max(occ[t], tagged[t])
        if prec < min_precision:
            dropped_precision.append((t, round(prec, 2), occ[t]))
            continue
        cat = cat_votes[t].most_common(1)[0][0]
        cui = cui_votes[t].most_common(1)[0][0] if cui_votes[t] else None
        kept[t] = (cui, cat, prec)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_by_cat: Counter[str] = Counter()
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# Multi-category medical term lexicon -- built by "
                 "sunoasr.catalog.terms.build_term_lexicon\n"
                 f"# RxNorm drugs ({len(drugs)}) + scispaCy-tagged terms "
                 f"(min_score={min_score}, min_tagged={min_tagged}, "
                 f"min_precision={min_precision})\n"
                 "# name\tid\tclass\tcategory\tgroup\n")
        for d in drugs:
            grp = brand_groups.get(d.name, f"rx:{d.name}")
            fh.write(f"{d.name}\t{d.rxcui or ''}\t{d.drug_class or ''}\tmedication\t{grp}\n")
            n_by_cat["medication (rxnorm)"] += 1
        for t in sorted(kept):
            cui, cat, _ = kept[t]
            grp = f"cui:{cui}" if cui else ""
            fh.write(f"{t}\t{cui or ''}\t\t{cat}\t{grp}\n")
            n_by_cat[cat] += 1

    groups: dict[str, list[str]] = defaultdict(list)
    for t, (cui, _, _) in kept.items():
        if cui:
            groups[cui].append(t)
    alias_examples = sorted((sorted(v) for v in groups.values() if len(v) > 1),
                            key=len, reverse=True)[:15]
    return {
        "out": str(out), "texts": len(texts), "tagged_surface_forms": len(tagged),
        "candidates": len(cands), "kept": len(kept),
        "dropped_low_precision": len(dropped_precision),
        "dropped_examples": sorted(dropped_precision, key=lambda x: -x[2])[:25],
        "entries_by_category": dict(n_by_cat),
        "alias_group_examples": alias_examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", type=Path, nargs="+", required=True)
    ap.add_argument("--texts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-score", type=float, default=0.85)
    ap.add_argument("--min-tagged", type=int, default=2)
    ap.add_argument("--min-precision", type=float, default=0.5)
    a = ap.parse_args()
    stats = build_term_lexicon(a.tags, a.texts, out=a.out, min_score=a.min_score,
                               min_tagged=a.min_tagged, min_precision=a.min_precision)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
