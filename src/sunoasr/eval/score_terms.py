"""Medical term error rate, overall and per category. No GPU, a minute per file.

    python -m sunoasr.eval.score_terms --manifest data/processed/manifest_ext.jsonl \\
        --lexicon data/lexicons/terms_v1.tsv --corpus primock57 --drop-fillers \\
        --hyps results/.../b1.jsonl results/.../adapter_fresh.jsonl \\
        --json-out results/.../terms_primock57.json

A companion to `eval.score`, not a replacement: `eval.score` stays the source
of WER and the RxNorm medication error rate for every main-table number.
This scorer answers a different question -- how many of the MEDICAL TERMS in
the reference (drugs, conditions, procedures, tests, symptoms, ...) come out
right -- and it works on any hypothesis file, so the drug-only adapter, the
baselines and the term-list adapter can all be compared on it.

Columns
    medical_term_er   every lexicon category pooled (the holistic number)
    record_term_er    only the categories a patient list contains
    <category>_er     per category ("medication" here = RxNorm + lay drug
                      terms such as "blood thinner", so it is NOT the same
                      number as eval.score's medication_er)
    over_correction_rate
                      on utterances whose reference contains no list entry,
                      the share whose output contains one anyway

Each error rate is (substitutions + deletions + inserted terms) / reference
terms, with multi-word terms scored as single tokens, exactly like
`eval.score` scores drug names.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ..catalog.lexicon import DrugMatcher, load_lexicon
from ..data.segment import read_manifest
from ..metrics import ErrorCounts, Scored, align, bootstrap_ci, combine
from ..normalize import ATOM_SEP, normalize_for_scoring
from .score import load_hyps

POOLED = "medical_term"
RECORD = "record_term"


def atomize_terms(text: str, matcher: DrugMatcher, *, drop_fillers: bool) -> list[str]:
    """Normalize, then join every lexicon term into one token (longest match)."""
    toks = normalize_for_scoring(text, drop_fillers=drop_fillers).split()
    out, last = [], 0
    for s, e, _ in matcher.find(toks):
        out += toks[last:s]
        out.append(ATOM_SEP.join(toks[s:e]))
        last = e
    return out + toks[last:]


def term_predicates(entries, record_categories) -> dict[str, callable]:
    by_cat: dict[str, set[str]] = {}
    for e in entries:
        by_cat.setdefault(e.category, set()).add(e.name.replace(" ", ATOM_SEP))
    allset = set().union(*by_cat.values())
    rec = set().union(*(by_cat.get(c, set()) for c in record_categories))
    preds = {c: (lambda t, S=S: t in S) for c, S in by_cat.items()}
    preds[POOLED] = lambda t: t in allset
    preds[RECORD] = lambda t: t in rec
    return preds


def _count(ops, pred) -> ErrorCounts:
    """`metrics.count_all` with a predicate, on a precomputed alignment
    (one alignment per utterance instead of one per category)."""
    c = ErrorCounts()
    for op in ops:
        if op.kind == "ins":
            if pred(op.hyp_tok or ""):
                c.ins += 1
            continue
        if not pred(op.ref_tok or ""):
            continue
        c.ref_n += 1
        if op.kind == "equal":
            c.equal += 1
        elif op.kind == "sub":
            c.sub += 1
        else:
            c.dele += 1
    return c


def score_file(hyps: dict[str, dict], by_uid: dict, matcher: DrugMatcher, preds: dict,
               *, drop_fillers: bool) -> list[Scored]:
    out = []
    for uid, h in hyps.items():
        u = by_uid.get(uid)
        if u is None:
            continue
        ref = atomize_terms(u.text, matcher, drop_fillers=drop_fillers)
        hyp = atomize_terms(h.get("hyp", ""), matcher, drop_fillers=drop_fillers)
        ops = align(ref, hyp)
        per = {c: _count(ops, p) for c, p in preds.items()}
        cat = {c.replace(" ", ATOM_SEP) for c in h.get("catalog", [])}
        rs, hs = set(ref), set(hyp)
        out.append(Scored(uid=uid, encounter_id=u.encounter_id, overall=ErrorCounts(),
                          per_category=per, catalog_negative=bool(cat) and not (cat & rs),
                          catalog_false_alarm=bool((cat & hs) - rs)))
    return out


def report(scored: list[Scored], names: list[str]) -> dict[str, float]:
    out: dict[str, float] = {"n_utterances": float(len(scored))}
    for c in names:
        tot = combine(s.per_category[c] for s in scored)
        out[f"{c}_er"] = tot.attributable_rate
        out[f"{c}_n"] = float(tot.ref_n)
    neg = [s for s in scored if s.catalog_negative]
    out["over_correction_rate"] = (sum(s.catalog_false_alarm for s in neg) / len(neg)
                                   if neg else float("nan"))
    out["n_catalog_negative"] = float(len(neg))
    return out


def _stat(name):
    return lambda xs: combine(x.per_category[name] for x in xs).attributable_rate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, required=True)
    ap.add_argument("--hyps", type=Path, nargs="+", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--drop-fillers", action="store_true")
    ap.add_argument("--record-categories", default="medication,condition,procedure,test")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json-out", type=Path, default=None)
    a = ap.parse_args()

    utts = read_manifest(a.manifest)
    if a.corpus:
        utts = [u for u in utts if u.corpus == a.corpus]
    by_uid = {u.uid: u for u in utts}
    entries = load_lexicon(a.lexicon)
    matcher = DrugMatcher(entries)
    rec_cats = [c for c in a.record_categories.split(",") if c]
    preds = term_predicates(entries, rec_cats)
    cats = sorted({e.category for e in entries})
    names = [POOLED, RECORD] + cats

    results: dict[str, dict] = {}
    for p in a.hyps:
        s = score_file(load_hyps(p), by_uid, matcher, preds, drop_fillers=a.drop_fillers)
        if not s:
            print(f"skipping {p}: nothing scored")
            continue
        r = report(s, names)
        for c in (POOLED, RECORD, "condition"):
            if f"{c}_er" in r:
                _, lo, hi = bootstrap_ci(s, _stat(c), n_boot=a.n_boot, seed=0)
                r[f"{c}_er_lo"], r[f"{c}_er_hi"] = lo, hi
        results[p.stem] = r
        print(f"{p.stem}: {len(s)} utterances")

    cols = [f"{c}_er" for c in names] + ["over_correction_rate"]
    fmt = lambda x: "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}"
    print("\n| arm | " + " | ".join(c[:-3] if c.endswith("_er") else c for c in cols) + " |")
    print("|" + "---|" * (len(cols) + 1))
    for k, r in results.items():
        print(f"| {k} | " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(results, indent=2))
        print("wrote", a.json_out)


if __name__ == "__main__":
    main()
