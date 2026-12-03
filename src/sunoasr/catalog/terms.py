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
DEFAULT_OUT = LEX_DIR / "terms_v2.tsv"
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


# ---------------------------------------------------------------------------
# Curation (terms_v2). The tagger's precision filter keeps strings scispaCy
# tags reliably, but many of those are everyday words that a record would never
# list ("prescribed", "touch", "labs", "dish") or negations ("no allergies").
# Harmless for scoring, harmful for training: a list entry the patient says in
# every visit teaches the adapter to fix words WITHOUT needing the list, and
# with the term-weighted loss those tokens would be up-weighted too.
# Rules below, then a hand-reviewed list from reading every non-RxNorm entry of
# terms_v1. Procedures and tests use an ALLOW list (most tagged ones were
# generic verbs and nouns); conditions and lay medications use a BLOCK list.
# ---------------------------------------------------------------------------
_NEGATION = ("no ", "not ", "non ")
_FILLER_WORDS = {"um", "uh", "i", "mm", "mmm", "mmmm", "er"}

PROCEDURE_ALLOW = {
    "anesthesia", "local anesthesia", "antiretroviral therapy", "bariatric surgery",
    "barrier contraception", "birth control", "bone marrow aspiration", "bowel preparation",
    "brain surgery", "c section", "c sections", "cancer chemotherapy", "cataract surgery",
    "chemotherapy", "chest x rays", "cognitive behavioral therapy", "contraception",
    "corneal transplant", "dental procedures", "emergency contraception", "gene therapy",
    "gross total resection", "hip surgery", "hormone replacement therapy", "hospitalization",
    "hospitalizations", "hysterectomy", "immunization", "immunizations", "immunotherapy",
    "ketogenic diet", "kidney transplant", "knee replacement", "knee surgery", "lumbar puncture",
    "lymph node dissection", "psychotherapy", "spinal tap", "steroid injections",
    "vaccination", "vaccinations", "antibiotic therapy", "targeted therapy", "rehab",
    "physical therapy", "dialysis", "radiotherapy", "radiation therapy",
}
TEST_ALLOW = {
    "a1c", "biopsy", "biopsies", "blood test", "blood tests", "bmi", "body mass index",
    "bone density", "cd4 count", "chest x ray", "cholesterol levels", "colonoscopy", "ct scan",
    "echocardiogram", "ecg", "ekg", "esr", "flow cytometry", "fmri", "glucose levels",
    "insulin levels", "iron levels", "lab tests", "monospot test", "mra", "mri", "neuroimaging",
    "pet scans", "phlebotomies", "phosphate levels", "platelet counts", "pregnancy test",
    "pulmonary function test", "pulmonary function tests", "refraction", "rpr", "serology",
    "serum creatinine", "smear", "sputum culture", "ultrasound", "vdrl", "diagnostic tests",
    "x ray", "x rays", "blood work", "urine test", "mammogram", "endoscopy",
}
CONDITION_BLOCK = {
    # everyday words / events / non-diagnoses
    "abs", "arc", "bends", "bite", "bites", "bullying", "burn", "burns", "collision",
    "complications", "confusion", "consolidation", "cortex", "damage", "deficiencies",
    "degeneration", "dish", "excess", "explosion", "exposures", "environmental exposures",
    "eruptions", "flashing lights", "gps", "high grade", "low grade", "infiltrate", "leakage",
    "lyse", "outgrowth", "pathogenesis", "personality", "plan", "plaque", "premature", "prick",
    "progression", "rupture", "s atrophy", "sad", "scab", "scratch", "scratch marks",
    "scratches", "secondary", "sensitivity", "side effect", "sprays", "squeeze", "strain",
    "strains", "suffering", "mental suffering", "tag", "tension", "toxic", "toxic effects",
    "verbal abuse", "violence", "wee", "wound", "worms", "anxious", "manic", "obese", "crampy",
    "depression depression", "migrain", "surgical wounds red", "allergy medications",
    "substance use", "sinus", "sinuses", "insulin sensitivity", "lower intraocular pressure",
    "high insulin", "redness", "swelling", "tingling", "congestion", "metastasize", "trauma",
    "traumas", "injury", "cyst", "nodule", "tumor growth", "stria", "drusen", "vesicles",
    "consolidation", "effusion", "deformity", "deformities", "inflammation", "infections",
    "bleeding", "bruise", "bruises", "bruising", "scarring", "fractures", "staph",
    "high blood pressures", "cold symptoms", "chronic congestion", "hair falling",
    "appetite loss", "loss of appetite", "memory loss", "low mood", "mood swings",
    # generic umbrella phrases (not something a record lists as a diagnosis)
    "allergic conditions", "autoimmune condition", "autoimmune conditions", "autoimmune diseases",
    "chronic conditions", "chronic disease", "chronic illness", "chronic metabolic disease",
    "chronic bone disease", "congenital diseases", "digestive disorders", "eye diseases",
    "gastrointestinal disorders", "genetic condition", "genetic conditions", "genetic diseases",
    "genetic disorders", "heart diseases", "immune disease", "immune dysfunction",
    "infectious disease", "infectious diseases", "lung diseases", "malignancies", "malignancy",
    "mental disorders", "mental illness", "mood disorders", "non communicable diseases",
    "non infectious disease", "non infectious diseases", "psychiatric disorders",
    "psychosomatic diseases", "psychotic disorders", "skin conditions", "skin disease",
    "skin disorders", "blood disorders", "bleeding disorders", "viral illness",
    "nutritional deficiencies", "vitamin deficiencies", "heart rhythm disorders",
    "respiratory infections", "bacterial infection", "bacterial infections", "viral infection",
    "viral infections", "fungal infections", "parasitic infections", "skin infections",
    "infestations", "cancers", "tumors", "neoplasm", "neoplasms", "metastases", "metastasis",
    "bacterial resistance", "respiratory depression", "cardiomyopathies", "channelopathies",
}
MEDICATION_BLOCK = {
    # lay "medication" tags that are everyday words or slang
    "abc", "ado", "bus", "centuries", "chat", "chip", "clot", "cold water", "comb", "correct",
    "crm", "deliver", "duet", "halls", "junk", "metrics", "monolayer", "nct", "ocean", "overtime",
    "pediatric", "prevent", "snow", "soothe", "speed", "stopping", "survive", "task", "tau",
    "timeline", "tomorrow", "trip", "blow", "coke", "carbon", "silver", "gold", "fats", "sugars",
    "starches", "compounds", "drug combinations", "drug trials", "pharmaceutical products",
    "pharmaceuticals", "prescription medicine", "injectable", "hydrate", "hydrated",
    "hydrochloride", "acetate", "fumarate", "ethanoate", "chlorate", "microcrystalline", "camp",
    "atp", "igg", "igg antibodies", "antibodies", "antibody", "peptide", "peptides", "hemoglobin",
    "ferritin", "cortisol", "catecholamines", "treatment resistant", "catalin", "biosimilar",
    "anabolic", "pertussis", "over the counter cold", "over the counter pain", "arthritis pain",
    "cough relief", "allergy relief", "flu medications", "cold medications", "cough medicines",
    "combination medication", "combination medications", "chinese herbs", "psychedelic",
    "psychedelics", "electrolyte", "dextrose", "glucose", "oxygen", "vitamin", "vitamins",
    "amino acid", "amino acids", "antioxidant", "antioxidants", "estrogen", "estrogens",
    # RxNorm brand names that are ordinary English words or first names
    "indigo", "nikita", "kirsty", "sojourn", "vanquish", "pronto", "emend", "tabloid", "prolate",
    "avar", "soma", "beano", "bran", "proline", "pumice", "mica", "perlite", "helium", "propane",
    "butane", "lumify",
}


def curate_keep(name: str, category: str) -> bool:
    """True if `name` (normalized) is plausible as an entry on a patient's record list.
    Applied to every row of the term lexicon, RxNorm rows included (only the
    everyday-word brands in MEDICATION_BLOCK are removed from those)."""
    words = name.split()
    if name.startswith(_NEGATION) or any(w in _FILLER_WORDS for w in words):
        return False
    if category == "procedure":
        return name in PROCEDURE_ALLOW
    if category == "test":
        return name in TEST_ALLOW
    if category == "condition":
        if len(words) == 1 and re.search(r"(ly|ed|ing)$", name) and name not in {"acromegaly", "poisoning"}:
            return False
        return name not in CONDITION_BLOCK
    if category == "medication":
        return name not in MEDICATION_BLOCK
    return True                      # symptom / anatomy / device / substance: scored only


def curate_lexicon(src: Path, dst: Path) -> dict:
    """Write `src` (a term lexicon TSV) to `dst` keeping only `curate_keep` rows."""
    kept, dropped = [], Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    lines = Path(src).read_text(encoding="utf-8").splitlines()
    header = [l for l in lines if l.startswith("#")]
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        cols = line.split("\t")
        name, cat = cols[0], (cols[3] if len(cols) > 3 else "medication")
        if curate_keep(name, cat):
            kept.append(line)
        else:
            dropped[cat] += 1
            if len(examples[cat]) < 20:
                examples[cat].append(name)
    Path(dst).write_text("\n".join(header[:2] + ["# curated with sunoasr.catalog.terms.curate_keep"]
                                   + header[2:] + kept) + "\n", encoding="utf-8")
    return {"kept": len(kept), "dropped": dict(dropped), "dropped_examples": dict(examples)}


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
    curate: bool = True,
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
        if curate and not curate_keep(t, cat):
            continue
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
            if curate and not curate_keep(d.name, "medication"):
                continue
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
