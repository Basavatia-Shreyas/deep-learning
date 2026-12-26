"""One synthetic patient record per test/dev visit, plus degraded versions of it.

    python -m sunoasr.catalog.testset_records

Reads data/testset/transcripts/ and conversations.tsv, writes

    data/testset/records/<version>/<encounter_id>.json     version = fresh, missing, stale,
                                                           wrong_patient, messy
    data/testset/records/provenance.jsonl                  which entries were spoken (never
                                                           show this file to a model)

A record is what the clinic knew BEFORE the visit, so:

* Every date is before the visit date.
* A spoken term is entered only when the patient confirms having or taking it. Terms the patient
  denies, says about a relative, or only guesses at are not, and neither is anything the doctor
  first diagnoses or prescribes in the visit.
* Some confirmed terms are left out on purpose, and history that is never spoken is added from
  small tables of common, mutually plausible entries. Nothing the patient denies is added.

The extraction is rule based. It favours leaving a term out over inventing a fact.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
import re
import zlib
from pathlib import Path

from ..normalize import normalize_for_scoring
from .lexicon import DrugMatcher, load_lexicon
from .terms import RECORD_CATEGORIES

ROOT = Path("data/testset")
LEXICON = Path("data/lexicons/terms_v2.tsv")
VISIT_DATE = dt.date(2024, 6, 1)        # the default --visit-date of eval.decode
VERSIONS = ("fresh", "missing", "stale", "wrong_patient", "messy")
P_LEAVE_OUT = 0.2

NEG = re.compile(r"\b(no|not|never|none|without|deny|denies|nor|neither|cannot|\w+n't|\w+nt)\b")
FAMILY = re.compile(r"\b(mother|father|mom|mum|dad|parents?|brothers?|sisters?|siblings?|aunts?|"
                    r"uncles?|grand\w+|family|cousins?|wife|husband|partner|friends?|roommate|"
                    r"coworkers?|colleagues?|(my|your) (sons?|daughters?|kids?|child|children)|"
                    r"she|he|she's|he's|his|her|they)\b")
HEDGE = re.compile(r"\b(think|maybe|might|could|may|worried|wonder\w*|if|possibly|perhaps|"
                   r"guess|probably|sounds?|like|google\w*|read|heard|scared|afraid)\b")
YES = re.compile(r"^\W*(yes|yeah|yep|yup|ye|correct|that's right|i do|i am|i have|sure)\b", re.I)
STOPPED = re.compile(r"\b(stopped|used to|no longer|came off|come off|years ago|in the past|quit)\b")
HISTORY = re.compile(r"\b(history of|known case|chronic|since \w+ years?|for \w+ years?)\b")
ALLERGY = re.compile(r"\ballerg")
NO_MEDS = re.compile(r"\b(medications?|medicines?|meds|tablets|prescriptions?|over the counter)\b")
NO_HISTORY = re.compile(r"\b(medical (conditions?|history|problems?|issues?)|other conditions|"
                        r"chronic (conditions?|illness\w*)|health (problems?|issues?|conditions?)|"
                        r"past medical)\b")
NO_ALLERGY = re.compile(r"\ballerg")
NO_SURGERY = re.compile(r"\b(surger(y|ies)|operations?|hospitali[sz]\w+)\b")
AGE = re.compile(r"\b(?:i'?m|i am|age is|aged?|he is|she is|he's|she's)\s+(\d{1,2})\b(?!\s*(?:weeks|days|months|kg|%))")
CHILD = re.compile(r"\b(my|your) (son|daughter|child|baby|little (boy|girl))\b")

# Generic or acute words that are never a record entry by themselves.
NOT_RECORDABLE = {
    "medication", "medications", "antibiotic", "antibiotics", "painkiller", "painkillers",
    "pain killers", "vitamin", "vitamins", "supplement", "supplements", "water", "sugar",
    "oxygen", "alcohol", "caffeine", "infection", "infections", "injury", "injuries", "flu",
    "cold", "colds", "common cold", "allergy", "allergies", "surgery", "surgeries", "operation",
    "illness", "sick", "vaccine", "vaccines", "vaccination", "immunizations", "steroids",
    "steroid", "swelling", "rash", "covid", "covid 19", "virus", "viral infection", "stress",
    "blood test", "blood tests", "blood work", "lozenges", "cough syrup", "salt", "nicotine",
    "tobacco", "examination", "physical exam", "physical examination", "check up", "checkup",
    "medicine", "inflammation", "chest infection", "cancer", "wound", "obese", "overweight",
    # the reason for today's visit, not history
    "sore throat", "runny nose", "stomach bug", "food poisoning", "pneumonia", "bronchitis",
    "tonsillitis", "pregnancy", "pregnant", "contraception", "immunization", "vaccinations",
    "strep throat", "heart attack", "stroke", "concussion", "fracture", "sprain", "bruise",
    "diarrhea", "diarrhoea", "constipation", "dehydration", "dehydrated", "sinus infection",
    "hospitalizations", "hospitalization", "rehab", "marijuana", "cannabis", "cbd", "cocaine",
    "heroin", "heart attacks", "pregnancy test", "menstrual cramps", "malaria", "ors",
}

# (condition, drug, procedure, test): common, plausible together, one row per problem.
ADULT = [
    ("hypertension", "amlodipine", None, "blood pressure monitoring"),
    ("hyperlipidemia", "atorvastatin", None, "lipid panel"),
    ("type 2 diabetes", "metformin", None, "hba1c"),
    ("hypothyroidism", "levothyroxine", None, "tsh"),
    ("gastroesophageal reflux disease", "omeprazole", "upper endoscopy", None),
    ("osteoarthritis", "naproxen", "knee arthroscopy", "knee x ray"),
    ("gout", "allopurinol", None, "uric acid"),
    ("benign paroxysmal positional vertigo", "meclizine", None, "audiogram"),
    ("glaucoma", "latanoprost", None, "tonometry"),
    ("osteopenia", "cholecalciferol", None, "bone density scan"),
    ("gallstones", None, "cholecystectomy", "abdominal ultrasound"),
    ("colon polyps", None, "colonoscopy", "fecal occult blood test"),
]
YOUNG = [
    ("migraine", "sumatriptan", None, None),
    ("eczema", "hydrocortisone", None, None),
    ("seasonal allergic rhinitis", "cetirizine", None, "allergy skin test"),
    ("iron deficiency anemia", "ferrous sulfate", None, "ferritin"),
    ("acne vulgaris", "benzoyl peroxide", None, None),
    ("vitamin d deficiency", "cholecalciferol", None, "vitamin d level"),
    ("appendicitis", None, "appendectomy", "abdominal ultrasound"),
    ("wrist fracture", None, "closed reduction", "wrist x ray"),
    ("impacted wisdom teeth", None, "wisdom tooth extraction", "dental x ray"),
    ("recurrent tonsillitis", None, "tonsillectomy", "throat culture"),
]
CHILDREN = [
    ("eczema", "hydrocortisone", None, None),
    ("otitis media", "amoxicillin", "tympanostomy tubes", "audiogram"),
    ("recurrent tonsillitis", None, "tonsillectomy", "throat culture"),
    ("iron deficiency anemia", "ferrous sulfate", None, "ferritin"),
    ("seasonal allergic rhinitis", "cetirizine", None, "allergy skin test"),
]
ALLERGENS = ["penicillin", "sulfamethoxazole", "codeine", "latex", "ibuprofen", "cephalexin"]
ABBREV = {"hypertension": "HTN", "type 2 diabetes": "T2DM", "hyperlipidemia": "HLD",
          "gastroesophageal reflux disease": "GERD", "asthma": "asthma, unspecified",
          "osteoarthritis": "OA", "diabetes": "DM", "high blood pressure": "HTN",
          "hypothyroidism": "hypothyroid", "migraine": "migraines NOS"}


class Terms:
    def __init__(self, path: Path = LEXICON):
        entries = [e for e in load_lexicon(path) if e.category in RECORD_CATEGORIES]
        self.matcher = DrugMatcher(entries)
        self.cat = {e.name: e.category for e in entries}
        self.group = {e.name: e.group for e in entries if e.group}
        self.members: dict[str, list[str]] = {}
        for n, g in self.group.items():
            self.members.setdefault(g, []).append(n)

    def key(self, name: str) -> str:
        """Concept key: every name of one concept shares it."""
        n = normalize_for_scoring(name)
        return self.group.get(n, n)

    def record_name(self, name: str, rng: random.Random) -> str:
        """Half the time the chart's own wording: the generic drug, or another condition name."""
        g = self.group.get(name)
        if not g or rng.random() < 0.5:
            return name
        if g.startswith("rx:"):
            generic = g[3:]
            return generic if generic in self.cat else name
        return rng.choice(sorted(self.members[g]))


# Kazi et al. are therapy sessions: patients talk at length about a partner's or parent's illness,
# by name, which the rules below cannot tell from their own. These facts were read off the sessions
# by hand. "-" marks a drug the patient no longer takes. Sessions not listed confirm nothing.
KAZI_FACTS = {
    "D0420-S1-T01": ["-prozac"],
    "D0420-S1-T03": ["depakote", "geodon", "abilify"],
    "D0420-S1-T04": ["contact dermatitis", "multivitamin", "tylenol", "advil"],
    "D0420-S1-T05": ["ecg"],
    "D0420-S2-T01": ["desipramine", "seroquel", "klonopin", "vitamin d", "-wellbutrin", "-xanax",
                     "ocd", "depression"],
    "D0420-S3-T02": ["adderall", "-ephedrine", "depression"],
    "D0420-S4-T01": ["wellbutrin", "prozac", "lamotrigine", "klonopin", "depression"],
    "D0420-S4-T02": ["-aleve", "ulcer", "endoscopy", "biopsy", "ct scan"],
    "D0421-S1-T01": ["seroquel", "imipramine", "-wellbutrin"],
    "D0421-S1-T02": ["-ambien", "-trazodone", "benadryl", "ativan", "insomnia"],
    "D0421-S1-T04": ["depression", "anxiety"],
    "D0422-S2-T01": ["depression"],
    "D0422-S2-T02": ["mri", "herniated disc", "depression"],
    "D0422-S3-T01": ["depression", "anxiety"],
    "D0422-S3-T03": ["celexa"],
    "D0422-S3-T04": ["adderall", "anxiety"],
    "D0422-S3-T05": ["anxiety"],
    "D0422-S3-T06": ["anxiety"],
    "D0422-S4-T02": ["wellbutrin", "klonopin", "panic attacks"],
    "D0424-S1-T01": ["depression"],
    "D0424-S2-T06": ["wellbutrin", "-lexapro", "celexa"],
    "D0424-S3-T03": ["depression"],
    "D0424-S3-T04": ["depression"],
    "D0425-S1-T03": ["depression"],
    "D0425-S2-T02": ["prozac", "klonopin", "depression"],
    "D0425-S2-T03": ["ptsd"],
}


def kazi_facts(encounter: str, terms: "Terms") -> dict[str, dict]:
    out = {}
    for n in KAZI_FACTS.get(encounter.removeprefix("kazi_"), []):
        name = n.lstrip("-")
        if terms.cat.get(name) in ("medication", "condition", "procedure", "test"):
            out[terms.key(name)] = {"name": name, "kind": terms.cat[name],
                                    "stopped": n.startswith("-")}
    return out


def _sentences(turns: list[dict]) -> list[tuple[int, str, str, bool]]:
    out = []
    for i, t in enumerate(turns):
        for s in re.findall(r"[^.?!]+[.?!]*", t["text"]):
            if s.strip():
                out.append((i, t["speaker"], s.strip().lower().replace("\u2019", "'"),
                            s.rstrip().endswith("?")))
    return out


def _answer(turns: list[dict], i: int) -> str:
    """The patient's reply to doctor turn i."""
    return turns[i + 1]["text"] if i + 1 < len(turns) and turns[i + 1]["speaker"] == "patient" else ""


def _is_no(reply: str) -> bool:
    return bool(re.match(r"^\W*(no|nope|nah|none|not|never|nothing|i don'?t|i haven'?t|uh,? no|um,? no)\b",
                         reply.lower().replace("\u2019", "'")))


def extract(turns: list[dict], terms: Terms) -> dict:
    """Facts the patient confirms, facts the patient rules out, and all record-type terms spoken."""
    facts: dict[str, dict] = {}
    spoken: dict[str, str] = {}
    denied: set[str] = set()
    ruled_out = {"medication": False, "condition": False, "allergy": False, "procedure": False}

    def confirm(name: str, sentence: str) -> None:
        kind = terms.cat[name]
        if ALLERGY.search(sentence):
            if kind != "medication":
                return
            kind = "allergy"
        f = facts.setdefault(terms.key(name), {"name": name, "kind": kind, "stopped": False})
        f["stopped"] = f["stopped"] or (kind == "medication" and bool(STOPPED.search(sentence)))

    for i, who, s, question in _sentences(turns):
        names = [n for n in dict.fromkeys(terms.matcher.names_in(normalize_for_scoring(s)))]
        for n in names:
            spoken.setdefault(terms.key(n), n)
        names = [n for n in names if n not in NOT_RECORDABLE]
        if who == "doctor":
            reply = _answer(turns, i)
            if not question or not reply:
                continue
            if _is_no(reply):
                denied.update(terms.key(n) for n in names)
                own = not FAMILY.search(s)
                ruled_out["medication"] |= own and bool(NO_MEDS.search(s))
                ruled_out["condition"] |= own and bool(NO_HISTORY.search(s))
                ruled_out["allergy"] |= bool(NO_ALLERGY.search(s))
                ruled_out["procedure"] |= own and bool(NO_SURGERY.search(s))
            elif (YES.match(reply) and len(names) == 1
                  and not FAMILY.search(f"{turns[i]['text']} {reply}".lower())):
                confirm(names[0], s)
        elif who == "patient":
            for clause in re.split(r",|;|\bbut\b", s):
                here = [n for n in names if n in terms.matcher.names_in(normalize_for_scoring(clause))]
                if NEG.search(clause):
                    if not FAMILY.search(clause):
                        denied.update(terms.key(n) for n in here)
                        ruled_out["medication"] |= bool(NO_MEDS.search(clause))
                        ruled_out["allergy"] |= bool(NO_ALLERGY.search(clause))
                elif not (question or FAMILY.search(turns[i]["text"].lower())
                          or HEDGE.search(clause)):
                    for n in here:
                        confirm(n, clause)
        elif HISTORY.search(s) and not FAMILY.search(s) and not NEG.search(s):
            for n in names:                                   # dictated note: history only
                if terms.cat[n] == "condition":
                    confirm(n, s)
    # Said both ways (often a drug tried before or a corrected answer): leave it off the record.
    facts = {k: f for k, f in facts.items() if k not in denied}
    return {"facts": facts, "spoken": spoken, "denied": denied, "ruled_out": ruled_out}


def background_table(text: str) -> list[tuple]:
    t = text.lower().replace("\u2019", "'")
    ages = [int(a) for a in AGE.findall(normalize_for_scoring(t))]
    if CHILD.search(t) and re.search(r"\b(is he|is she|he's|she's|has he|has she)\b", t):
        return CHILDREN
    return ADULT if ages and max(ages[:2]) >= 45 else YOUNG


def build_fresh(encounter: str, turns: list[dict], terms: Terms,
                visit: dt.date = VISIT_DATE) -> tuple[dict, dict]:
    rng = random.Random(zlib.crc32(encounter.encode()))
    x = extract(turns, terms)
    if encounter.startswith("kazi_"):
        x["facts"] = kazi_facts(encounter, terms)
    ago = lambda lo, hi: (visit - dt.timedelta(days=rng.randint(lo, hi))).isoformat()
    rec: dict = {"patient_id": f"pt_{zlib.crc32(encounter.encode()):08x}",
                 "visit_date": visit.isoformat(), "medications": [], "conditions": [],
                 "procedures": [], "tests": [], "allergies": []}

    keys = sorted(x["facts"])
    leave = {k for k in keys if rng.random() < P_LEAVE_OUT}
    if len(keys) >= 3 and not leave:
        leave = {rng.choice(keys)}
    if keys and len(leave) == len(keys):
        leave.discard(keys[0])
    in_record = []
    for k in keys:
        if k in leave:
            continue
        f = x["facts"][k]
        name = terms.record_name(f["name"], rng)
        in_record.append({"spoken": f["name"], "recorded_as": name, "kind": f["kind"]})
        if f["kind"] == "medication":
            m = {"name": name, "status": "stopped" if f["stopped"] else "active",
                 "authored_on": ago(30, 900)}
            if f["stopped"]:
                m["authored_on"], m["stopped_on"] = ago(500, 1500), ago(30, 450)
            rec["medications"].append(m)
        elif f["kind"] == "condition":
            rec["conditions"].append({"name": name, "status": "active", "date": ago(60, 2500)})
        elif f["kind"] == "allergy":
            rec["allergies"].append({"name": name, "date": ago(400, 5000)})
        else:
            rec[f["kind"] + "s"].append({"name": name, "date": ago(60, 2500)})

    avoid = set(x["spoken"]) | x["denied"]
    no = x["ruled_out"]
    unspoken = []

    def add(kind: str, name: str | None, **extra) -> None:
        if name and terms.key(name) not in avoid:
            avoid.add(terms.key(name))
            unspoken.append(name)
            rec[kind].append({"name": name, **extra})

    # All Kazi patients are adults; "is he ..." there is about someone else's child.
    table = YOUNG if encounter.startswith("kazi_") else background_table(
        " ".join(t["text"] for t in turns))
    for cond, drug, proc, test in rng.sample(table, min(len(table), rng.randint(3, 5))):
        if terms.key(cond) in avoid:
            continue
        old = no["condition"] or proc is not None
        add("conditions", cond, status="resolved" if old else "active", date=ago(800, 3500))
        if drug:
            if no["medication"] or old:
                add("medications", drug, status="stopped", authored_on=ago(1000, 2500),
                    stopped_on=ago(60, 900))
            else:
                add("medications", drug, status="active", authored_on=ago(60, 1500))
        if not no["procedure"]:
            add("procedures", proc, date=ago(700, 3000))
        add("tests", test, date=ago(40, 900))
    if not no["allergy"] and not rec["allergies"] and rng.random() < 0.5:
        add("allergies", rng.choice(ALLERGENS), date=ago(1000, 5000))

    spoken_keys = {terms.key(r["spoken"]) for r in in_record}
    prov = {"encounter_id": encounter, "spoken_in_record": in_record,
            "confirmed_left_out": sorted(x["facts"][k]["name"] for k in leave),
            "spoken_not_in_record": sorted(n for k, n in x["spoken"].items()
                                           if k not in spoken_keys),
            "unspoken_in_record": unspoken}
    return rec, prov


# --------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------

LISTS = ("medications", "conditions", "procedures", "tests", "allergies")


def _copy(rec: dict) -> dict:
    return json.loads(json.dumps(rec))


def _date(e: dict) -> str:
    return e.get("authored_on") or e.get("date") or ""


def missing(rec: dict, prov: dict, rng: random.Random) -> dict:
    """Half of the entries that are spoken in the visit (at least one) are absent."""
    names = sorted({r["recorded_as"] for r in prov["spoken_in_record"]})
    gone = set(rng.sample(names, (len(names) + 1) // 2)) if names else set()
    out = _copy(rec)
    for k in LISTS:
        out[k] = [e for e in out[k] if e["name"] not in gone]
    return out


def stale(rec: dict, visit: dt.date = VISIT_DATE) -> dict:
    """The chart as it stood 12 months before the visit."""
    cut = visit.replace(year=visit.year - 1).isoformat()
    out = _copy(rec)
    for k in LISTS:
        out[k] = [e for e in out[k] if _date(e) < cut]
    for m in out["medications"]:
        if m.get("stopped_on", "") >= cut:
            m["status"] = "active"
            del m["stopped_on"]
    return out


def messy(rec: dict, terms: Terms, rng: random.Random) -> dict:
    """Same facts, untidy chart: brands, abbreviations, case, typos, duplicates, lost dates."""
    out = _copy(rec)
    for k in LISTS:
        rows = []
        for e in out[k]:
            n = e["name"]
            g = terms.group.get(n, "")
            r = rng.random()
            if n in ABBREV and r < 0.6:
                e["name"] = ABBREV[n]
            elif g.startswith("rx:") and len(terms.members[g]) > 1 and r < 0.35:
                e["name"] = rng.choice(sorted(m for m in terms.members[g] if m != n))
            elif r < 0.55:
                e["name"] = n.upper()
            elif r < 0.7 and len(n) > 6:
                j = rng.randrange(2, len(n) - 2)
                e["name"] = n[:j] + n[j + 1:]
            if k == "medications" and rng.random() < 0.5:
                e["dose_text"] = rng.choice(["1 tab po qd", "bid prn", "take as directed", "1 po qhs"])
            if rng.random() < 0.25:
                e.pop("authored_on" if k == "medications" else "date", None)
            rows.append(e)
            if rng.random() < 0.2:
                rows.append(dict(e, name=n))
        rng.shuffle(rows)
        out[k] = rows
    return out


def pick_wrong(encounter: str, keys: dict[str, set[str]], own: dict[str, set[str]]) -> str:
    """Another patient's record from the same source, sharing as little as possible with what
    is spoken in this visit."""
    rng = random.Random(zlib.crc32(("wrong:" + encounter).encode()))
    others = sorted(e for e in keys if e != encounter)
    rng.shuffle(others)
    return min(others, key=lambda e: len(keys[e] & own[encounter]))


def main() -> None:
    terms = Terms()
    with open(ROOT / "conversations.tsv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["type"] == "conversation"]
    fresh, provs, spoken, pool = {}, {}, {}, {}
    for r in rows:
        enc = r["encounter_id"]
        path = ROOT / "transcripts" / r["split"] / r["source"] / f"{enc}.jsonl"
        turns = [json.loads(l) for l in open(path, encoding="utf-8")]
        fresh[enc], provs[enc] = build_fresh(enc, turns, terms)
        spoken[enc] = set(extract(turns, terms)["spoken"])
        pool.setdefault((r["split"], r["source"]), {})[enc] = {
            terms.key(e["name"]) for k in LISTS for e in fresh[enc][k]}
    out = ROOT / "records"
    for v in VERSIONS:
        (out / v).mkdir(parents=True, exist_ok=True)
        for old in (out / v).glob("*.json"):
            old.unlink()
    with open(out / "provenance.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            enc = r["encounter_id"]
            rng = random.Random(zlib.crc32(("v:" + enc).encode()))
            peers = pool[(r["split"], r["source"])]
            wrong = pick_wrong(enc, peers, spoken) if len(peers) > 1 else None
            made = {"fresh": fresh[enc], "missing": missing(fresh[enc], provs[enc], rng),
                    "stale": stale(fresh[enc]), "messy": messy(fresh[enc], terms, rng)}
            if wrong:
                made["wrong_patient"] = fresh[wrong]
            for v, rec in made.items():
                (out / v / f"{enc}.json").write_text(json.dumps(rec, indent=1) + "\n")
            fh.write(json.dumps({**provs[enc], "wrong_patient_from": wrong}) + "\n")
    print(len(rows), "visits x", len(VERSIONS), "record versions ->", out)


if __name__ == "__main__":
    main()
