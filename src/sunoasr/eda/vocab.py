"""Build a drug lexicon from RxNorm without a UMLS licence.

Source: NLM's RxNav REST API, "Current Prescribable Content" subset
(https://lhncbc.nlm.nih.gov/RxNav/APIs/), which is free and needs no licence.

    ingredients (IN)  ~5.9k   acetaminophen, ramipril, ...
    brands (BN)       ~4.1k   Tylenol, Ventolin, ...
    brand -> ingredient links  (one call per brand, cached)
    ATC class per ingredient   (one call per ATC level-4 class, cached)

Output, in the TSV format `catalog.lexicon.load_lexicon` already reads:

    data/lexicons/rxnorm_prescribable.tsv   name \t rxcui \t class
    data/lexicons/rxnorm_brand_map.tsv      brand \t ingredient(s)

Names that are also common English words ("Today", "Here", "Alert",
"Focus") would turn every conversation into a drug mention, so they are
dropped unless they are already in the hand-curated seed list. With the
`wordfreq` package installed the filter uses real word frequencies;
without it, a built-in list is used.

When the UMLS licence arrives, the full RxNorm release adds non-prescribable
and international names; this module is the no-licence stand-in.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RXNAV = "https://rxnav.nlm.nih.gov/REST"
CACHE = Path("data/interim/rxnav")
LEX_DIR = Path("data/lexicons")

_NAME_OK = re.compile(r"^[a-z][a-z' \-]*[a-z]$")
_COMMON = {
    "today", "here", "alert", "focus", "balance", "relief", "comfort", "cool",
    "clear", "care", "control", "complete", "daily", "fresh", "gentle", "max",
    "plus", "pure", "rest", "restore", "soothe", "sure", "ultra", "natural",
    "advance", "active", "simply", "nature", "vital", "boost", "calm", "ease",
    "essential", "health", "life", "one", "prime", "smart", "total", "zone",
    "baby", "bright", "classic", "free", "good", "happy", "hope", "kids",
    "magic", "mini", "power", "pro", "quick", "safe", "soft", "star", "sun",
    "top", "true", "wave", "well", "able", "aim", "all", "may", "march",
}


def _get(url: str, retries: int = 4) -> dict:
    import requests
    for i in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"RxNav request failed: {url}")


def _cached(name: str, url: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    d = _get(url)
    p.write_text(json.dumps(d))
    return d


def prescribable(tty: str) -> list[dict]:
    d = _cached(f"prescribe_{tty}", f"{RXNAV}/Prescribe/allconcepts.json?tty={tty}")
    return d.get("minConceptGroup", {}).get("minConcept", [])


def brand_ingredients(bn_rxcuis: list[str], workers: int = 8) -> dict[str, list[str]]:
    """brand rxcui -> ingredient names. ~4k calls the first time (~5 min);
    cached afterwards. RxNav asks for <= 20 requests/s; 8 threads stay under."""
    def one(rx: str):
        d = _cached(f"bn_{rx}", f"{RXNAV}/Prescribe/rxcui/{rx}/related.json?tty=IN")
        names = []
        for g in d.get("relatedGroup", {}).get("conceptGroup", []) or []:
            for c in g.get("conceptProperties", []) or []:
                names.append(c["name"].lower())
        return rx, names
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, bn_rxcuis))


def atc_classes() -> dict[str, str]:
    """ingredient name -> ATC level-4 class name (e.g. 'ACE inhibitors, plain')."""
    d = _cached("atc_classes", f"{RXNAV}/rxclass/allClasses.json?classTypes=ATC1-4")
    classes = [c for c in d.get("rxclassMinConceptList", {}).get("rxclassMinConcept", [])
               if len(c.get("classId", "")) == 5]          # level 4 ids: C09AA
    out: dict[str, str] = {}

    def one(c):
        cid = c["classId"]
        m = _cached(f"atc_{cid}", f"{RXNAV}/rxclass/classMembers.json?classId={cid}"
                                  f"&relaSource=ATC&ttys=IN")
        mem = m.get("drugMemberGroup", {}).get("drugMember", []) or []
        return c["className"], [x["minConcept"]["name"].lower() for x in mem]

    with ThreadPoolExecutor(8) as ex:
        for cname, members in ex.map(one, classes):
            for n in members:
                out.setdefault(n, cname.lower().replace(" ", "-"))
    return out


def is_common_word(name: str, seed: set[str], zipf_cutoff: float = 3.5) -> bool:
    """True if `name` is ordinary English and would cause false drug hits."""
    if name in seed:
        return False
    if name in _COMMON:
        return True
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency(name, "en") >= zipf_cutoff
    except ImportError:
        return False


def clean_name(name: str) -> str | None:
    n = name.lower().strip()
    if not _NAME_OK.match(n) or len(n) < 4 or len(n.split()) > 3:
        return None
    return n


def build_lexicon(seed_path: Path = LEX_DIR / "drugs_seed.txt",
                  out_path: Path = LEX_DIR / "rxnorm_prescribable.tsv",
                  brand_map_path: Path = LEX_DIR / "rxnorm_brand_map.tsv",
                  with_classes: bool = True) -> dict:
    from ..catalog.lexicon import load_lexicon

    seed = load_lexicon(seed_path)
    seed_names = {e.name for e in seed}
    ins = prescribable("IN")
    bns = prescribable("BN")
    classes = atc_classes() if with_classes else {}
    b2i = brand_ingredients([b["rxcui"] for b in bns])

    rows: dict[str, tuple[str, str]] = {}
    dropped_common, dropped_shape = [], 0
    for e in seed:                                   # seed always wins
        rows[e.name] = (e.rxcui or "", e.drug_class or "")
    for c in ins:
        n = clean_name(c["name"])
        if n is None:
            dropped_shape += 1
            continue
        if is_common_word(n, seed_names):
            dropped_common.append(n)
            continue
        rows.setdefault(n, (c["rxcui"], classes.get(n, "")))
    brand_map = {}
    for b in bns:
        n = clean_name(b["name"])
        if n is None:
            dropped_shape += 1
            continue
        if is_common_word(n, seed_names):
            dropped_common.append(n)
            continue
        ing = b2i.get(b["rxcui"], [])
        cls = next((classes[i] for i in ing if i in classes), "")
        rows.setdefault(n, (b["rxcui"], cls))
        if ing:
            brand_map[n] = ing

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("# RxNorm Current Prescribable Content (RxNav API) + drugs_seed.txt\n"
                 "# name\trxcui\tclass  -- built by sunoasr.eda.vocab.build_lexicon\n")
        for n in sorted(rows):
            rx, cls = rows[n]
            fh.write(f"{n}\t{rx}\t{cls}\n")
    with open(brand_map_path, "w", encoding="utf-8") as fh:
        fh.write("# brand\tingredients (';'-separated)\n")
        for b in sorted(brand_map):
            fh.write(f"{b}\t{';'.join(brand_map[b])}\n")
    return {"entries": len(rows), "seed": len(seed_names), "ingredients_api": len(ins),
            "brands_api": len(bns), "brand_links": len(brand_map),
            "dropped_common_word": len(dropped_common),
            "dropped_common_examples": sorted(dropped_common)[:40],
            "dropped_bad_shape": dropped_shape, "out": str(out_path)}


def load_brand_map(path: Path = LEX_DIR / "rxnorm_brand_map.tsv") -> dict[str, list[str]]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        b, ing = line.split("\t", 1)
        out[b] = ing.split(";")
    return out
