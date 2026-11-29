"""Two-level text normalization for clinical ASR scoring.

Why two levels?
---------------
Level 1 (`normalize_for_scoring`) removes differences that are NOT recognition
errors: casing, punctuation, "ten milligrams" vs "10 mg".  If you skip this,
your WER measures transcription-convention mismatch instead of model quality,
and every model looks equally bad.

Level 2 (`atomize`) collapses a known multi-word phrase into ONE token so that
a medication name is scored as a single unit.  Without it, "hydrochlorothiazide"
mis-transcribed as "hydro chloro thiazide" scores as 1 deletion + 3 insertions
(hurting you 4x), while "Advair Diskus" -> "Advair Diskin" scores 1 of 2 tokens
wrong (50%) rather than 1 of 1 drug wrong (100%).  Atomizing makes the
medication error rate mean "fraction of drugs the model got wrong," which is
the clinically meaningful quantity.

ORDER MATTERS: always Level 1, then Level 2.  `atomize` matches against
already-normalized phrases, so normalizing afterwards would split them again.

Deliberately NOT normalized
---------------------------
Frequency abbreviations ("twice a day" vs "BID"), negation phrasing, and
laterality words are left alone.  Those differences ARE the errors we are
trying to measure; folding them away would hide exactly the failures the
category metrics exist to catch.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

# --------------------------------------------------------------------------
# Number words
# --------------------------------------------------------------------------

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000}
_NUMBER_WORDS = (set(_UNITS) | set(_TENS) | set(_SCALES)
                 | {"point", "and", "a", "half", "quarter", "oh"})

# Unit spellings -> canonical short form.  Keep this list conservative: only
# fold spellings that clinicians treat as identical.
_UNIT_MAP = {
    "milligram": "mg", "milligrams": "mg", "milligramme": "mg", "milligrammes": "mg",
    "mgs": "mg", "mg": "mg",
    "microgram": "mcg", "micrograms": "mcg", "mcg": "mcg", "mcgs": "mcg", "ug": "mcg",
    "gram": "g", "grams": "g", "gm": "g", "gms": "g",
    "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "mls": "ml", "cc": "ml", "ml": "ml",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "unit": "unit", "units": "unit",
    "percent": "%", "percentage": "%",
    "degrees": "degree", "degree": "degree",
    "puff": "puff", "puffs": "puff",
    "tablet": "tab", "tablets": "tab", "tabs": "tab", "tab": "tab",
    "capsule": "cap", "capsules": "cap", "caps": "cap", "cap": "cap",
    "milliequivalent": "meq", "milliequivalents": "meq", "meq": "meq",
}

# Reference-transcript misspellings of drug names -> the lexicon spelling.
# Found by the corpus coverage scan. Without this a correct hypothesis
# ('paracetamol') is scored as an error against a typo'd reference.
# Only unambiguous typos/variants; 'zinopril' (unclear which drug) is NOT here.
_DRUG_SPELLING = {
    "paracetemol": "paracetamol", "paracetamols": "paracetamol",
    "lisonopril": "lisinopril", "amoxycillin": "amoxicillin",
    "acetominophen": "acetaminophen", "ibuprofin": "ibuprofen",
}

# Spelling conventions for the SAME spoken words. Transcribers disagree on
# these ('alright' / 'all right', 'okay' / 'ok' / 'o k'), so without folding
# them a model is charged for matching one corpus's house style and not
# another's. Applied to reference and hypothesis alike.
_CONVENTION_BIGRAMS = {("all", "right"): "alright", ("o", "k"): "ok"}
_CONVENTION_WORDS = {"okay": "ok", "okey": "ok", "allright": "alright"}


def _fold_conventions(tokens: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        pair = tuple(tokens[i:i + 2])
        if pair in _CONVENTION_BIGRAMS:
            out.append(_CONVENTION_BIGRAMS[pair])
            i += 2
            continue
        out.append(_CONVENTION_WORDS.get(tokens[i], tokens[i]))
        i += 1
    return out


_PUNCT_KEEP = re.compile(r"[^\w\s%./]")   # drop punctuation; keep % . / only
_MULTISPACE = re.compile(r"\s+")
_ANNOTATIONS = ("inaudible", "unintelligible", "crosstalk", "cross talk",
                "laugh", "laughs", "laughter", "cough", "coughs", "sigh",
                "silence", "pause", "noise", "redacted", "phi", "unk",
                "background", "overlap", "beep", "music")

# Not "er": lowercased "ER" (emergency room) would be deleted.
_FILLERS = {"uh", "um", "uhm", "umm", "uhh", "erm", "mm", "mmm", "mhm", "uhhuh",
            "hm", "hmm", "ah", "eh"}


def _spoken_hundreds(tokens: Sequence[str]) -> str | None:
    """Parse the 'spoken hundreds' pattern used for vitals and doses.

    English speakers say blood pressures and three-digit doses by
    CONCATENATION, not addition: 'one twenty' is 120, not 1 + 20 = 21.
    The giveaway is a 1-9 unit word immediately followed by a tens word,
    which never occurs in additive form ('twenty one', never 'one twenty').

    Getting this wrong silently corrupts the dosage/numeric error rate, so it
    is checked before the additive parser runs.

        one twenty          -> 120
        one twenty five     -> 125
        two forty           -> 240
        one oh five         -> 105
    """
    if len(tokens) < 2 or tokens[0] not in _UNITS:
        return None
    lead = _UNITS[tokens[0]]
    if not 1 <= lead <= 9:
        return None
    if tokens[1] in _TENS:
        val = lead * 100 + _TENS[tokens[1]]
        if len(tokens) == 2:
            return str(val)
        if len(tokens) == 3 and tokens[2] in _UNITS and 1 <= _UNITS[tokens[2]] <= 9:
            return str(val + _UNITS[tokens[2]])
        return None
    if len(tokens) == 3 and tokens[1] in ("oh", "o") and tokens[2] in _UNITS:
        if 0 <= _UNITS[tokens[2]] <= 9:
            return str(lead * 100 + _UNITS[tokens[2]])
    return None


def _words_to_number(tokens: Sequence[str]) -> str | None:
    """Convert a run of number words to a numeric string, or None if unparseable.

    Handles: 'twenty five' -> 25, 'one hundred' -> 100, 'two point five' -> 2.5,
    'one and a half' -> 1.5, 'half' -> 0.5, 'one twenty' -> 120 (see
    `_spoken_hundreds`).
    """
    if not tokens:
        return None

    # Decimals: split on 'point'
    if "point" in tokens:
        i = tokens.index("point")
        whole_t, frac_t = tokens[:i], tokens[i + 1:]
        whole = _words_to_number(whole_t) if whole_t else "0"
        if whole is None or not frac_t:
            return None
        digits = []
        for t in frac_t:
            if t not in _UNITS:
                return None
            digits.append(str(_UNITS[t]))
        return f"{whole}.{''.join(digits)}"

    concat = _spoken_hundreds(tokens)
    if concat is not None:
        return concat

    # 'X and a half' / 'X and a quarter' / bare 'half'
    frac = 0.0
    toks = list(tokens)
    if toks and toks[-1] in ("half", "quarter"):
        frac = 0.5 if toks[-1] == "half" else 0.25
        toks = toks[:-1]
        while toks and toks[-1] in ("and", "a"):
            toks = toks[:-1]
        if not toks:
            return str(frac)

    total, current, saw_any = 0, 0, False
    prev_kind = None
    for t in toks:
        if t in ("and", "a"):
            continue
        if t in _UNITS:
            # A unit after a tens word is additive ('twenty five'); a unit
            # BEFORE a tens word was already handled by _spoken_hundreds.
            current += _UNITS[t]
            saw_any, prev_kind = True, "unit"
        elif t in _TENS:
            if prev_kind == "unit":
                return None          # 'five twenty' -- ambiguous, refuse
            current += _TENS[t]
            saw_any, prev_kind = True, "tens"
        elif t == "hundred":
            current = max(current, 1) * 100
            saw_any, prev_kind = True, "scale"
        elif t == "thousand":
            total += max(current, 1) * 1000
            current = 0
            saw_any, prev_kind = True, "scale"
        else:
            return None
    if not saw_any:
        return None
    value = total + current + frac
    return str(int(value)) if float(value).is_integer() else str(value)


def _collapse_number_words(tokens: list[str]) -> list[str]:
    """Replace maximal runs of number words with their numeric form.

    Greedy longest-match from the left: take the longest run that parses.
    A run that does not parse is emitted unchanged, so nothing is ever lost.
    """
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] in _NUMBER_WORDS and tokens[i] not in ("and", "a"):
            j = i
            while j < n and tokens[j] in _NUMBER_WORDS:
                j += 1
            # Shrink the run until it parses (trailing 'and'/'a' often won't).
            best = None
            for end in range(j, i, -1):
                parsed = _words_to_number(tokens[i:end])
                if parsed is not None:
                    best = (parsed, end)
                    break
            if best is not None:
                out.append(best[0])
                i = best[1]
                continue
        out.append(tokens[i])
        i += 1
    return out


def normalize_for_scoring(
    text: str,
    *,
    drop_fillers: bool = False,
    map_units: bool = True,
    numbers_to_digits: bool = True,
) -> str:
    """Level 1. Make two transcripts comparable without hiding real errors.

    Args:
        drop_fillers: remove 'uh'/'um'.  Default False -- fillers are real
            tokens and dropping them inflates your WER improvements.  Turn it
            on only if your reference transcripts omit them (PriMock57 does
            include them; Fareez is inconsistent -- check with
            `python -m sunoasr.data.segment --audit`).
        map_units: fold 'milligrams' -> 'mg'.
        numbers_to_digits: fold 'ten' -> '10'.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", " ")

    # Dotted acronyms BEFORE any period handling: 'b.i.d.' -> 'bid', 'p.r.n.' -> 'prn'.
    text = re.sub(r"\b((?:[a-z]\.){2,})",
                  lambda m: m.group(1).replace(".", ""), text)

    # Transcriber annotations are deleted; everything else inside brackets is
    # REAL SPEECH and only the bracket characters come off.  (An earlier version
    # deleted all bracketed spans and silently ate '(two puffs)'.)
    text = re.sub(
        r"[\[\(<]\s*(?:" + "|".join(_ANNOTATIONS) + r")[a-z ]*\s*[\]\)>]",
        " ", text)
    text = re.sub(r"[\[\]\(\)<>]", " ", text)

    # Digit-group commas BEFORE punctuation strip, or '1,000' becomes '1 000'.
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)

    text = re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", " ", text)   # intra-word hyphen
    text = _PUNCT_KEEP.sub(" ", text)
    text = re.sub(r"(?<=[a-z])\.(?!\d)|(?<=\d)\.(?!\d)", " ", text)  # keep 2.5
    text = _MULTISPACE.sub(" ", text).strip()

    tokens = [t for t in text.split(" ") if t]
    if drop_fillers:
        tokens = [t for t in tokens if t not in _FILLERS]
    if numbers_to_digits:
        tokens = _collapse_number_words(tokens)
    if map_units:
        tokens = [_UNIT_MAP.get(t, t) for t in tokens]
    tokens = [_DRUG_SPELLING.get(t, t) for t in tokens]
    tokens = _fold_conventions(tokens)
    # Split digit-unit fusions: '10mg' -> '10 mg'
    split: list[str] = []
    for t in tokens:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)([a-z%]+)", t)
        if m and (m.group(2) in _UNIT_MAP or m.group(2) in set(_UNIT_MAP.values())):
            split += [m.group(1), _UNIT_MAP.get(m.group(2), m.group(2))]
        else:
            split.append(t)
    return " ".join(split)


# --------------------------------------------------------------------------
# Level 2: atomization
# --------------------------------------------------------------------------

ATOM_SEP = "_"


def atomize(text: str, phrases: Iterable[str]) -> str:
    """Level 2. Join known multi-word phrases into single tokens.

    `phrases` must already be Level-1 normalized.  Longest phrases are matched
    first so 'advair diskus 250' wins over 'advair diskus'.

    >>> atomize("she takes advair diskus daily", ["advair diskus"])
    'she takes advair_diskus daily'
    """
    norm_phrases = sorted({p for p in phrases if p}, key=lambda p: -len(p.split()))
    tokens = text.split()
    out: list[str] = []
    i = 0
    phrase_tokens = [(p.split(), p) for p in norm_phrases]
    while i < len(tokens):
        hit = None
        for ptoks, p in phrase_tokens:
            k = len(ptoks)
            if tokens[i:i + k] == ptoks:
                hit = (p, k)
                break
        if hit:
            out.append(hit[0].replace(" ", ATOM_SEP))
            i += hit[1]
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def deatomize(text: str) -> str:
    """Undo `atomize` -- use before showing a transcript to a human."""
    return text.replace(ATOM_SEP, " ")


def normalize_pipeline(text: str, phrases: Iterable[str] = (), **kw) -> str:
    """Level 1 then Level 2. This is the function every metric should call."""
    return atomize(normalize_for_scoring(text, **kw), phrases)
