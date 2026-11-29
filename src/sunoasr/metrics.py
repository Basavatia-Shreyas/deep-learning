"""Clinical error metrics for ASR.

Why not just WER?
-----------------
WER weights every word identically.  Compare two hypotheses for the reference
"take one hundred mg of metoprolol daily":

    H1: "take 10 mg of metoprolol daily"      -> 1 substitution, WER = 1/7 = 14%
    H2: "take 100 mg of metoprolol uh daily"  -> 1 insertion,    WER = 1/7 = 14%

Identical WER.  H1 is a tenfold dose error; H2 is a filler word.  A metric that
cannot tell those apart cannot support a safety claim, so every number in the
results table is reported per CATEGORY as well as overall.

The five categories
-------------------
    medication   drug names, scored atomically (see normalize.atomize)
    dosage       numbers and units
    negation     no / not / denies / without ...
    laterality   left / right (only when naming a side) / bilateral
    temporal     days / weeks / ago / daily / bid ...

Error rate for a category = (substitutions + deletions on reference tokens of
that category) / (reference tokens of that category).  Insertions are not
attributable to any reference token, so they are reported separately as an
insertion count rather than folded into the rate.

The counterweight
-----------------
`over_correction_rate` is what stops the headline number being gameable.  A
system that simply forces every catalog entry into the output will post an
excellent medication error rate and be clinically useless.  OCR is measured on
the utterances where the reference contains NO catalog entry, which is the only
place a false alarm can be unambiguously identified.  Report the two together
or do not report either.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .normalize import ATOM_SEP

# --------------------------------------------------------------------------
# Category lexicons
# --------------------------------------------------------------------------

NEGATION_CUES = {
    "no", "not", "none", "never", "nor", "neither", "without", "denies",
    "denied", "deny", "negative", "absent", "non", "nothing", "cannot",
    "doesnt", "didnt", "dont", "hasnt", "havent", "isnt", "wasnt", "wont",
    "unremarkable", "free", "ruled",
}
LATERALITY_CUES = {
    "left", "right", "bilateral", "bilaterally", "unilateral", "unilaterally",
    "lefthand", "righthand", "proximal", "distal", "medial", "lateral",
    "ipsilateral", "contralateral",
}
# 'left' / 'right' are laterality only when they name a side. In
# conversation 'right' is mostly a discourse marker ("right, okay", "is that
# right", "all right", "right now") and 'left' is often a verb ("I left
# work"). Counting those made the laterality rate measure transcription style:
# on PriMock57, 126 of the 129 utterances where a fine-tuned model "lost" a
# laterality word lost a "right", and the ones inspected were all discourse
# markers written as "alright". The other cues are unambiguous.
SIDE_WORDS = {"left", "right"}
SIDE_CONTEXT_AFTER = {
    "side", "sided", "hand", "hands", "handed", "arm", "arms", "forearm", "leg", "legs",
    "foot", "feet", "heel", "toe", "toes", "big", "knee", "knees", "hip", "hips",
    "thigh", "calf", "shin", "ankle", "ankles", "ear", "ears", "eye", "eyes",
    "eyelid", "nostril", "cheek", "jaw", "temple", "shoulder", "shoulders",
    "elbow", "elbows", "wrist", "wrists", "finger", "fingers", "thumb", "palm",
    "chest", "breast", "breasts", "lung", "lungs", "rib", "ribs", "kidney",
    "kidneys", "flank", "groin", "buttock", "testicle", "ovary", "tonsil",
    "upper", "lower", "iliac", "lobe", "ventricle", "atrium", "abdomen",
    "quadrant", "back", "neck", "head", "face", "lateral", "medial",
}
SIDE_CONTEXT_BEFORE = {"the", "your", "my", "his", "her", "their", "its"}


def laterality_flags(tokens: Sequence[str]) -> list[bool]:
    """Which tokens are laterality, using one token of context for left/right:
    a body part or 'side' after it ("left knee", "right upper quadrant"), a
    determiner before it ("on the right", "your left"), or the other side word
    next to it ("left and right")."""
    n = len(tokens)
    flags = []
    for i, t in enumerate(tokens):
        if t not in LATERALITY_CUES:
            flags.append(False)
            continue
        if t not in SIDE_WORDS:
            flags.append(True)
            continue
        nxt = tokens[i + 1] if i + 1 < n else ""
        nxt2 = tokens[i + 2] if i + 2 < n else ""
        prv = tokens[i - 1] if i > 0 else ""
        prv2 = tokens[i - 2] if i > 1 else ""
        flags.append(nxt in SIDE_CONTEXT_AFTER or prv in SIDE_CONTEXT_BEFORE
                     or (nxt in ("and", "or") and nxt2 in SIDE_WORDS)
                     or (prv in ("and", "or") and prv2 in SIDE_WORDS))
    return flags


# Categories whose membership depends on neighbouring tokens.
CONTEXT_CATEGORIES: dict[str, Callable[[Sequence[str]], list[bool]]] = {
    "laterality": laterality_flags,
}

TEMPORAL_CUES = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "yesterday", "today",
    "tomorrow", "tonight", "morning", "evening", "night", "ago", "since",
    "daily", "weekly", "monthly", "nightly", "hourly", "bid", "tid", "qid",
    "qd", "qhs", "prn", "po", "ac", "pc", "once", "twice", "thrice",
    "chronic", "acute", "recent", "prior", "previously", "currently",
}
UNIT_TOKENS = {
    "mg", "mcg", "g", "kg", "ml", "l", "unit", "iu", "meq", "%", "degree",
    "puff", "tab", "cap", "mmhg", "mgdl", "mmol", "ng", "mm", "cm", "inch",
    "pound", "pounds", "lb", "lbs", "ounce", "ounces", "oz",
}
_NUMERIC = re.compile(r"^\d+(?:\.\d+)?$|^\d+/\d+$")


def is_numeric(tok: str) -> bool:
    return bool(_NUMERIC.match(tok))


def is_dosage(tok: str) -> bool:
    return is_numeric(tok) or tok in UNIT_TOKENS


def make_is_medication(drug_lexicon: Iterable[str] = ()) -> Callable[[str], bool]:
    """Build a medication-token predicate.

    A token counts as a medication if it is an atomized multi-word phrase
    (contains ATOM_SEP) or appears in `drug_lexicon`.  Pass the union of the
    corpus drug vocabulary and every catalog you present, Level-1 normalized
    and atomized, or you will undercount.
    """
    lex = {d.replace(" ", ATOM_SEP) for d in drug_lexicon}
    def _is_med(tok: str) -> bool:
        return ATOM_SEP in tok or tok in lex
    return _is_med


CATEGORIES: dict[str, Callable[[str], bool]] = {
    "dosage":     is_dosage,
    "negation":   lambda t: t in NEGATION_CUES,
    "laterality": lambda t: t in LATERALITY_CUES,
    "temporal":   lambda t: t in TEMPORAL_CUES,
    # "medication" is injected at call time -- it needs the lexicon.
}

# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Op:
    kind: str          # 'equal' | 'sub' | 'del' | 'ins'
    ref_i: int | None
    hyp_i: int | None
    ref_tok: str | None
    hyp_tok: str | None


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[Op]:
    """Levenshtein alignment with backtrace. Equal cost 0, sub/del/ins cost 1.

    Returns ops in reference order.  Ties are broken sub > del > ins, which
    keeps substitutions attributable to a reference token instead of
    decomposing into a del+ins pair that no category can be charged for.
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j - 1], d[i - 1][j], d[i][j - 1])

    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(Op("equal", i - 1, j - 1, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(Op("sub", i - 1, j - 1, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(Op("del", i - 1, None, ref[i - 1], None))
            i -= 1
        else:
            ops.append(Op("ins", None, j - 1, None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


# --------------------------------------------------------------------------
# Counts
# --------------------------------------------------------------------------

@dataclass
class ErrorCounts:
    """Raw counts. Keep counts, not rates, until the very end.

    Rates do not aggregate: the mean of per-utterance WERs is not the corpus
    WER, and for short utterances the difference is large.  Sum these across
    the corpus and divide once.
    """
    ref_n: int = 0
    sub: int = 0
    dele: int = 0
    ins: int = 0
    equal: int = 0

    def __add__(self, o: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(self.ref_n + o.ref_n, self.sub + o.sub,
                           self.dele + o.dele, self.ins + o.ins,
                           self.equal + o.equal)

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        """Errors over reference length. NaN when the reference is empty.

        NaN, not 0.0 -- an empty reference means "this utterance cannot
        contribute to this category," and zero would silently pull the mean
        down.  Aggregate with `combine`, which ignores empty references.
        """
        return float("nan") if self.ref_n == 0 else self.errors / self.ref_n

    @property
    def attributable_rate(self) -> float:
        """(sub + del) / ref_n -- excludes insertions.

        This is the number to report per category: an insertion has no
        reference token, so it cannot be charged to a category.
        """
        return float("nan") if self.ref_n == 0 else (self.sub + self.dele) / self.ref_n


def combine(counts: Iterable[ErrorCounts]) -> ErrorCounts:
    out = ErrorCounts()
    for c in counts:
        out = out + c
    return out


def count_all(ref: Sequence[str], hyp: Sequence[str],
              predicate: Callable[[str], bool] | None = None, *,
              ref_flags: Sequence[bool] | None = None,
              hyp_flags: Sequence[bool] | None = None) -> ErrorCounts:
    """Count errors, optionally restricted to reference tokens matching `predicate`.

    With a predicate, an insertion counts only if the INSERTED token matches --
    that is how a hallucinated drug name gets caught. `ref_flags`/`hyp_flags`
    (one bool per token) replace the predicate for context-dependent
    categories such as laterality.
    """
    ops = align(ref, hyp)
    c = ErrorCounts()
    flagged = ref_flags is not None and hyp_flags is not None

    def in_ref(op):
        return ref_flags[op.ref_i] if flagged else predicate(op.ref_tok or "")

    def in_hyp(op):
        return hyp_flags[op.hyp_i] if flagged else predicate(op.hyp_tok or "")

    for op in ops:
        if op.kind == "ins":
            if (predicate is None and not flagged) or in_hyp(op):
                c.ins += 1
            continue
        if (predicate is not None or flagged) and not in_ref(op):
            continue
        c.ref_n += 1
        if op.kind == "equal":
            c.equal += 1
        elif op.kind == "sub":
            c.sub += 1
        else:
            c.dele += 1
    return c


# --------------------------------------------------------------------------
# Top-level scoring
# --------------------------------------------------------------------------

@dataclass
class Scored:
    """Per-utterance result. Carries counts so the corpus can be re-aggregated."""
    uid: str
    encounter_id: str
    overall: ErrorCounts
    per_category: dict[str, ErrorCounts] = field(default_factory=dict)
    catalog_false_alarm: bool = False     # output a catalog term the reference lacks
    catalog_negative: bool = False        # reference contains no catalog term
    ref_tokens: tuple[str, ...] = ()
    hyp_tokens: tuple[str, ...] = ()


def score_utterance(
    uid: str,
    encounter_id: str,
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
    *,
    drug_lexicon: Iterable[str] = (),
    catalog: Iterable[str] = (),
) -> Scored:
    """Score one utterance. Inputs must already be normalized AND atomized."""
    is_med = make_is_medication(drug_lexicon)
    cats = dict(CATEGORIES)
    cats["medication"] = is_med

    per_cat = {name: count_all(ref_tokens, hyp_tokens, pred)
               for name, pred in cats.items() if name not in CONTEXT_CATEGORIES}
    for name, flags_fn in CONTEXT_CATEGORIES.items():
        per_cat[name] = count_all(ref_tokens, hyp_tokens,
                                  ref_flags=flags_fn(ref_tokens),
                                  hyp_flags=flags_fn(hyp_tokens))

    cat_atoms = {c.replace(" ", ATOM_SEP) for c in catalog}
    ref_set, hyp_set = set(ref_tokens), set(hyp_tokens)
    negative = not (cat_atoms & ref_set)
    false_alarm = bool((cat_atoms & hyp_set) - ref_set)

    return Scored(
        uid=uid,
        encounter_id=encounter_id,
        overall=count_all(ref_tokens, hyp_tokens),
        per_category=per_cat,
        catalog_negative=negative,
        catalog_false_alarm=false_alarm,
        ref_tokens=tuple(ref_tokens),
        hyp_tokens=tuple(hyp_tokens),
    )


def corpus_report(scored: Sequence[Scored]) -> dict[str, float]:
    """Aggregate counts first, then divide once. Returns the results table row."""
    overall = combine(s.overall for s in scored)
    out: dict[str, float] = {
        "wer": overall.rate,
        "n_utterances": float(len(scored)),
        "n_ref_tokens": float(overall.ref_n),
        "sub": float(overall.sub), "del": float(overall.dele), "ins": float(overall.ins),
    }
    names = sorted({k for s in scored for k in s.per_category})
    for name in names:
        c = combine(s.per_category[name] for s in scored if name in s.per_category)
        out[f"{name}_er"] = c.attributable_rate
        out[f"{name}_n"] = float(c.ref_n)
        out[f"{name}_ins"] = float(c.ins)
    out["over_correction_rate"] = over_correction_rate(scored)
    out["n_catalog_negative"] = float(sum(s.catalog_negative for s in scored))
    return out


def over_correction_rate(scored: Sequence[Scored]) -> float:
    """False-alarm rate on utterances whose reference contains no catalog term.

    Denominator is the negative subset only.  If your evaluation set has no
    negative utterances this returns NaN, which is the correct answer and a
    sign the test set is mis-built -- see `catalog.sampler.p_negative`.
    """
    neg = [s for s in scored if s.catalog_negative]
    if not neg:
        return float("nan")
    return sum(s.catalog_false_alarm for s in neg) / len(neg)


# --------------------------------------------------------------------------
# Confidence intervals
# --------------------------------------------------------------------------

def bootstrap_ci(
    scored: Sequence[Scored],
    statistic: Callable[[Sequence[Scored]], float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    cluster: bool = True,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling ENCOUNTERS not utterances.

    Utterances from one consultation are not independent -- same speakers, same
    acoustics, same drug list.  Resampling utterances treats 30 correlated
    samples as 30 independent ones and produces intervals roughly sqrt(30) too
    narrow, which is how people accidentally claim significance.  `cluster=True`
    resamples at the encounter level.
    """
    rng = random.Random(seed)
    point = statistic(scored)
    if cluster:
        by_enc: dict[str, list[Scored]] = {}
        for s in scored:
            by_enc.setdefault(s.encounter_id, []).append(s)
        groups = list(by_enc.values())
    else:
        groups = [[s] for s in scored]

    if len(groups) < 2:
        return point, float("nan"), float("nan")

    vals: list[float] = []
    k = len(groups)
    for _ in range(n_boot):
        sample: list[Scored] = []
        for _ in range(k):
            sample.extend(groups[rng.randrange(k)])
        v = statistic(sample)
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    vals.sort()
    lo = vals[max(0, int((alpha / 2) * len(vals)) - 1)]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return point, lo, hi


def paired_bootstrap_delta(
    a: Sequence[Scored],
    b: Sequence[Scored],
    statistic: Callable[[Sequence[Scored]], float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Test statistic(b) - statistic(a) on the SAME utterances, paired by uid.

    Use this for every "our method beats the baseline" claim.  Pairing removes
    utterance difficulty from the comparison, which is most of the variance;
    an unpaired test on 500 utterances will usually fail to detect a real
    1-point improvement that the paired test resolves cleanly.

    `p_two_sided` is the fraction of bootstrap deltas on the opposite side of
    zero, doubled. It is a rough screen, not a substitute for a pre-registered
    test, and it cannot rescue an under-powered comparison.
    """
    by_uid_a = {s.uid: s for s in a}
    by_uid_b = {s.uid: s for s in b}
    shared = sorted(set(by_uid_a) & set(by_uid_b))
    if len(shared) < 2:
        raise ValueError(
            f"need >=2 shared uids, got {len(shared)}; "
            "are both systems scored on the same manifest?")

    enc: dict[str, list[str]] = {}
    for uid in shared:
        enc.setdefault(by_uid_a[uid].encounter_id, []).append(uid)
    groups = list(enc.values())

    point = statistic([by_uid_b[u] for u in shared]) - statistic([by_uid_a[u] for u in shared])
    rng = random.Random(seed)
    deltas: list[float] = []
    k = len(groups)
    for _ in range(n_boot):
        uids: list[str] = []
        for _ in range(k):
            uids.extend(groups[rng.randrange(k)])
        va = statistic([by_uid_a[u] for u in uids])
        vb = statistic([by_uid_b[u] for u in uids])
        if not (math.isnan(va) or math.isnan(vb)):
            deltas.append(vb - va)
    if not deltas:
        return {"delta": point, "lo": float("nan"), "hi": float("nan"),
                "p_two_sided": float("nan")}
    deltas.sort()
    lo = deltas[max(0, int((alpha / 2) * len(deltas)) - 1)]
    hi = deltas[min(len(deltas) - 1, int((1 - alpha / 2) * len(deltas)))]
    n_opposite = sum(1 for d in deltas if (d >= 0) != (point >= 0))
    return {"delta": point, "lo": lo, "hi": hi,
            "p_two_sided": min(1.0, 2.0 * n_opposite / len(deltas))}


# Ready-made statistics to hand to the bootstrap functions.
def stat_wer(xs: Sequence[Scored]) -> float:
    return combine(x.overall for x in xs).rate

def stat_category(name: str) -> Callable[[Sequence[Scored]], float]:
    def _f(xs: Sequence[Scored]) -> float:
        return combine(x.per_category[name] for x in xs
                       if name in x.per_category).attributable_rate
    return _f

stat_over_correction = over_correction_rate


def error_table(scored: Sequence[Scored], top: int = 25) -> list[tuple[str, str, int]]:
    """Most frequent (reference, hypothesis) confusions. Read this before plotting.

    Every surprising result in this project will be explained by this table.
    Run it on the Stage-1 baseline before you build the adapter.
    """
    c: Counter[tuple[str, str]] = Counter()
    for s in scored:
        for op in align(s.ref_tokens, s.hyp_tokens):
            if op.kind == "sub":
                c[(op.ref_tok or "", op.hyp_tok or "")] += 1
            elif op.kind == "del":
                c[(op.ref_tok or "", "<del>")] += 1
            elif op.kind == "ins":
                c[("<ins>", op.hyp_tok or "")] += 1
    return [(r, h, n) for (r, h), n in c.most_common(top)]
