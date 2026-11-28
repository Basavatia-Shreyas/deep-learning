"""EDA tables: what medical terms occur, where, and how often Whisper misses them.

Inputs are plain files so every step can be re-run independently:
    manifest (+ splits)          -> utterance table   (utt_frame)
    tags_*.jsonl  (scispaCy)     -> term table        (scispacy_terms)
    lexicon matches              -> term table        (lexicon_terms)
    llm_*.jsonl   (Claude)       -> term table        (llm_terms)
    hyps jsonl (e.g. B0)         -> term recall       (term_recall)

A term table has one row per mention:
    uid, corpus, split, category, term (normalized surface form),
    canonical, source, start, end
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from ..normalize import normalize_for_scoring
from .categories import CATEGORIES, SELECTION_WEIGHTS, STOP_MENTIONS


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def utt_frame(manifest: Path, splits: Path | None = None) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    df["split"] = "unsplit"
    if splits is not None and Path(splits).exists():
        sp = json.loads(Path(splits).read_text())
        where = {e: s for s, encs in sp.items() for e in encs}
        df["split"] = df["encounter_id"].map(where).fillna("unsplit")
    return df


def texts_jsonl(df: pd.DataFrame, out: Path, id_col: str = "uid",
                text_col: str = "text") -> Path:
    """Write {"uid", "text"} lines for the tagger."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for uid, text in zip(df[id_col], df[text_col]):
            fh.write(json.dumps({"uid": str(uid), "text": str(text)}) + "\n")
    return out


def _attach(terms: pd.DataFrame, utts: pd.DataFrame, id_col: str = "uid") -> pd.DataFrame:
    meta = utts[[id_col] + [c for c in ("corpus", "split", "encounter_id") if c in utts]]
    meta = meta.rename(columns={id_col: "uid"})
    out = terms.merge(meta, on="uid", how="inner")
    out["term"] = out["text"].map(lambda t: normalize_for_scoring(t))
    return out[out["term"].str.len() > 0]


def scispacy_terms(tags_path: Path, utts: pd.DataFrame, id_col: str = "uid",
                   min_score: float = 0.0) -> pd.DataFrame:
    rows = []
    for l in open(tags_path, encoding="utf-8"):
        if not l.strip():
            continue
        rec = json.loads(l)
        for s in rec["spans"]:
            # STOP_MENTIONS is applied here too, so editing it takes effect
            # without re-running the tagger.
            if s["score"] >= min_score and s["text"].lower().strip() not in STOP_MENTIONS:
                rows.append({"uid": rec["uid"], "text": s["text"], "category": s["category"],
                             "canonical": s["name"].lower(), "cui": s["cui"],
                             "start": s["start"], "end": s["end"], "source": "scispacy"})
    if not rows:
        return pd.DataFrame(columns=["uid", "text", "category", "canonical", "term", "source"])
    return _attach(pd.DataFrame(rows), utts, id_col)


def lexicon_terms(utts: pd.DataFrame, matcher, id_col: str = "uid",
                  text_col: str = "text") -> pd.DataFrame:
    """Drug-lexicon matches (seed + RxNorm), as medication mentions."""
    rows = []
    for uid, text in zip(utts[id_col], utts[text_col]):
        for name in matcher.names_in(str(text)):
            rows.append({"uid": uid, "text": name, "category": "medication",
                         "canonical": name, "source": "lexicon", "start": -1, "end": -1})
    if not rows:
        return pd.DataFrame(columns=["uid", "text", "category", "canonical", "term", "source"])
    return _attach(pd.DataFrame(rows), utts, id_col)


def llm_terms(rows: list[dict], utts: pd.DataFrame, id_col: str = "uid") -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["uid", "text", "category", "canonical", "term", "source"])
    df = pd.DataFrame(rows)
    df["source"] = "claude"
    return _attach(df, utts, id_col)


def merge_sources(*frames: pd.DataFrame) -> pd.DataFrame:
    """Union of mentions; a (uid, term) found by several sources counts once,
    keeping the first source's category (pass the most trusted first)."""
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if df.empty:
        return df
    src = df.groupby(["uid", "term"])["source"].agg(lambda s: "+".join(sorted(set(s))))
    first = df.drop_duplicates(["uid", "term"]).set_index(["uid", "term"])
    first["sources"] = src
    return first.reset_index()


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def inventory(terms: pd.DataFrame, utts: pd.DataFrame,
              by: tuple[str, ...] = ("corpus", "split")) -> pd.DataFrame:
    """Per group: hours, utterances, mentions per category, mentions per hour,
    and % of utterances with at least one term of each category."""
    by = list(by)
    g = utts.groupby(by)
    base = pd.DataFrame({"hours": g["duration"].sum() / 3600, "utts": g.size()})
    counts = terms.pivot_table(index=by, columns="category", values="uid",
                               aggfunc="count", fill_value=0)
    with_any = terms.drop_duplicates(["uid", "category"]).pivot_table(
        index=by, columns="category", values="uid", aggfunc="count", fill_value=0)
    out = base.join(counts, how="left").fillna(0)
    cats = [c for c in CATEGORIES if c in counts.columns]
    for c in cats:
        out[f"{c}/h"] = out[c] / out["hours"].where(out["hours"] > 0)
        out[f"%utt_{c}"] = 100 * with_any.get(c, 0) / out["utts"]
    out["unique_drugs"] = terms[terms.category == "medication"].groupby(by)["term"].nunique()
    return out.fillna(0).round(2)


def top_terms(terms: pd.DataFrame, category: str, n: int = 25,
              by: str | None = "corpus") -> pd.DataFrame:
    t = terms[terms["category"] == category]
    if by is None:
        return t["term"].value_counts().head(n).rename_axis("term").reset_index(name="count")
    return (t.groupby(by)["term"].value_counts().groupby(level=0).head(n)
            .rename("count").reset_index())


def text_style(utts: pd.DataFrame) -> pd.DataFrame:
    """Transcript conventions per corpus. Stage 1 trains on raw text, so a
    corpus that is all-lowercase-no-punctuation teaches that style."""
    s = utts.copy()
    s["has_upper"] = s["text"].str.contains(r"[A-Z]")
    s["has_punct"] = s["text"].str.contains(r"[.,?!]")
    s["has_digit"] = s["text"].str.contains(r"\d")
    s["words"] = s["text"].str.split().str.len()
    return s.groupby("corpus").agg(utts=("uid", "size"),
                                   pct_cased=("has_upper", "mean"),
                                   pct_punct=("has_punct", "mean"),
                                   pct_digits=("has_digit", "mean"),
                                   words_per_utt=("words", "mean"),
                                   sec_per_utt=("duration", "mean")).round(3)


# --------------------------------------------------------------------------
# term recall against a decoded arm
# --------------------------------------------------------------------------

def term_recall(terms: pd.DataFrame, hyps_path: Path,
                by: tuple[str, ...] = ("corpus", "category")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A reference term counts as recognized if its normalized form appears as
    a whole-word sequence in the normalized hypothesis of the same utterance.

    Returns (summary table, per-mention table). Error rate = 1 - recall.
    This is an entity-level view; it complements the token-level category
    error rates in sunoasr.metrics (it also covers categories those lack)."""
    hyps = {}
    for l in open(hyps_path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            hyps[r["uid"]] = " " + normalize_for_scoring(r.get("hyp", "")) + " "
    t = terms[terms["uid"].isin(hyps)].copy()
    t["hyp"] = t["uid"].map(hyps)
    t["recognized"] = [f" {term} " in h for term, h in zip(t["term"], t["hyp"])]
    g = t.groupby(list(by))["recognized"]
    summary = pd.DataFrame({"mentions": g.size(), "recall_%": 100 * g.mean()})
    summary["error_%"] = 100 - summary["recall_%"]
    return summary.round(1), t


def most_missed(per_mention: pd.DataFrame, category: str, n: int = 20) -> pd.DataFrame:
    t = per_mention[per_mention["category"] == category]
    g = t.groupby("term")["recognized"]
    out = pd.DataFrame({"mentions": g.size(), "missed": g.size() - g.sum()})
    out["miss_%"] = (100 * out["missed"] / out["mentions"]).round(1)
    ex = t[~t["recognized"]].groupby("term")["hyp"].first().str.strip()
    out["example_hyp"] = ex
    return out.sort_values(["missed", "mentions"], ascending=False).head(n)


# --------------------------------------------------------------------------
# annotator agreement
# --------------------------------------------------------------------------

def agreement(a: pd.DataFrame, b: pd.DataFrame, covered_uids: set[str],
              name_a: str = "scispacy", name_b: str = "claude") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mention-level agreement on the utterances both annotators saw.
    Matching key: (uid, normalized term). Per category of annotator B:
    how many of B's terms A also found, and vice versa."""
    a = a[a["uid"].isin(covered_uids)]
    b = b[b["uid"].isin(covered_uids)]
    ka = set(zip(a["uid"], a["term"]))
    kb = set(zip(b["uid"], b["term"]))
    rows = []
    for cat in CATEGORIES:
        sa = set(zip(a.loc[a.category == cat, "uid"], a.loc[a.category == cat, "term"]))
        sb = set(zip(b.loc[b.category == cat, "uid"], b.loc[b.category == cat, "term"]))
        if not sa and not sb:
            continue
        rows.append({"category": cat, f"n_{name_a}": len(sa), f"n_{name_b}": len(sb),
                     "both": len(sa & kb) if sa else 0,
                     f"%{name_b}_found_by_{name_a}": round(100 * len(sb & ka) / max(len(sb), 1), 1),
                     f"%{name_a}_confirmed_by_{name_b}": round(100 * len(sa & kb) / max(len(sa), 1), 1)})
    only_a = a[[k not in kb for k in zip(a["uid"], a["term"])]].assign(found_by=name_a)
    only_b = b[[k not in ka for k in zip(b["uid"], b["term"])]].assign(found_by=name_b)
    disagree = pd.concat([only_a, only_b], ignore_index=True)[
        ["found_by", "uid", "category", "text", "term", "canonical"]]
    return pd.DataFrame(rows), disagree


# --------------------------------------------------------------------------
# misspellings
# --------------------------------------------------------------------------

def misspelling_candidates(utts: pd.DataFrame, lexicon_names: list[str],
                           llm_rows: pd.DataFrame | None = None,
                           max_corpus_count: int = 3, min_len: int = 6,
                           cutoff: float = 86.0) -> pd.DataFrame:
    """Rare tokens that are close to a drug name are probably misspellings
    ("lisonopril"). Plus every term Claude flagged as misspelled."""
    from rapidfuzz import process, fuzz

    counts = Counter(tok for t in utts["text"] for tok in normalize_for_scoring(t).split())
    names = [n for n in lexicon_names if " " not in n and len(n) >= min_len]
    nameset = set(names)
    rows = []
    for tok, c in counts.items():
        if c > max_corpus_count or len(tok) < min_len or tok in nameset or not tok.isalpha():
            continue
        hit = process.extractOne(tok, names, scorer=fuzz.ratio, score_cutoff=cutoff)
        if hit:
            rows.append({"token": tok, "count": c, "closest_drug": hit[0],
                         "similarity": round(hit[1], 1), "source": "fuzzy"})
    if llm_rows is not None and len(llm_rows):
        m = llm_rows[llm_rows["misspelled"] == True]  # noqa: E712
        for (term, canon), n in m.groupby(["term", "canonical"]).size().items():
            rows.append({"token": term, "count": int(n), "closest_drug": canon,
                         "similarity": float("nan"), "source": "claude"})
    if not rows:
        return pd.DataFrame(columns=["token", "count", "closest_drug", "similarity", "source"])
    return pd.DataFrame(rows).sort_values(["source", "count"], ascending=[True, False])


# --------------------------------------------------------------------------
# clip selection for external corpora
# --------------------------------------------------------------------------

def clip_scores(clips: pd.DataFrame, terms: pd.DataFrame,
                weights: dict[str, float] = SELECTION_WEIGHTS) -> pd.DataFrame:
    """Add n_terms, n_medication and a weighted density score per clip.
    `clips` must have clip_id, duration; `terms` is keyed by uid == clip_id."""
    w = terms["category"].map(weights).fillna(0)
    per = terms.assign(w=w).groupby("uid").agg(score=("w", "sum"), n_terms=("term", "size"))
    med = terms[terms.category == "medication"].groupby("uid").size().rename("n_medication")
    out = clips.merge(per, left_on="clip_id", right_index=True, how="left")
    out = out.merge(med, left_on="clip_id", right_index=True, how="left")
    out[["score", "n_terms", "n_medication"]] = out[["score", "n_terms", "n_medication"]].fillna(0)
    out["density"] = out["score"] / out["duration"].clip(lower=1.0)
    return out


def select_clips(scored: pd.DataFrame, target_hours: float, *, min_score: float = 1.0,
                 per_speaker_max_s: float | None = 1800.0,
                 random_fraction: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Densest clips first until `target_hours`, with two guards:
      * `per_speaker_max_s` caps any one speaker (default 30 min), so a few
        prolific speakers do not dominate;
      * `random_fraction` of the budget is spent on random clips that pass no
        density bar, so the model still sees ordinary speech from the corpus
        and the selection is not purely term-driven."""
    budget = target_hours * 3600
    pool = scored[scored["score"] >= min_score].sort_values(
        ["density", "score"], ascending=False)
    rest = scored.drop(pool.index).sample(frac=1.0, random_state=seed)
    chosen, used, spk = [], 0.0, Counter()
    for part, limit in ((pool, budget * (1 - random_fraction)), (rest, budget)):
        for r in part.itertuples():
            if used >= limit:
                break
            s = r.speaker if isinstance(r.speaker, str) else None
            if per_speaker_max_s and s and spk[s] + r.duration > per_speaker_max_s:
                continue
            chosen.append(r.Index)
            used += r.duration
            if s:
                spk[s] += r.duration
    out = scored.loc[chosen].copy()
    out.attrs.update(scored.attrs)
    return out
