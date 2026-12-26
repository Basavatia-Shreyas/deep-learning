"""Kazi et al. psychiatry sessions (Zenodo 4279041, CC BY 4.0): machine draft -> hand-checked rows.

The corpus has no verified transcript, so the text here starts as Deepgram Nova-3 output and is
NOT ground truth. `draft` writes one sheet per session to data/testset/kazi_to_check/. A person
listens, corrects `text` and marks `checked`: `y` is verified, `x` cannot be made out. `c` means an AI
corrected or confirmed the text from the script, Google's version and context WITHOUT hearing it.
`testsets build` takes `y` and `c`; `c` clips carry the flag `not_heard` so they can be left out.

Checking is done with flashcards (kazi_cards.py): one card per row that has a medical term or is
marked high priority, then a random sample of the other rows to estimate how many terms both
recognisers missed.

    python -m sunoasr.data.kazi draft      # never overwrites a sheet that has been worked on
    python -m sunoasr.data.kazi cards      # card list and audio clips
    python -m sunoasr.data.kazi focus      # put likely drug-name and spelling mistakes first
    python3 src/sunoasr/data/kazi_cards.py # open the flashcards
    python -m sunoasr.data.kazi status
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

from ..normalize import normalize_for_scoring
from .segment import Utt

RAW = Path("data/raw/kazi")
SHEETS = Path("data/testset/kazi_to_check")
ROLE = {0: "doctor", 1: "patient"}          # checked in all 71 sessions
COLS = ["row", "start", "end", "speaker", "priority", "checked", "text", "google_differs"]
MAX_S = 29.0
CLIPS = RAW / "clips"
SPOT_CHECK = 100


def _pieces(words: list[dict]) -> list[list[dict]]:
    """Split at the longest pause until every piece fits in one 30 s window."""
    if words[-1]["end"] - words[0]["start"] <= MAX_S or len(words) < 2:
        return [words]
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(len(words) - 1)]
    mid = (len(words) - 1) / 2
    cut = max(range(len(gaps)), key=lambda i: (round(gaps[i], 1), -abs(i - mid))) + 1
    return _pieces(words[:cut]) + _pieces(words[cut:])


def rows_from_deepgram(d: dict, gap: float = 1.5) -> list[dict]:
    """Utterances in time order; one speaker's neighbours are joined if nobody spoke between."""
    joined: list[tuple[int, list[dict]]] = []
    for u in sorted(d["results"]["utterances"], key=lambda u: u["start"]):
        if (joined and joined[-1][0] == u["channel"]
                and u["start"] - joined[-1][1][-1]["end"] <= gap
                and u["end"] - joined[-1][1][0]["start"] <= MAX_S):
            joined[-1][1].extend(u["words"])
        else:
            joined.append((u["channel"], list(u["words"])))
    out = []
    for ch, words in joined:
        for p in _pieces(words):
            out.append({"channel": ch, "start": max(0.0, p[0]["start"] - 0.1),
                        "end": p[-1]["end"] + 0.1, "words": p,
                        "text": " ".join(" ".join(w["punctuated_word"] for w in p)
                                         .replace("...", " ").split())})
    return sorted(out, key=lambda r: r["start"])


def _google_diffs(rows: list[dict], google: str) -> dict[int, list[str]]:
    """row index -> 'deepgram words > google words' where the two recognisers disagree."""
    toks = [(w, i) for i, r in enumerate(rows) for w in normalize_for_scoring(
        r["text"], drop_fillers=True).split()]
    other = normalize_for_scoring(google, drop_fillers=True).split()
    out: dict[int, list[str]] = {}
    for op, a, b, c, e in SequenceMatcher(None, [t[0] for t in toks], other,
                                          autojunk=False).get_opcodes():
        if op != "equal" and toks:
            i = toks[min(a, len(toks) - 1)][1]
            out.setdefault(i, []).append(
                f"{' '.join(t[0] for t in toks[a:b]) or '-'} > {' '.join(other[c:e][:25]) or '-'}")
    return out


def _split_channels(session: str) -> None:
    import soundfile as sf
    out = RAW / "audio_split"
    paths = {ch: out / f"{session}_{role}.flac" for ch, role in ROLE.items()}
    if all(p.exists() for p in paths.values()):
        return
    out.mkdir(exist_ok=True)
    a, sr = sf.read(RAW / "audio" / f"{session}.flac", dtype="int16")
    for ch, p in paths.items():
        tmp = p.with_suffix(".tmp")
        sf.write(tmp, a[:, ch], sr, format="FLAC")
        tmp.replace(p)


def read_sheet(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _started(path: Path) -> bool:
    return path.exists() and any(r["checked"].strip() for r in read_sheet(path))


def draft_session(path: Path, matcher) -> dict:
    s = path.stem
    _split_channels(s)
    rows = rows_from_deepgram(json.loads(path.read_text()))
    google = json.loads(next((RAW / "transcripts" / "transcribed").rglob(f"{s}*")).read_text())
    diffs: dict[int, list[str]] = {}
    for ch in ROLE:
        idx = [i for i, r in enumerate(rows) if r["channel"] == ch]
        text = " ".join(x for t in google if t["speaker"] == ch + 1 for x in t["dialogue"])
        for k, v in _google_diffs([rows[i] for i in idx], text).items():
            diffs[idx[k]] = v
    n_terms = n_high = 0
    sheet = []
    for i, r in enumerate(rows):
        d = diffs.get(i, [])
        terms = matcher.names_in(normalize_for_scoring(r["text"]))
        n_terms += len(terms)
        if any(matcher.names_in(side) for x in d for side in x.split(" > ")) or (
                terms and min(w["confidence"] for w in r["words"]) < 0.6):
            pri = "high"
        elif d or min(w["confidence"] for w in r["words"]) < 0.6:
            pri = "medium"
        else:
            pri = "low"
        n_high += pri == "high"
        sheet.append([i, f"{r['start']:.2f}", f"{r['end']:.2f}", ROLE[r["channel"]], pri, "",
                      r["text"], " | ".join(d)])
    out = SHEETS / f"{s}.tsv"
    if not _started(out):
        with open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(COLS)
            w.writerows(sheet)
    speech = sum(r["end"] - r["start"] for r in rows) / 60
    return {"session": s, "minutes": round(rows[-1]["end"] / 60, 1), "speech": speech,
            "rows": len(rows), "high_priority_rows": n_high, "draft_term_mentions": n_terms}


def draft() -> None:
    from ..catalog.lexicon import DrugMatcher, load_lexicon
    matcher = DrugMatcher(load_lexicon(Path("data/lexicons/terms_v2.tsv")))
    SHEETS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        info = list(ex.map(lambda p: draft_session(p, matcher),
                           sorted((RAW / "deepgram").glob("*.json"))))
    info.sort(key=lambda r: -r["draft_term_mentions"] / r["minutes"])
    total = mins = 0
    with open(SHEETS / "_order.tsv", "w", encoding="utf-8") as fh:
        cols = ["session", "minutes", "rows", "high_priority_rows", "draft_term_mentions"]
        fh.write("\t".join(cols + ["cumulative_hours", "cumulative_mentions"]) + "\n")
        for r in info:
            total += r["draft_term_mentions"]
            mins += r["minutes"]
            fh.write("\t".join([str(r[c]) for c in cols] + [f"{mins / 60:.1f}", str(total)]) + "\n")
    print(len(info), "sessions,", sum(r["rows"] for r in info), "rows,", total, "draft mentions")


def _cut(session: str, cards: list[dict], pad: float = 0.3, around: float = 8.0) -> None:
    """<id>.flac is the speaker alone; <id>_context.flac is both voices with 8 s either side."""
    import soundfile as sf
    a, sr = sf.read(RAW / "audio" / f"{session}.flac", dtype="float32")
    for c in cards:
        ch = 0 if c["speaker"] == "doctor" else 1
        for name, x, p in ((c["id"], a[:, ch], pad), (c["id"] + "_context", a.mean(axis=1), around)):
            out = CLIPS / f"{name}.flac"
            if not out.exists():
                tmp = out.with_suffix(".tmp")
                sf.write(tmp, x[max(0, int((c["start"] - p) * sr)):int((c["end"] + p) * sr)], sr,
                         format="FLAC")
                tmp.replace(out)


def cards() -> None:
    from ..catalog.lexicon import DrugMatcher, load_lexicon
    if (SHEETS / "_cards.json").exists() and any(_started(p) for p in SHEETS.glob("D*.tsv")):
        raise SystemExit("checking has started; keeping the existing cards")
    matcher = DrugMatcher(load_lexicon(Path("data/lexicons/terms_v2.tsv")))
    with open(SHEETS / "_order.tsv", encoding="utf-8") as fh:
        order = [r["session"] for r in csv.DictReader(fh, delimiter="\t")]
    main, rest = [], []
    for s in order:
        for r in read_sheet(SHEETS / f"{s}.tsv"):
            terms = matcher.names_in(normalize_for_scoring(r["text"]))
            card = {"id": f"{s}_{int(r['row']):04d}", "session": s, "row": int(r["row"]),
                    "speaker": r["speaker"], "start": float(r["start"]), "end": float(r["end"]),
                    "priority": r["priority"], "terms": sorted(set(terms)), "deck": "terms"}
            (main if terms or r["priority"] == "high" else rest).append(card)
    keep = {c["id"] for c in random.Random(0).sample(rest, SPOT_CHECK)}
    deck = main + [{**c, "deck": "spot_check"} for c in rest if c["id"] in keep]
    CLIPS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda s: _cut(s, [c for c in deck if c["session"] == s]), order))
    (SHEETS / "_cards.json").write_text(json.dumps(deck, indent=0) + "\n", encoding="utf-8")
    print(len(main), "cards +", len(keep), "spot checks,",
          round(sum(c["end"] - c["start"] for c in deck) / 3600, 1), "h")


# Everyday words that the medication list also contains; nobody needs to re-hear these.
_PLAIN = {"cocaine", "caffeine", "marijuana", "painkillers", "pain killers", "antidepressants",
          "antidepressant", "steroid", "steroids", "adrenaline", "vaccines", "electrolytes",
          "stimulant", "shots", "antidote", "copper", "multi vitamin", "multivitamin",
          "blood thinner", "bronchodilator"}
_EXTRA_DRUGS = {"vicodin", "nyquil", "maois", "ssri"}         # real, but not in the term list
# Real words, slang and names that no dictionary here has; reviewed by reading every flagged row.
_FINE = set("""
    doesn wouldn couldn shouldn weren sorta beardy hypervigilance hypervigilant stupider squeakiness
    neuropsych neuropsychologists puking whined recurrently counterfactuals hungover uploaded cubby
    drudging overscheduled postdoc shahirazade hamden inhabitable packable cowtow yovon iovani
    peeing ideations offhandedly inputting expectantly trajectories chesire giargio francio
    exhaling bracketing floppiness bootstrapped camelia sandwiching jessa decompensated horribleized
    catastrophized catastrophizing destress forgoed dalek arizia arresia arezia arasia wizcon scifi
    anythinged chronicity curatorship illogically challah ditzy formatted biomechanics friending
    nonsexual misestimating flitted domehold dumbass breanne subareas unpredicted precipitants
    slacking lowness anglophone frenching messiness facebook representatively ritualizing buzzier
    boohoo goddaughter texted separatedness kristiva artuk spooning snorkeling malely headachy
    novelish shitload overthinking clicky schooly berto confrontationally skype ajuba scrumptiously
    ragging rhythmical meowing comiko payees deflection flatlining zonked aloneness vestry vistree
    shithole reenacting roomed premenopause assistantship avoidant decompress decompressing vinyasa
    ablation overacting shamura genoviv claustrophobically dissociated workwise playtime
    """.split())
# In a dictionary, but the script or Google has a different, medical word there.
_LISTEN = {"conjunctional", "associative", "monophilic", "dystonic", "psychologic", "suicidally"}
# Found by comparing every row with the script and Google and reading the differences:
# (words to highlight, script). Asked again even if already checked, until answered after _ASKED.
_ASKED = "2026-12-26T01:42:00"
_ALSO_ASK = {
    "D0424-S2-T06_0003": ("on lexapro", "switching off Lexapro, and onto Celexa"),
    "D0420-S1-T04_0050": ("responsive prevention", "exposure and response prevention"),
    "D0422-S4-T02_0212": ("ditzy", "dizzy"),
    "D0420-S1-T05_0093": ("struggling", "starting to tackle this"),
    "D0420-S2-T01_0060": ("that of one", "that October-ish one of the generic producers"),
    "D0422-S4-T02_0150": ("unbearable", "less than bearable"),
}
_NOT_DRUGS = {"tums", "avoca", "butrans", "night nurse", "heroin"}      # Google mishearings
_FIRST = {"c": "k", "k": "c", "s": "c", "f": "p", "e": "a", "a": "e", "z": "x", "x": "z"}


class Suspects:
    """Finds words that are probably misspelled or misheard, above all drug names."""

    def __init__(self, entries, dictionary: set[str]):
        from ..catalog.lexicon import DrugMatcher
        meds = [e for e in entries if e.category == "medication" and e.name not in _PLAIN]
        self.matcher = DrugMatcher(meds)
        self.known = {w for e in entries for w in e.name.split()} | _EXTRA_DRUGS
        self.conditions = DrugMatcher([e for e in entries if e.category == "condition"])
        self.dictionary = dictionary
        self.single = [e.name for e in meds if " " not in e.name and len(e.name) > 4]

    def odd(self, w: str) -> bool:
        if w in _LISTEN or w in _FINE:
            return w in _LISTEN
        return (len(w) > 4 and w.isalpha() and w not in self.dictionary and w not in self.known
                and w.rstrip("s") not in self.dictionary)

    def drug_like(self, w: str) -> str | None:
        """The drug a misspelled word resembles."""
        if not self.odd(w):
            return None
        first = {w[0], _FIRST.get(w[0], w[0])}
        best = max(((SequenceMatcher(None, w, n).ratio(), n) for n in self.single
                    if n[0] in first and abs(len(n) - len(w)) < 4), default=(0, ""))
        return best[1] if best[0] >= 0.8 else None

    def drugs(self, text: str) -> set[str]:
        return set(self.matcher.names_in(text)) | (set(text.split()) & _EXTRA_DRUGS)

    def session(self, rows: list[dict], script: str) -> dict[int, dict]:
        """row -> {why, suspect: words to highlight, script: what the script has there}"""
        toks = [(w, i) for i, r in enumerate(rows)
                for w in normalize_for_scoring(r["text"], drop_fillers=True).split()]
        words = [t[0] for t in toks]
        other = normalize_for_scoring(script, drop_fillers=True).split()
        diffs: dict[int, list[tuple[str, str, str]]] = {}
        for op, a, b, c, d in SequenceMatcher(None, words, other, autojunk=False).get_opcodes():
            if op == "replace" and b - a <= 12 and d - c <= 12:
                for i in {toks[k][1] for k in range(a, b)}:
                    diffs.setdefault(i, []).append(
                        (" ".join(w for w, j in toks[a:b] if j == i), " ".join(other[c:d]), "script"))
        for i, r in enumerate(rows):
            for x in r["google_differs"].split(" | "):
                if " > " in x:
                    diffs.setdefault(i, []).append((*x.split(" > ", 1), "google"))
        out: dict[int, dict] = {}
        for i, r in enumerate(rows):
            text = normalize_for_scoring(r["text"], drop_fillers=True)
            tw = text.split()
            have, mine = self.drugs(text), diffs.get(i, [])
            suspect, hint, why = [], [], ""
            for ours, theirs, who in mine:
                if (who == "script" and set(self.conditions.names_in(theirs))
                        - set(self.conditions.names_in(text)) and len(theirs.split()) <= 4):
                    why, suspect, hint = "odd_word", suspect + [ours], hint + [theirs]
                if self.drugs(theirs) - have - _NOT_DRUGS and (who == "script" or len(theirs.split()) <= 8):
                    why = "drug"
                    if ours != "-":
                        suspect.append(ours)
                    if who == "script":
                        hint.append(theirs)
            for k, w in enumerate(tw):
                if not self.odd(w) or (k + 1 < len(tw) and tw[k + 1].startswith(w[:5])):
                    continue                                    # false starts: "catas catastrophized"
                near = [d for d in mine if w in d[0].split()]
                by_script = [d for d in near if d[2] == "script"]
                if any(w in d[1].replace(" ", "") for d in by_script or near):
                    continue                                    # only spacing: "stepdad", "step dad"
                if self.drug_like(w):
                    why = "drug"
                elif near:
                    why = why or "odd_word"
                else:
                    continue
                suspect.append(w)
                hint += [d[1] for d in near if d[2] == "script"]
            if not why and have:
                why = "drug_name"
            if why:
                out[i] = {"why": why, "suspect": list(dict.fromkeys(suspect)),
                          "script": " / ".join(dict.fromkeys(hint))}
        return out


def _too_quick(cards: dict[str, dict]) -> set[str]:
    """Cards answered in less time than the clip lasts at the fastest speed (3x)."""
    from datetime import datetime
    log = [x for x in map(json.loads, (SHEETS / "_log.jsonl").read_text().splitlines())
           if x.get("by") != "ai"]
    out: set[str] = set()
    for a, b in zip(log, log[1:]):
        c = cards.get(b["id"])
        if not c:
            continue
        took = (datetime.fromisoformat(b["time"]) - datetime.fromisoformat(a["time"])).total_seconds()
        (out.add if took < (c["end"] - c["start"]) / 3 - 1 else out.discard)(b["id"])
    return out


def focus() -> None:
    """Put doubtful drug names and garbled words first, from every row of every session."""
    import re
    import time
    from pypdf import PdfReader

    from ..catalog.lexicon import load_lexicon
    english = Path("/usr/share/dict/words")
    names = RAW.parent / "nltk_data" / "corpora" / "cmudict" / "cmudict"
    find = Suspects(load_lexicon(Path("data/lexicons/terms_v2.tsv")),
                    {x.split()[0].lower() for x in names.read_text(encoding="latin-1").splitlines()}
                    | set(english.read_text().lower().split() if english.exists() else ()))
    path = SHEETS / "_cards.json"
    cards = {c["id"]: {k: v for k, v in c.items() if k not in ("why", "suspect", "script", "recheck")}
             for c in json.loads(path.read_text())}
    for c in cards.values():
        if c["deck"] == "focus":
            c["deck"] = c.pop("was", "focus")
    quick, now = _too_quick(cards), time.strftime("%Y-%m-%dT%H:%M:%S")
    first: list[dict] = []
    answered = {x["id"]: x["time"] for x in map(json.loads, (SHEETS / "_log.jsonl").read_text()
                                                .splitlines()) if x.get("by") != "ai"}
    for p in sorted(SHEETS.glob("D*.tsv")):
        pdf = PdfReader(RAW / "transcripts" / "source" / f"{p.stem}.pdf")
        script = re.sub(r"\b[A-Z][A-Za-z ]{2,20}:|\[[^\]]*\]", " ",
                        "\n".join(x.extract_text() or "" for x in pdf.pages))
        rows = read_sheet(p)
        found = find.session(rows, script)
        for key, (words, theirs) in _ALSO_ASK.items():
            if key.startswith(p.stem) and answered.get(key, "") < _ASKED:
                found[int(key[-4:])] = {"why": "drug" if "lexapro" in words else "odd_word",
                                        "suspect": [words], "script": theirs}
        for i, f in found.items():
            r, key = rows[i], f"{p.stem}_{int(rows[i]['row']):04d}"
            done = bool(r["checked"].strip())
            ask = key in _ALSO_ASK and answered.get(key, "") < _ASKED
            if not ask and (f["why"] == "drug_name" or r["checked"].strip().lower() == "c"
                    or done and key not in quick):
                continue
            c = cards.get(key) or {"id": key, "session": p.stem, "row": int(r["row"]),
                                   "speaker": r["speaker"], "start": float(r["start"]),
                                   "end": float(r["end"]), "priority": r["priority"], "terms": []}
            c = {**c, **f, "was": c.get("deck", "focus"), "deck": "focus"}
            if done:
                c["recheck"] = _ASKED if ask else now     # shown again until answered after this
            first.append(c)
    first.sort(key=lambda c: ["drug", "odd_word", "drug_name"].index(c["why"]))
    CLIPS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        todo = {c["session"] for c in first if not (CLIPS / f"{c['id']}_context.flac").exists()}
        list(ex.map(lambda s: _cut(s, [c for c in first if c["session"] == s]), todo))
    ids = {c["id"] for c in first}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(first + [c for c in cards.values()
                                    if c["id"] not in ids and c["deck"] != "focus"], indent=0) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    from collections import Counter
    print(len(first), "cards", Counter((c["why"], "again" if "recheck" in c else "new") for c in first),
          round(sum(c["end"] - c["start"] for c in first) / 60), "min")


def all_turns(session: str) -> list[dict]:
    """The whole session for records and de-duplication; `verified` says which turns were checked."""
    return [{"speaker": r["speaker"], "text": r["text"].strip(),
             "verified": r["checked"].strip().lower() == "y"}
            for r in read_sheet(SHEETS / f"{session}.tsv")
            if r["checked"].strip().lower() != "x" and r["text"].strip()]


def checked_utts(speakers: dict[str, str]) -> list[Utt]:
    """Rows a person has verified, plus rows corrected without hearing (flag `not_heard`)."""
    out: list[Utt] = []
    for path in sorted(SHEETS.glob("D*.tsv")):
        rows = read_sheet(path)
        enc = f"kazi_{path.stem}"
        for r in rows:
            mark = r["checked"].strip().lower()
            if mark not in ("y", "c") or not r["text"].strip():
                continue
            s, e = float(r["start"]), float(r["end"])
            out.append(Utt(uid=f"{enc}_{r['speaker']}_{int(r['row']):04d}", encounter_id=enc,
                           corpus="kazi", start=s, end=e, duration=round(e - s, 3),
                           audio_path=str(RAW / "audio_split" / f"{path.stem}_{r['speaker']}.flac"),
                           speaker=r["speaker"], text=r["text"].strip(),
                           flags=["accent_unverified"] + (["not_heard"] if mark == "c" else []), accent="US",
                           speaker_id=speakers.get(f"{enc}|{r['speaker']}", f"{enc}_{r['speaker']}")))
    return out


def status() -> None:
    from ..catalog.lexicon import DrugMatcher, load_lexicon
    matcher = DrugMatcher(load_lexicon(Path("data/lexicons/terms_v2.tsv")))
    deck = json.loads((SHEETS / "_cards.json").read_text())
    rows = {(p.stem, int(r["row"])): r for p in SHEETS.glob("D*.tsv") for r in read_sheet(p)}
    for name in ("focus", "terms", "spot_check"):
        rs = [rows[c["session"], c["row"]] for c in deck if c["deck"] == name]
        ok = [r for r in rs if r["checked"].strip().lower() in ("y", "c")]
        bad = sum(r["checked"].strip().lower() == "x" for r in rs)
        terms = [len(matcher.names_in(normalize_for_scoring(r["text"]))) for r in ok]
        print(f"{name}: {len(ok) + bad}/{len(rs)} done, {bad} unclear, {sum(terms)} term mentions")
        if name == "spot_check" and ok:
            print(f"  rows with a term both recognisers missed: {sum(t > 0 for t in terms)}/{len(ok)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "cards", "focus", "status"])
    {"draft": draft, "cards": cards, "focus": focus, "status": status}[ap.parse_args().step]()
