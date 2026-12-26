"""Real-speech test and dev sets, in the same manifest format as `segment.py`.

    python -m sunoasr.data.testsets afrispeech-text   # transcripts -> D:/P: text for the aligner
    python -m sunoasr.data.testsets build             # manifest, splits, hand-off files
    python -m sunoasr.catalog.testset_records         # patient records (after build)

Sources: Fareez (test split only), PriMock57, Eka Care, AfriSpeech-Dialog (medical
conversations). Never add MultiMed, MeDial-Speech, AfriSpeech-200, ACI-Bench, MTS-Dialog or
LibriSpeech here: they are training data. No synthetic speech.

Each row is an ordinary `Utt` plus `accent` (US, UK, Indian, African, other) and `speaker_id`.
Speakers never cross test and dev; see `split_encounters`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..normalize import normalize_for_scoring
from .kazi import all_turns as kazi_all_turns
from .kazi import checked_utts as kazi_checked_utts
from .segment import Utt, segment_fareez_aligned, segment_primock

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")
HANDOFF = Path("data/testset")
BANNED = ("multimed", "medial", "afrispeech_200", "aci_bench", "mts_dialog", "librispeech",
          "syn_med")

# --------------------------------------------------------------------------
# AfriSpeech-Dialog
# --------------------------------------------------------------------------

_STAMP = re.compile(r"\[?-?\d{0,2}:-?\d{1,3}:-?\d{1,3}(?::-?\d{1,3}:-?\d{1,3})?")
_SPK = re.compile(r"\[?\s*Speaker\s*([0-9A-Z])\s*(?:\]?\s*:|\]\s*;)", re.I)


def afrispeech_turns(transcript: str) -> list[tuple[str, str]]:
    """[(speaker label, text)] with timestamps removed.

    The timestamps are second-resolution at best and absent from some files, so they are
    dropped and the words are force-aligned instead, exactly as for Fareez.
    """
    text = _STAMP.sub("\n", transcript.replace('""', '"'))
    parts = _SPK.split(text)
    turns: list[tuple[str, str]] = []
    for label, body in zip(parts[1::2], parts[2::2]):
        body = re.sub(r"\s+", " ", body).strip().strip(";[ ").strip()
        if body.count('"') % 2:                     # stray CSV quote
            body = body.rstrip('"').strip() if body.endswith('"') else body
        if body:
            turns.append((label.upper(), body))
    return turns


def doctor_label(turns: list[tuple[str, str]]) -> str:
    """The doctor is the speaker who asks the questions."""
    q: Counter[str] = Counter()
    for label, body in turns:
        q[label] += body.count("?")
    return q.most_common(1)[0][0]


def afrispeech_rows(root: Path = RAW / "afrispeech_dialog"):
    import pandas as pd
    d = pd.read_csv(root / "metadata.csv")
    return d[d.domain == "medical"].reset_index(drop=True)


def write_afrispeech_text(out: Path = INTERIM / "afrispeech_dialog_txt") -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = afrispeech_rows()
    for r in rows.itertuples():
        turns = afrispeech_turns(r.transcript)
        doc = doctor_label(turns)
        (out / f"{Path(r.file_name).stem}.txt").write_text(
            "\n".join(f"{'D' if s == doc else 'P'}: {t}" for s, t in turns) + "\n",
            encoding="utf-8")
    return len(rows)


# --------------------------------------------------------------------------
# Eka Care
# --------------------------------------------------------------------------

# Romanised Hindi function words; Eka's demo conversations switch language mid-clip.
_HINDI = {"hai", "hain", "karte", "karna", "nahi", "aap", "aapko", "aapne", "kab", "kya", "yeh",
          "ki", "ko", "ek", "hua", "theek", "samajh", "gaya", "mein", "baaki", "bola", "se"}


def is_code_switched(text: str) -> bool:
    if any("\u0900" <= c <= "\u0d7f" for c in text):       # Indic scripts
        return True
    return sum(w in _HINDI for w in re.findall(r"[a-z]+", text.lower())) >= 2


def anon(value: str) -> str:
    """Eka publishes staff e-mail addresses as speaker names; never copy them."""
    return hashlib.sha256(value.encode()).hexdigest()[:10]


def eka_utts(src: Path = RAW / "eka", audio_dir: Path = RAW / "eka" / "audio") -> list[Utt]:
    """English clips. Conversations: one encounter per session. Read speech: one per speaker."""
    import pyarrow.parquet as pq

    from .external import decode_bytes, to_flac

    out: list[Utt] = []
    seen_audio: set[str] = set()
    seen_conv: set[tuple[str, float]] = set()
    stats: Counter[str] = Counter()
    for f in sorted((src / "en").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            conv = r["recording_context"] == "conversation"
            text = " ".join(r["text"].split())
            key = (text, round(r["duration"], 2))
            if r["md5_audio"] in seen_audio or (conv and key in seen_conv):
                stats["drop_duplicate"] += 1
                continue
            seen_audio.add(r["md5_audio"])
            seen_conv.add(key)
            if is_code_switched(text):
                stats["drop_not_english"] += 1
                continue
            if conv:
                sid = r["session_id"].lower().removeprefix("ce-").replace("-", "")[:12]
                enc, spk = f"eka_conv_{sid}", f"eka_unknown_{sid}"
                flags = ["conversation", "speaker_unlabelled"]
            else:
                spk = f"eka_{anon(r['speaker'])}"
                enc, flags = f"eka_read_{anon(r['speaker'])}", ["read_speech"]
                if r["recording_context"] == "narration_entity":
                    flags.append("isolated_terms")          # read by Eka staff
            uid = f"{enc}_{r['md5_audio'][:10]}"
            path = audio_dir / f"{uid}.flac"
            if path.exists():
                import soundfile as sf
                dur = sf.info(str(path)).duration
            else:
                dur = to_flac(*decode_bytes(r["audio"]), path)
            if not 0.3 <= dur <= 30.0:
                stats["drop_duration"] += 1
                path.unlink()
                continue
            out.append(Utt(uid=uid, encounter_id=enc, corpus="eka", audio_path=str(path),
                           start=0.0, end=round(dur, 3), duration=round(dur, 3),
                           speaker="other", text=text, flags=flags,
                           accent="Indian", speaker_id=spk))
            stats["kept"] += 1
    print("eka:", dict(stats))
    return out


# --------------------------------------------------------------------------
# Conversations with doctor and patient turns
# --------------------------------------------------------------------------

def _tag(utts: list[Utt], accent: str, speakers: dict[str, str]) -> list[Utt]:
    """speakers maps "<encounter_id>|<role>" to a voice (the "id" part of speakers.json)."""
    for u in utts:
        u.accent = accent
        u.speaker_id = speakers.get(f"{u.encounter_id}|{u.speaker}",
                                    f"{u.encounter_id}_{u.speaker}")
    return utts


def conversation_utts(speakers: dict[str, str]) -> list[Utt]:
    primock = _tag(segment_primock(RAW / "primock57"), "UK", speakers)
    fareez = _tag(segment_fareez_aligned(INTERIM / "fareez_align"), "other", speakers)
    afri = segment_fareez_aligned(INTERIM / "afrispeech_dialog_align")
    short: dict[str, str] = {}
    for u in afri:                                  # file stems are three joined hashes
        stem = u.encounter_id.removeprefix("fareez_")
        enc = short.setdefault(stem, f"afrispeech_dialog_{stem.split('-')[0]}")
        u.uid = u.uid.replace(u.encounter_id, enc)
        u.encounter_id, u.corpus = enc, "afrispeech_dialog"
    if len(set(short.values())) != len(short):
        raise ValueError("AfriSpeech-Dialog short ids collide")
    return primock + fareez + _tag(afri, "African", speakers)


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------

def speaker_components(utts: list[Utt], groups: dict[str, str] | None = None) -> list[set[str]]:
    """Encounters joined whenever they share a speaker, or a similar-voice group if given.

    `speaker_id` uses a tight voice threshold; `groups` ("group" in speakers.json) a loose one,
    so two recordings of one person that got different ids still stay on the same side.
    """
    voice = groups or {}
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in utts:
        parent[find(f"e:{u.encounter_id}")] = find(f"s:{u.corpus}:{u.speaker_id}")
        g = voice.get(f"{u.encounter_id}|{u.speaker}")
        if g:
            parent[find(f"e:{u.encounter_id}")] = find(f"g:{g}")
    joined: dict[str, set[str]] = defaultdict(set)
    for e in {u.encounter_id for u in utts}:
        joined[find(f"e:{e}")].add(e)
    return sorted(joined.values(), key=lambda g: (len(g), min(g)))


def split_encounters(utts: list[Utt], *, force_test: set[str] = frozenset(),
                     groups: dict[str, str] | None = None, dev_share: float = 0.15) -> dict[str, list[str]]:
    """Per corpus, move whole speaker components to dev until it holds `dev_share` of the hours.

    A component is skipped if it would push dev past 25% or contains a forced-test encounter,
    so a corpus whose speakers are all connected stays entirely in test.
    """
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for corpus in sorted({u.corpus for u in utts}):
        sub = [u for u in utts if u.corpus == corpus]
        hours: Counter[str] = Counter()
        for u in sub:
            hours[u.encounter_id] += u.duration
        total, used = sum(hours.values()), 0.0
        comps = speaker_components(sub, groups)
        comps.sort(key=lambda g: hashlib.sha256(min(g).encode()).hexdigest())
        for g in comps:
            h = sum(hours[e] for e in g)
            dev = (used < dev_share * total and used + h <= 0.25 * total
                   and not g & set(force_test))
            used += h if dev else 0.0
            out["val" if dev else "test"] += sorted(g)
    return {k: sorted(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Hand-off files
# --------------------------------------------------------------------------

LICENCE = {"primock57": "CC BY 4.0", "fareez": "CC0", "eka": "MIT",
           "afrispeech_dialog": "CC BY-NC-SA 4.0", "kazi": "CC BY 4.0"}


def native_ids() -> dict[str, list[str]]:
    """encounter_id -> the ids the source itself uses (what a training pipeline would see)."""
    import pyarrow.parquet as pq

    out: dict[str, list[str]] = defaultdict(list)
    for r in afrispeech_rows().itertuples():
        stem = Path(r.file_name).stem
        out[f"afrispeech_dialog_{stem.split('-')[0]}"].append(stem)
    by_audio = {}
    for f in sorted((RAW / "eka" / "en").glob("*.parquet")):
        for r in pq.read_table(f, columns=["md5_audio", "session_id"]).to_pylist():
            by_audio[r["md5_audio"][:10]] = r["session_id"]
    out["_eka_audio"] = by_audio                                    # type: ignore[assignment]
    return out


def full_turns(corpus: str, enc: str, utts: list[Utt], native: dict) -> list[dict]:
    """The whole transcript, including turns too long, short or badly aligned to be scored."""
    if corpus == "fareez":
        from .align import parse_turns, read_transcript_bytes
        path = next((RAW / "fareez").rglob(f"{enc.removeprefix('fareez_')}.txt"))
        return [{"speaker": t.speaker, "text": t.text}
                for t in parse_turns(read_transcript_bytes(path.read_bytes()))]
    if corpus == "afrispeech_dialog":
        from .align import parse_turns
        path = INTERIM / "afrispeech_dialog_txt" / f"{native[enc][0]}.txt"
        return [{"speaker": t.speaker, "text": t.text}
                for t in parse_turns(path.read_text(encoding="utf-8"))]
    if corpus == "kazi":
        return kazi_all_turns(enc.removeprefix("kazi_"))
    if corpus == "primock57":
        rows = segment_primock_cached()[enc]
        return [{"speaker": u.speaker, "text": u.text} for u in rows]
    return [{"speaker": u.speaker, "text": u.text} for u in sorted(utts, key=lambda u: u.uid)]


_PRIMOCK: dict[str, list[Utt]] = {}


def segment_primock_cached() -> dict[str, list[Utt]]:
    if not _PRIMOCK:
        for u in segment_primock(RAW / "primock57", min_duration=0.0, max_duration=1e9,
                                 drop_unintelligible=False):
            _PRIMOCK.setdefault(u.encounter_id, []).append(u)
        for v in _PRIMOCK.values():
            v.sort(key=lambda u: u.start)
    return _PRIMOCK


_NOT_TERM = re.compile(r"^\W*\d|\d\s*(/|ratio|mmol|mg|ml|%)|\b(india|limited|ltd|pvt|pharma\w*|"
                       r"laborator\w+|normal|value|not available|days?|weeks?|months?|years?)\b")


def eka_annotated_terms(uids: set[str]) -> dict[str, str]:
    """Drugs, findings and tests that Eka's annotators marked; covers Indian brand names that
    RxNorm lacks. Doses, sentences and bare numbers are dropped."""
    import pyarrow.parquet as pq

    kinds = {"drugs": "medication", "clinical_findings": "finding", "diagnostics": "test"}
    keep = {u.rsplit("_", 1)[1] for u in uids if u.startswith("eka_")}
    out: dict[str, str] = {}
    dose = re.compile(r"\b(mg|mcg|ml|g|tab|cap|unit|%|\d+(\.\d+)?)\b")
    for f in sorted((RAW / "eka" / "en").glob("*.parquet")):
        for r in pq.read_table(f, columns=["md5_audio", "medical_entities"]).to_pylist():
            if r["md5_audio"][:10] not in keep:
                continue
            for text, kind, *_ in json.loads(r["medical_entities"]):
                if kind not in kinds:
                    continue
                n = normalize_for_scoring(text)
                if kind == "drugs":                     # "Dolo 650 tablet" -> also "dolo"
                    n = " ".join(dose.sub(" ", n).split())
                if (len(n) >= 3 and len(n.split()) <= 4 and re.search(r"[a-z]{3}", n)
                        and not _NOT_TERM.search(n)):
                    out.setdefault(n, kinds[kind])
    return out


def write_terms(utts: list[Utt], test: set[str], lexicon: Path, out: Path) -> dict[str, Counter]:
    """terms.txt: every medical term in the TEST set and every other name of the same concept."""
    from ..catalog.lexicon import DrugMatcher, load_lexicon

    entries = load_lexicon(lexicon)
    matcher = DrugMatcher(entries)
    info = {e.name: e for e in entries}
    members: dict[str, list[str]] = defaultdict(list)
    for e in entries:
        if e.group:
            members[e.group].append(e.name)
    counts: dict[str, Counter] = defaultdict(Counter)       # term -> corpus -> mentions
    per_set: dict[str, Counter] = defaultdict(Counter)      # "split/corpus" -> category
    for u in utts:
        split = "test" if u.encounter_id in test else "dev"
        for n in matcher.names_in(normalize_for_scoring(u.text)):
            per_set[f"{split}/{u.corpus}"][info[n].category] += 1
            if split == "test":
                counts[n][u.corpus] += 1
    rows = {n: (info[n].category, info[n].group or "", "spoken", c) for n, c in counts.items()}
    for n in list(rows):
        for m in members.get(info[n].group or "", []):
            rows.setdefault(m, (info[m].category, info[m].group, "other_name", Counter()))
    for n, cat in eka_annotated_terms({u.uid for u in utts if u.encounter_id in test}).items():
        rows.setdefault(n, (cat, "", "spoken_eka_annotation", Counter({"eka": 1})))
    out.mkdir(parents=True, exist_ok=True)
    (out / "terms.txt").write_text("\n".join(sorted(rows)) + "\n", encoding="utf-8")
    corpora = sorted({u.corpus for u in utts})
    with open(out / "terms.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(["term", "category", "concept", "source"] + corpora) + "\n")
        for n in sorted(rows):
            cat, g, src, c = rows[n]
            fh.write("\t".join([n, cat, g, src] + [str(c[k]) for k in corpora]) + "\n")
    return per_set


def build(speakers_file: Path = HANDOFF / "speakers.json") -> None:
    speakers = json.loads(speakers_file.read_text()) if speakers_file.exists() else {}
    if not speakers:
        raise SystemExit(f"{speakers_file} is missing; without it speakers can leak into dev")
    committed = json.loads((PROCESSED / "splits_holdout_primock57.json").read_text())
    fareez_test = {e for e in committed["test"] if e.startswith("fareez_")}
    utts = [u for u in conversation_utts(speakers["id"]) + eka_utts()
            + kazi_checked_utts(speakers["id"])
            if normalize_for_scoring(u.text) and (u.corpus != "fareez" or u.encounter_id in fareez_test)]
    got = {u.encounter_id for u in utts if u.corpus == "fareez"}
    if got != fareez_test:
        raise SystemExit(f"{len(fareez_test - got)} Fareez test interviews are not aligned yet")
    # The committed Fareez test split stays whole. Eka's conversations do not name the speaker,
    # but its dataset card says they are Eka staff, who also read the isolated terms: keep both
    # in test, so dev only holds the medical-college readers.
    force = fareez_test | {u.encounter_id for u in utts
                           if u.corpus == "kazi"
                           or {"speaker_unlabelled", "isolated_terms"} & set(u.flags)}
    splits = split_encounters(utts, force_test=force, groups=speakers["group"])
    everything = utts                       # clips dropped below stay on the exclusion list
    utts = drop_repeated_from_dev(utts, set(splits["test"]))
    check(utts, splits)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / "manifest_testset.jsonl", "w", encoding="utf-8") as fh:
        for u in utts:
            fh.write(json.dumps(asdict(u)) + "\n")
    (PROCESSED / "splits_testset.json").write_text(json.dumps(splits, indent=1) + "\n")

    test = set(splits["test"])
    per_set = write_terms(utts, test, Path("data/lexicons/terms_v2.tsv"), HANDOFF)
    native = native_ids()
    by_enc: dict[str, list[Utt]] = defaultdict(list)
    for u in utts:
        by_enc[u.encounter_id].append(u)
    for old in (HANDOFF / "transcripts").rglob("*.jsonl"):
        old.unlink()
    excl: set[tuple[str, str]] = set()
    from ..catalog.lexicon import DrugMatcher, load_lexicon
    matcher = DrugMatcher(load_lexicon(Path("data/lexicons/terms_v2.tsv")))
    cols = ["split", "source", "encounter_id", "type", "accent", "roles", "speaker_ids",
            "minutes", "utterances", "term_mentions", "licence"]
    with open(HANDOFF / "conversations.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for enc in sorted(by_enc, key=lambda e: (e not in test, by_enc[e][0].corpus, e)):
            us = by_enc[enc]
            corpus, split = us[0].corpus, "test" if enc in test else "dev"
            read = "read_speech" in us[0].flags
            path = HANDOFF / "transcripts" / split / corpus / f"{enc}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as t:
                for turn in full_turns(corpus, enc, us, native):
                    t.write(json.dumps(turn) + "\n")
            n = sum(len(matcher.names_in(normalize_for_scoring(u.text))) for u in us)
            fh.write("\t".join(map(str, [
                split, corpus, enc, "read_speech" if read else "conversation", us[0].accent,
                ",".join(sorted({u.speaker for u in us})),
                ",".join(sorted({u.speaker_id for u in us})),
                round(sum(u.duration for u in us) / 60, 1), len(us), n, LICENCE[corpus]])) + "\n")
            if corpus == "eka":
                excl |= {(corpus, native["_eka_audio"][u.uid.rsplit("_", 1)[1]])
                         for u in everything if u.encounter_id == enc}
            elif corpus == "afrispeech_dialog":
                excl |= {(corpus, x) for x in native[enc]}
            else:
                excl.add((corpus, enc.split("_", 1)[1]))
    kazi = RAW / "kazi" / "audio"
    excl |= {("kazi", p.stem) for p in kazi.glob("*.flac")}
    (HANDOFF / "exclusion_list.tsv").write_text(
        "".join(f"{a}\t{b}\n" for a, b in sorted(excl)), encoding="utf-8")
    for k in sorted(per_set):
        c = per_set[k]
        s, corpus = k.split("/")
        us = [u for u in utts if u.corpus == corpus and (u.encounter_id in test) == (s == "test")]
        print(f"{k:24s} enc={len({u.encounter_id for u in us}):3d} utt={len(us):5d} "
              f"h={sum(u.duration for u in us) / 3600:5.2f} spk={len({u.speaker_id for u in us}):3d} "
              f"terms={sum(c.values()):5d} {dict(c.most_common())}")


def drop_repeated_from_dev(utts: list[Utt], test: set[str], n: int = 8,
                           share: float = 0.5) -> list[Utt]:
    """Eka had several people read the same sentences. Drop dev clips whose text is also in test:
    the same text, or at least `share` of its n-word sequences."""
    def grams(text: str) -> set[tuple[str, ...]]:
        w = normalize_for_scoring(text).split()
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}

    read = [u for u in utts if "read_speech" in u.flags]
    seen = {normalize_for_scoring(u.text) for u in read if u.encounter_id in test}
    seen_grams = {g for u in read if u.encounter_id in test for g in grams(u.text)}

    def repeated(u: Utt) -> bool:
        g = grams(u.text)
        return (normalize_for_scoring(u.text) in seen
                or bool(g) and len(g & seen_grams) >= share * len(g))

    drop = {u.uid for u in read if u.encounter_id not in test and repeated(u)}
    print(f"dropped {len(drop)} dev clips whose text is also in test")
    return [u for u in utts if u.uid not in drop]


def check(utts: list[Utt], splits: dict[str, list[str]]) -> None:
    """Raise if a rule of the test set is broken."""
    where = {e: k for k, v in splits.items() for e in v}
    if len({u.uid for u in utts}) != len(utts):
        raise ValueError("duplicate uids")
    side: dict[str, str] = {}
    for u in utts:
        if u.corpus.startswith(BANNED):
            raise ValueError(f"{u.corpus} is a training corpus")
        if u.accent not in ("US", "UK", "Indian", "African", "other") or not u.speaker_id:
            raise ValueError(f"{u.uid}: missing accent or speaker_id")
        if not 0 < u.duration <= 30.0 or not u.text.strip():
            raise ValueError(f"{u.uid}: bad duration or empty text")
        s = where[u.encounter_id]
        if side.setdefault(u.speaker_id, s) != s:
            raise ValueError(f"speaker {u.speaker_id} is in both test and dev")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["afrispeech-text", "build"])
    a = ap.parse_args()
    if a.step == "afrispeech-text":
        print(write_afrispeech_text(), "conversations")
    else:
        build()
