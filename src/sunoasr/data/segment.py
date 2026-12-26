"""Build the utterance manifest -- the single source of truth for everything after.

Output: JSON Lines, one utterance per line.

    {"uid": "primock_day1_consultation01_doctor_0003",
     "encounter_id": "primock_day1_consultation01",
     "corpus": "primock57",
     "audio_path": "data/raw/primock57/audio/day1_consultation01_doctor.wav",
     "start": 8.0, "end": 11.0, "duration": 3.0,
     "speaker": "doctor",
     "text": "and you take metoprolol fifty milligrams",
     "flags": ["unsure"]}

Every downstream stage reads this file and nothing else. One manifest means the
baseline, the fine-tune and the adapter are all scored on identical segments,
which is the only way the paired bootstrap is valid.

The two corpora are NOT symmetric
---------------------------------
PriMock57 ships TextGrid timings, so utterance segmentation is exact and free.
Fareez ships whole-interview mp3s with whole-interview transcripts and NO
timings, so an utterance-level manifest for it requires forced alignment. Run
`python -m sunoasr.data.align` first: it writes word timings to
data/interim/fareez_align/*.json, and `segment_fareez_aligned` below cuts each
speaker turn into utterances (splitting turns longer than 30 s at their widest
pause). If no alignment output exists, Fareez falls back to one
"needs_alignment" record per interview, which `dataset.py` refuses. Do not
quietly feed a 10-minute reference to a model with a 30-second window.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..normalize import normalize_for_scoring
from .align import is_filler  # torch-free at import
from .textgrid import utterances

WHISPER_WINDOW_S = 30.0


@dataclass
class Utt:
    uid: str
    encounter_id: str
    corpus: str
    audio_path: str
    start: float
    end: float
    duration: float
    speaker: str
    text: str
    flags: list[str] = field(default_factory=list)
    accent: str = ""        # US, UK, Indian, African, other; "" = not recorded
    speaker_id: str = ""    # stable per person within a corpus; "" = not recorded


# --------------------------------------------------------------------------
# PriMock57
# --------------------------------------------------------------------------

def _primock_audio_for(repo: Path, stem: str, speaker: str) -> Path | None:
    """PriMock57 records doctor and patient on separate channels/files."""
    audio_dir = repo / "audio"
    for cand in (f"{stem}_{speaker}.wav", f"{stem}-{speaker}.wav", f"{stem}.wav"):
        p = audio_dir / cand
        if p.exists():
            return p
    hits = sorted(audio_dir.glob(f"{stem}*{speaker}*.wav")) or \
        sorted(audio_dir.glob(f"{stem}*.wav"))
    return hits[0] if hits else None


_PRIMOCK_ROLE = re.compile(r"^(?P<cons>.+?)[_-](?P<role>doctor|patient)$", re.I)


def primock_stem_parts(stem: str, tier_name: str) -> tuple[str, str]:
    """(consultation, speaker) for one PriMock57 TextGrid.

    PriMock57 ships doctor and patient as SEPARATE files
    (day1_consultation01_doctor.TextGrid / ..._patient.TextGrid) whose tiers
    are mostly just named "Speaker". The role therefore comes from the file
    name, and both files must map to ONE encounter -- otherwise the two halves
    of a visit get different simulated records and the bootstrap counts twice
    as many clusters as there are consultations.
    """
    m = _PRIMOCK_ROLE.match(stem)
    if m:
        return m.group("cons"), m.group("role").lower()
    return stem, tier_name.lower()


def segment_primock(repo: Path, *, min_duration: float = 0.3,
                    max_duration: float = WHISPER_WINDOW_S,
                    drop_unintelligible: bool = True) -> list[Utt]:
    tg_files = sorted(p for p in (repo / "transcripts").iterdir()
                      if p.suffix.lower() in (".textgrid", ".tg") or
                      p.name.lower().endswith("textgrid"))
    if not tg_files:
        raise RuntimeError(f"no TextGrid files under {repo/'transcripts'}")

    out: list[Utt] = []
    missing_audio: list[str] = []
    per_speaker: Counter[tuple[str, str]] = Counter()
    for tg in tg_files:
        stem = tg.stem
        for tier_name, iv in utterances(tg, min_duration=min_duration,
                                        max_duration=max_duration,
                                        drop_unintelligible=drop_unintelligible):
            cons, speaker = primock_stem_parts(stem, tier_name)
            enc = f"primock_{cons}"
            audio = _primock_audio_for(repo, stem, speaker)
            if audio is None:
                missing_audio.append(f"{stem}/{speaker}")
                continue
            per_speaker[(enc, speaker)] += 1
            flags = []
            if iv.is_unsure:
                flags.append("unsure")
            if iv.has_unintelligible:
                flags.append("unintelligible")
            out.append(Utt(
                uid=f"{enc}_{speaker}_{per_speaker[(enc, speaker)]:04d}",
                encounter_id=enc, corpus="primock57",
                audio_path=str(audio), start=iv.xmin, end=iv.xmax,
                duration=round(iv.duration, 3), speaker=speaker,
                text=iv.clean(), flags=flags))
    if missing_audio:
        print(f"WARNING: no audio found for {len(missing_audio)} tier(s), e.g. "
              f"{missing_audio[:3]}", file=sys.stderr)
    return out


# --------------------------------------------------------------------------
# Fareez
# --------------------------------------------------------------------------

AUDIO_EXT = (".mp3", ".wav", ".m4a", ".flac")
FILLERS = {"uh", "um", "erm", "mm", "mhm", "hmm", "ah", "eh"}


def segment_fareez(root: Path) -> list[Utt]:
    """Pair each audio file with its transcript by filename stem.

    Emits ONE record per interview with flag 'needs_alignment' and the full
    transcript. These are unusable for utterance-level training as they stand:
    a Fareez interview runs several minutes and Whisper sees 30 seconds, so the
    feature extractor truncates the audio while the reference keeps every word,
    producing a wall of deletions. Either align them or exclude them --
    `dataset.py` refuses them by default.
    """
    audio = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT}
    texts = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in (".txt", ".text")}

    out: list[Utt] = []
    unmatched = 0
    for stem, apath in sorted(audio.items()):
        tpath = texts.get(stem) or texts.get(stem.replace("_audio", "")) or None
        if tpath is None:
            unmatched += 1
            continue
        text = tpath.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"\s+", " ", text).strip()
        out.append(Utt(
            uid=f"fareez_{stem}", encounter_id=f"fareez_{stem}", corpus="fareez",
            audio_path=str(apath), start=0.0, end=-1.0, duration=-1.0,
            speaker="mixed", text=text, flags=["needs_alignment"]))
    if unmatched:
        print(f"WARNING: {unmatched} Fareez audio files had no matching .txt",
              file=sys.stderr)
    if not out:
        print(f"WARNING: no audio/transcript pairs found under {root}. Inspect "
              "the extracted layout -- the archive's internal structure was not "
              "verified when this script was written.", file=sys.stderr)
    return out


LOW_ALIGN_SCORE = 0.3  # same threshold as align.LOW_SCORE


def _piece_score(words: list[dict]) -> float | None:
    """Mean aligner confidence over content words (fillers always score ~0)."""
    sc = [w["score"] for w in words
          if w.get("score") is not None and not is_filler(w["text"])]
    if not sc:
        sc = [w["score"] for w in words if w.get("score") is not None]
    return sum(sc) / len(sc) if sc else None


def split_at_pauses(words: list[dict], max_duration: float) -> list[list[dict]]:
    """Recursively split a timed word list until every piece fits.

    Cut at the widest pause, with a bonus for sentence/clause punctuation, and
    never so close to an edge that one side is a sliver -- unless no other cut
    exists. A single word longer than `max_duration` is returned as-is; the
    caller drops it (it is an alignment failure, not speech).
    """
    if len(words) <= 1 or words[-1]["end"] - words[0]["start"] <= max_duration:
        return [words]
    total = words[-1]["end"] - words[0]["start"]
    min_side = min(2.0, total / 4)

    def gain(i: int) -> float:
        g = words[i + 1]["start"] - words[i]["end"]
        t = words[i]["text"].rstrip('"\')')
        if t.endswith((".", "?", "!")):
            g += 0.3
        elif t.endswith((",", ";", ":")):
            g += 0.1
        return g

    cands = [i for i in range(len(words) - 1)
             if words[i]["end"] - words[0]["start"] >= min_side
             and words[-1]["end"] - words[i + 1]["start"] >= min_side]
    if not cands:
        cands = list(range(len(words) - 1))
    mid = (words[0]["start"] + words[-1]["end"]) / 2
    cut = max(cands, key=lambda i: (round(gain(i), 3),
                                    -abs(words[i]["end"] - mid)))
    return (split_at_pauses(words[:cut + 1], max_duration) +
            split_at_pauses(words[cut + 1:], max_duration))


def segment_fareez_aligned(align_dir: Path, *, min_duration: float = 0.3,
                           max_duration: float = WHISPER_WINDOW_S,
                           pad_s: float = 0.1,
                           min_align_score: float = LOW_ALIGN_SCORE,
                           keep_low_align: bool = False) -> list[Utt]:
    """Cut forced-alignment output (align.py) into utterance records.

    One utterance per speaker turn; turns longer than the window are split at
    pauses. Each cut is padded by `pad_s` (the aligner's word edges are tight)
    and clipped to the file. Pieces whose mean content-word confidence is below
    `min_align_score` are flagged "low_align" and dropped unless
    `keep_low_align` -- a misaligned reference teaches the model to hallucinate
    or delete, which is worse than less data.
    """
    files = sorted(p for p in align_dir.glob("*.json") if not p.name.startswith("_"))
    out: list[Utt] = []
    stats: Counter[str] = Counter()
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        stem = rec["stem"]
        enc = f"fareez_{stem}"
        file_end = float(rec.get("duration_s") or 1e9)
        per_speaker: Counter[str] = Counter()
        for turn in rec["turns"]:
            words = [w for w in turn["words"]
                     if w.get("start") is not None and w.get("end") is not None]
            if not words:
                stats["turn_untimed"] += 1
                continue
            for piece in split_at_pauses(words, max_duration - 2 * pad_s):
                start = max(0.0, piece[0]["start"] - pad_s)
                end = min(file_end, piece[-1]["end"] + pad_s)
                dur = end - start
                if dur > max_duration:
                    stats["drop_too_long"] += 1
                    continue
                if dur < min_duration:
                    stats["drop_too_short"] += 1
                    continue
                score = _piece_score(piece)
                flags = []
                if score is None or score < min_align_score:
                    flags.append("low_align")
                    stats["low_align"] += 1
                    if not keep_low_align:
                        continue
                speaker = turn["speaker"]
                per_speaker[speaker] += 1
                out.append(Utt(
                    uid=f"{enc}_{speaker}_{per_speaker[speaker]:04d}",
                    encounter_id=enc, corpus="fareez",
                    audio_path=rec["audio_path"], start=round(start, 3),
                    end=round(end, 3), duration=round(dur, 3), speaker=speaker,
                    text=" ".join(w["text"] for w in piece), flags=flags))
                stats["kept"] += 1
    print(f"fareez aligned: {len(files)} interviews, {dict(stats)}",
          file=sys.stderr)
    if not files:
        print(f"WARNING: no alignment JSONs in {align_dir}", file=sys.stderr)
    return out


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------

def audit(utts: list[Utt]) -> dict:
    """Numbers to look at BEFORE writing any training code.

    `filler_rate` decides `normalize_for_scoring(drop_fillers=...)`: if one
    corpus transcribes fillers and the other does not, scoring them together
    without dropping fillers charges the model for a transcription convention.
    """
    by_corpus: dict[str, dict] = {}
    for corpus in sorted({u.corpus for u in utts}):
        sub = [u for u in utts if u.corpus == corpus]
        toks = [t for u in sub for t in normalize_for_scoring(u.text).split()]
        durs = [u.duration for u in sub if u.duration > 0]
        by_corpus[corpus] = {
            "n_utterances": len(sub),
            "n_encounters": len({u.encounter_id for u in sub}),
            "total_hours": round(sum(durs) / 3600, 3) if durs else None,
            "median_duration_s": round(sorted(durs)[len(durs) // 2], 2) if durs else None,
            "max_duration_s": round(max(durs), 2) if durs else None,
            "over_30s": sum(1 for d in durs if d > WHISPER_WINDOW_S),
            "n_tokens": len(toks),
            "filler_rate": round(sum(1 for t in toks if t in FILLERS) / max(len(toks), 1), 5),
            "needs_alignment": sum(1 for u in sub if "needs_alignment" in u.flags),
            "speakers": dict(Counter(u.speaker for u in sub)),
        }
    return {"total": len(utts), "by_corpus": by_corpus}


def write_manifest(utts: list[Utt], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for u in utts:
            fh.write(json.dumps(asdict(u)) + "\n")
    print(f"wrote {len(utts)} utterances -> {path}")


def read_manifest(path: str | Path) -> list[Utt]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Utt(**json.loads(line)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primock", type=Path, default=Path("data/raw/primock57"))
    ap.add_argument("--fareez", type=Path, default=Path("data/raw/fareez"))
    ap.add_argument("--fareez-align", type=Path,
                    default=Path("data/interim/fareez_align"),
                    help="align.py output; used for Fareez when it has JSONs")
    ap.add_argument("--min-align-score", type=float, default=LOW_ALIGN_SCORE)
    ap.add_argument("--keep-low-align", action="store_true",
                    help="keep low-confidence pieces (flagged 'low_align')")
    ap.add_argument("--out", type=Path, default=Path("data/processed/manifest.jsonl"))
    ap.add_argument("--min-duration", type=float, default=0.3)
    ap.add_argument("--max-duration", type=float, default=WHISPER_WINDOW_S)
    ap.add_argument("--keep-unintelligible", action="store_true")
    ap.add_argument("--audit", action="store_true",
                    help="print corpus statistics and exit without writing")
    a = ap.parse_args()

    utts: list[Utt] = []
    if a.primock.exists():
        utts += segment_primock(a.primock, min_duration=a.min_duration,
                                max_duration=a.max_duration,
                                drop_unintelligible=not a.keep_unintelligible)
    else:
        print(f"skipping primock (not found at {a.primock})", file=sys.stderr)
    if a.fareez_align.exists() and any(a.fareez_align.glob("*.json")):
        utts += segment_fareez_aligned(
            a.fareez_align, min_duration=a.min_duration,
            max_duration=a.max_duration, min_align_score=a.min_align_score,
            keep_low_align=a.keep_low_align)
    elif a.fareez.exists():
        print(f"WARNING: no alignment output at {a.fareez_align}; emitting "
              "unaligned Fareez records. Run `make align` first.", file=sys.stderr)
        utts += segment_fareez(a.fareez)
    else:
        print(f"skipping fareez (not found at {a.fareez})", file=sys.stderr)

    if not utts:
        sys.exit("no utterances produced; check the --primock/--fareez paths")

    print(json.dumps(audit(utts), indent=2))
    if not a.audit:
        write_manifest(utts, a.out)


if __name__ == "__main__":
    main()
