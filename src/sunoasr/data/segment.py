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
timings, so an utterance-level manifest for it requires forced alignment. This
module emits Fareez records with "needs_alignment" set rather than inventing
boundaries. `python -m sunoasr.data.align` produces word timings for them
(data/interim/fareez_align/*.json); cutting those into utterances here is the
next step and is not wired in yet. Do not quietly feed a 10-minute reference to a model
with a 30-second window.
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
    for tg in tg_files:
        stem = tg.stem
        enc = f"primock_{stem}"
        per_speaker: Counter[str] = Counter()
        for speaker, iv in utterances(tg, min_duration=min_duration,
                                      max_duration=max_duration,
                                      drop_unintelligible=drop_unintelligible):
            audio = _primock_audio_for(repo, stem, speaker)
            if audio is None:
                missing_audio.append(f"{stem}/{speaker}")
                continue
            per_speaker[speaker] += 1
            flags = []
            if iv.is_unsure:
                flags.append("unsure")
            if iv.has_unintelligible:
                flags.append("unintelligible")
            out.append(Utt(
                uid=f"{enc}_{speaker}_{per_speaker[speaker]:04d}",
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


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------

FILLERS = {"uh", "um", "erm", "mm", "mhm", "hmm", "ah", "eh"}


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
    if a.fareez.exists():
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
