"""Forced alignment for the Fareez corpus: word timings from audio + transcript.

Fareez ships whole-interview mp3s (median 11 min, max 19 min) and whole-
interview transcripts with D:/P: turn labels but NO timings. This module finds
when every transcript word was spoken, so `segment.py` can cut the interviews
into utterances short enough for Whisper's 30-second window.

How it works
------------
1. Acoustic model. A wav2vec2 CTC model trained on English speech listens to
   the audio and, for every 20 ms frame, outputs a probability for each
   character (A-Z, apostrophe, word gap "|") plus "blank" (nothing new here).
   Long audio is fed in 30 s windows with 2 s of context either side and the
   centre frames are stitched back together.
2. Best path. We already know the characters, in order. Viterbi dynamic
   programming finds the single most probable way to lay those characters
   along the frames, never reordering or skipping any. Each character lands
   on the frame(s) where the model heard it, which gives every word a start
   and end time and a confidence score.

A "star" token is placed at the start, the end and between speaker turns. It
matches any audio at a fixed cost, so untranscribed sound (crosstalk, a
backchannel "mm-hm" nobody wrote down, silence before the interview starts)
has somewhere to go instead of dragging real words out of position.

Why not torchaudio.functional.forced_align: torchaudio deprecated a batch of
APIs in 2.8 and removed them in 2.9, and its own tutorial now shows a pure
PyTorch trellis instead. `ctc_viterbi` below is that algorithm, written to run
on GPU and to cope with a 19-minute interview. The acoustic model comes from
transformers, which the project already depends on for Whisper.

Transcript cleaning (measured on the real corpus, 272 files)
-----------------------------------------------------------
- RES0054 is UTF-16; others are UTF-8 with a few cp1252 bytes and curly quotes.
- Labels are mostly "D:"/"P:", but also "p:", 'D"', and "P No..." (no colon).
- ~700 lines have no label: they are wrapped continuations of the previous
  turn, not new turns.
- ~1,400 tokens are digits ("48", "10,", "60s."). The acoustic model only
  knows letters, so digits are spelled out ("forty eight", "sixties") FOR
  ALIGNMENT ONLY. The output keeps the original words; scoring normalization
  happens later, identically for both corpora.

Output: one JSON per interview in --out, plus `_summary.tsv`.

    {"stem": "RES0207", "audio_path": ..., "duration_s": 612.4,
     "turns": [{"speaker": "doctor", "text": "What brings you in here today?",
                "start": 1.62, "end": 3.10, "score": 0.83,
                "words": [{"text": "What", "start": 1.62, "end": 1.80,
                           "score": 0.91}, ...]}, ...]}

Run it (interactive GPU session, from the repo root):

    python -m sunoasr.data.align --limit 3 --check-clips 2   # try 3 first
    python -m sunoasr.data.align                             # the rest

Finished interviews are skipped on re-run, so it is safe to interrupt.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

SR = 16_000
DEFAULT_MODEL = "facebook/wav2vec2-large-960h-lv60-self"

# --------------------------------------------------------------------------
# Reading and parsing transcripts
# --------------------------------------------------------------------------

_QUOTES = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
           "\ufeff": ""}


def read_transcript_bytes(raw: bytes) -> str:
    """Decode a transcript whatever its encoding.

    UTF-16 is detected by BOM or by a high share of NUL bytes. Otherwise
    strict UTF-8, then cp1252 (which never fails on Windows-exported text).
    Curly quotes are straightened so "don't" and "don’t" are the same word.
    """
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw and raw.count(0) > len(raw) // 4:
        le = raw[1::2].count(0) >= raw[0::2].count(0)
        text = raw.decode("utf-16-le" if le else "utf-16-be", errors="replace")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    for k, v in _QUOTES.items():
        text = text.replace(k, v)
    return text.replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


_SPEAKERS = {"d": "doctor", "p": "patient"}
# A label is D or P followed by a separator (: ; ") or whitespace. "Do you"
# and "Please" are not labels because a letter follows the D/P directly.
_LABEL = re.compile(r'^\s*([DdPp])\s*(?:[:;"]|(?=\s))\s*(.*)$')


def parse_turns(text: str) -> list[Turn]:
    """Split a transcript into speaker turns.

    Unlabelled lines are appended to the turn before them. Text before the
    first label gets speaker "unknown" rather than being dropped, so nothing
    in the transcript is silently lost from the alignment target.
    """
    speakers: list[str] = []
    bodies: list[list[str]] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = _LABEL.match(line)
        if m:
            speakers.append(_SPEAKERS[m.group(1).lower()])
            bodies.append([m.group(2)])
        elif bodies:
            bodies[-1].append(line)
        else:
            speakers.append("unknown")
            bodies.append([line])
    turns = []
    for spk, parts in zip(speakers, bodies):
        body = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if body:
            turns.append(Turn(spk, body))
    return turns


# --------------------------------------------------------------------------
# Spoken form: what the acoustic model should expect to hear
# --------------------------------------------------------------------------

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty",
         7: "seventy", 8: "eighty", 9: "ninety"}
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth",
            "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
_UNITS = {"mg": "milligrams", "mcg": "micrograms", "ml": "milliliters",
          "kg": "kilograms", "lb": "pounds", "lbs": "pounds",
          "cm": "centimeters", "km": "kilometers", "hr": "hours", "hrs": "hours"}
# Do NOT respell "OK" as "okay". Tried on CAR0001-3 (2026-11-21): the model
# spells the sound O-K, so "okay" left A and Y with nothing to match. OK scores
# fell from ~0.97 to ~0.5 and its span grew from ~0.2 s to as much as 3 s,
# reaching into the pause after it.
_WORD_MAP = dict(_UNITS)

# The acoustic model was trained on read audiobooks (LibriSpeech), where
# hesitations are not transcribed. It hears "uh" but never spells it, so
# fillers always score near zero however well they are placed. They are still
# aligned, but excluded from turn scores and the summary so they do not hide
# real mismatches.
FILLERS = frozenset("uh uhh uhm um umm er err erm ah eh hmm mm mhm mmhm hm".split())


def is_filler(token: str) -> bool:
    return re.sub(r"[^a-z]", "", token.lower()) in FILLERS


def number_to_words(n: int) -> str:
    """0 -> 'zero', 120 -> 'one hundred twenty'. No 'and' (accent-neutral)."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else " " + _ONES[o])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if r == 0 else " " + number_to_words(r))
    for div, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            q, r = divmod(n, div)
            return (number_to_words(q) + " " + name
                    + ("" if r == 0 else " " + number_to_words(r)))
    raise AssertionError("unreachable")


def _year_words(n: int) -> str:
    """1985 -> 'nineteen eighty five', 2019 -> 'twenty nineteen'.

    2000-2009 fall through to 'two thousand five', which is how they are said.
    """
    if 1900 <= n <= 1999 or 2010 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            tail = "hundred"
        elif lo < 10:
            tail = "oh " + _ONES[lo]
        else:
            tail = number_to_words(lo)
        return number_to_words(hi) + " " + tail
    return number_to_words(n)


def _int_words(digits: str) -> list[str]:
    n = int(digits)
    return (_year_words(n) if len(digits) == 4 else number_to_words(n)).split()


def _plural(word: str) -> str:
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


def _ordinal(word: str) -> str:
    if word in _ORDINAL:
        return _ORDINAL[word]
    return word[:-1] + "ieth" if word.endswith("y") else word + "th"


def _spoken_part(p: str) -> list[str]:
    p = re.sub(r"^[^a-z0-9]+", "", p)
    p = re.sub(r"[^a-z0-9%]+$", "", p)
    if not p:
        return []
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", p)
    if m:
        h, mins = int(m.group(1)), int(m.group(2))
        tail = (["o'clock"] if mins == 0 else
                ["oh", _ONES[mins]] if mins < 10 else number_to_words(mins).split())
        return number_to_words(h).split() + tail
    m = re.fullmatch(r"(\d+(?:\.\d+)?)%", p)
    if m:
        return _spoken_part(m.group(1)) + ["percent"]
    m = re.fullmatch(r"(\d+)(st|nd|rd|th)", p)
    if m:
        w = number_to_words(int(m.group(1))).split()
        return w[:-1] + [_ordinal(w[-1])]
    m = re.fullmatch(r"(\d+)'?s", p)
    if m:
        w = _int_words(m.group(1))
        return w[:-1] + [_plural(w[-1])]
    m = re.fullmatch(r"(\d+)\.(\d+)", p)
    if m:
        return _int_words(m.group(1)) + ["point"] + [_ONES[int(d)] for d in m.group(2)]
    if p.isdigit():
        return _int_words(p)
    if re.search(r"\d", p):                     # "10mg", "b12"
        out: list[str] = []
        for piece in re.findall(r"\d+(?:\.\d+)?|[a-z']+", p):
            out.extend(_spoken_part(piece))
        return out
    letters = re.sub(r"[^a-z']", "", p).strip("'")
    return [_WORD_MAP.get(letters, letters)] if letters else []


def spoken_form(token: str) -> list[str]:
    """One transcript token -> the lowercase words a listener would hear.

    Returns [] for pure punctuation. Hyphens and slashes split words
    ("well-controlled" -> well, controlled). Accents are dropped (the English
    acoustic model has no 'é').
    """
    s = unicodedata.normalize("NFKD", token)
    s = "".join(c for c in s if not unicodedata.combining(c))
    for k, v in _QUOTES.items():
        s = s.replace(k, v)
    s = s.replace("&", " and ").lower()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 10,000 -> 10000
    out: list[str] = []
    for part in re.split(r"[\s\-/\u2013\u2014]+", s):
        out.extend(_spoken_part(part))
    return out


# --------------------------------------------------------------------------
# Alignment targets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Word:
    turn: int
    text: str            # original transcript token, punctuation and all


@dataclass
class Targets:
    ids: list[int]       # token sequence the Viterbi pass must lay out
    owner: list[int]     # per token: index into `words`, or -1 (gap / star)
    words: list[Word] = field(default_factory=list)


def build_targets(turns: list[Turn], vocab: dict[str, int], star_id: int, *,
                  star_between_turns: bool = True,
                  delimiter: str = "|") -> Targets:
    """Turns -> one flat token sequence, remembering which word owns each char.

    Layout: * w o r d | w o r d * w o r d ... *   (star between turns)
    Words whose spoken form is empty ("...") stay in `words` but own no
    tokens; they get times interpolated from their neighbours afterwards.
    """
    delim = vocab.get(delimiter)
    ids, owner, words = [star_id], [-1], []
    for ti, turn in enumerate(turns):
        if ti > 0 and star_between_turns and ids[-1] != star_id:
            ids.append(star_id)
            owner.append(-1)
        for raw in turn.text.split():
            wi = len(words)
            words.append(Word(ti, raw))
            for piece in spoken_form(raw):
                chars = []
                for c in piece:
                    tok = vocab.get(c.upper(), vocab.get(c))
                    if tok is not None:
                        chars.append(tok)
                if not chars:
                    continue
                if delim is not None and ids[-1] not in (star_id, delim):
                    ids.append(delim)
                    owner.append(-1)
                ids.extend(chars)
                owner.extend([wi] * len(chars))
    if ids[-1] != star_id:
        ids.append(star_id)
        owner.append(-1)
    return Targets(ids, owner, words)


# --------------------------------------------------------------------------
# Viterbi (CTC forced alignment)
# --------------------------------------------------------------------------

def ctc_viterbi(logp, tokens: list[int], blank: int = 0) -> list[list[int]]:
    """Most probable CTC path through `tokens`. Returns frames per token.

    logp: (T, V) log-probabilities, any device. Runs on that device.

    The CTC state sequence interleaves blanks: [_, t0, _, t1, ..., _]. At each
    frame a state can stay, step forward one, or jump over a blank to the next
    token (only if that token differs from the current one; "ll" needs a
    blank between the two l's). Memory is one int8 back-pointer per
    (frame, state): ~1-2 GB for a 19-minute interview.
    """
    import numpy as np
    import torch

    T = logp.shape[0]
    L = len(tokens)
    if L == 0:
        return []
    repeats = sum(a == b for a, b in zip(tokens, tokens[1:]))
    if T < L + repeats:
        raise ValueError(f"{T} frames cannot hold {L} tokens "
                         f"({repeats} adjacent repeats need extra blanks)")

    dev = logp.device
    S = 2 * L + 1
    ext = torch.full((S,), blank, dtype=torch.long, device=dev)
    ext[1::2] = torch.tensor(tokens, dtype=torch.long, device=dev)
    skip = torch.zeros(S, dtype=torch.bool, device=dev)
    if L > 1:
        skip[3::2] = ext[3::2] != ext[1:-2:2]

    ninf = torch.full((2,), float("-inf"), device=dev, dtype=logp.dtype)
    alpha = torch.full((S,), float("-inf"), device=dev, dtype=logp.dtype)
    alpha[0] = logp[0, blank]
    alpha[1] = logp[0, ext[1]]
    bp = torch.zeros((T, S), dtype=torch.int8, device=dev)
    for t in range(1, T):
        a1 = torch.cat((ninf[:1], alpha[:-1]))
        a2 = torch.where(skip, torch.cat((ninf, alpha[:-2])), ninf[0])
        best, arg = torch.stack((alpha, a1, a2)).max(dim=0)
        bp[t] = arg.to(torch.int8)
        alpha = best + logp[t].index_select(0, ext)

    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    if not math.isfinite(float(alpha[s])):
        raise ValueError("no valid alignment (all paths have -inf score)")
    bp_np = bp.cpu().numpy()
    del bp
    frames: list[list[int]] = [[] for _ in range(L)]
    states = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        if t > 0:
            s -= int(bp_np[t, s])
    for t, st in enumerate(states):
        if st % 2 == 1:
            frames[(st - 1) // 2].append(t)
    return frames


# --------------------------------------------------------------------------
# Audio and acoustic model
# --------------------------------------------------------------------------

def load_audio(path: str | Path, sr: int = SR):
    """Whole file as float32 mono at `sr` (9 Fareez files are 44.1 kHz stereo)."""
    import numpy as np
    import soundfile as sf

    audio, got = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if got != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=got, target_sr=sr)
    return np.ascontiguousarray(audio, dtype=np.float32)


def load_model(name: str, device: str):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval()
    return model, processor


def compute_emissions(audio, model, processor, device: str, *,
                      chunk_s: float = 30.0, context_s: float = 2.0):
    """(T, V) log-probs for the whole file, computed window by window.

    wav2vec2's self-attention is quadratic in length, so a 19-minute file
    cannot go through in one pass. Each 30 s window is padded with 2 s of
    real audio either side for context, and only its centre frames are kept.
    """
    import torch

    stride = int(getattr(model.config, "inputs_to_logits_ratio", 320))
    chunk = int(chunk_s * SR) // stride * stride
    ctx = int(context_s * SR) // stride * stride
    n = len(audio)
    total = n // stride
    pieces = []
    for a in range(0, n, chunk):
        g0, g1 = a // stride, min((a + chunk) // stride, total)
        if g1 <= g0:
            continue
        cs, ce = max(0, a - ctx), min(n, a + chunk + ctx)
        x = audio[cs:ce]
        inputs = processor(x, sampling_rate=SR, return_tensors="pt")
        kw = {}
        if "attention_mask" in inputs:
            kw["attention_mask"] = inputs["attention_mask"].to(device)
        with torch.inference_mode():
            logits = model(inputs["input_values"].to(device), **kw).logits[0]
        lp = torch.log_softmax(logits.float(), dim=-1)
        off, need = (a - cs) // stride, g1 - g0
        piece = lp[off:off + need]
        if piece.shape[0] < need:            # conv edge effects: pad last frame
            pad = piece[-1:].expand(need - piece.shape[0], -1)
            piece = torch.cat((piece, pad))
        pieces.append(piece)
    return torch.cat(pieces), stride / SR


# --------------------------------------------------------------------------
# One interview
# --------------------------------------------------------------------------

def align_interview(audio_path: Path, transcript_path: Path, model, processor,
                    device: str, *, star_logprob: float = -3.0,
                    star_between_turns: bool = True) -> tuple[dict, object]:
    import torch

    turns = parse_turns(read_transcript_bytes(transcript_path.read_bytes()))
    if not turns:
        raise ValueError("transcript has no turns")
    audio = load_audio(audio_path)
    logp, frame_s = compute_emissions(audio, model, processor, device)

    tok = processor.tokenizer
    vocab = tok.get_vocab()
    blank = tok.pad_token_id
    star = logp.shape[1]
    logp = torch.cat((logp, torch.full((logp.shape[0], 1), star_logprob,
                                       device=logp.device)), dim=1)
    tg = build_targets(turns, vocab, star,
                       star_between_turns=star_between_turns,
                       delimiter=getattr(tok, "word_delimiter_token", "|") or "|")
    frames = ctc_viterbi(logp, tg.ids, blank=blank)

    # Per word: span of its character frames; score = mean prob of those chars.
    lp_cpu = logp.cpu()
    w_frames: list[list[int]] = [[] for _ in tg.words]
    w_probs: list[list[float]] = [[] for _ in tg.words]
    for i, fr in enumerate(frames):
        wi = tg.owner[i]
        if wi < 0 or not fr:
            continue
        w_frames[wi].extend(fr)
        w_probs[wi].extend(math.exp(float(lp_cpu[f, tg.ids[i]])) for f in fr)

    words = []
    for wi, w in enumerate(tg.words):
        if w_frames[wi]:
            words.append({"text": w.text,
                          "start": round(min(w_frames[wi]) * frame_s, 3),
                          "end": round((max(w_frames[wi]) + 1) * frame_s, 3),
                          "score": round(sum(w_probs[wi]) / len(w_probs[wi]), 4)})
        else:
            words.append({"text": w.text, "start": None, "end": None,
                          "score": None})
    _interpolate(words)

    out_turns = []
    for ti, turn in enumerate(turns):
        ws = [words[wi] for wi, w in enumerate(tg.words) if w.turn == ti]
        timed = [x for x in ws if x["score"] is not None]
        content = [x for x in timed if not is_filler(x["text"])] or timed
        out_turns.append({
            "speaker": turn.speaker, "text": turn.text,
            "start": timed[0]["start"] if timed else None,
            "end": timed[-1]["end"] if timed else None,
            "score": (round(sum(x["score"] for x in content) / len(content), 4)
                      if content else None),
            "words": ws})
    rec = {"stem": audio_path.stem, "audio_path": str(audio_path),
           "transcript_path": str(transcript_path),
           "duration_s": round(len(audio) / SR, 3),
           "frame_s": frame_s, "star_logprob": star_logprob,
           "star_between_turns": star_between_turns, "turns": out_turns}
    return rec, audio


def _interpolate(words: list[dict]) -> None:
    """Untimed words (pure punctuation) get the gap between timed neighbours."""
    for i, w in enumerate(words):
        if w["start"] is not None:
            continue
        prev = next((words[j]["end"] for j in range(i - 1, -1, -1)
                     if words[j]["score"] is not None), None)
        nxt = next((words[j]["start"] for j in range(i + 1, len(words))
                    if words[j]["score"] is not None), None)
        w["start"] = prev if prev is not None else nxt
        w["end"] = nxt if nxt is not None else prev
        w["interpolated"] = True


# --------------------------------------------------------------------------
# Inspection helpers
# --------------------------------------------------------------------------

LOW_SCORE = 0.3


def summarize(rec: dict) -> dict:
    scores = [w["score"] for t in rec["turns"] for w in t["words"]
              if w["score"] is not None and not is_filler(w["text"])]
    long_turns = sum(1 for t in rec["turns"] if t["start"] is not None
                     and t["end"] - t["start"] > 30.0)
    return {"stem": rec["stem"], "turns": len(rec["turns"]),
            "words": len(scores),
            "mean_score": round(sum(scores) / max(len(scores), 1), 4),
            "low_frac": round(sum(s < LOW_SCORE for s in scores)
                              / max(len(scores), 1), 4),
            "turns_over_30s": long_turns}


def write_check_clips(rec: dict, audio, out_dir: Path, n: int,
                      rng: random.Random, pad_s: float = 0.15) -> None:
    """Write n random turns as wav + txt so you can listen and compare."""
    import soundfile as sf

    cands = [(i, t) for i, t in enumerate(rec["turns"])
             if t["start"] is not None and 0.5 < t["end"] - t["start"] < 30]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, t in rng.sample(cands, min(n, len(cands))):
        a = max(0, int((t["start"] - pad_s) * SR))
        b = min(len(audio), int((t["end"] + pad_s) * SR))
        stem = f"{rec['stem']}_t{i:03d}_{t['speaker']}"
        sf.write(str(out_dir / f"{stem}.wav"), audio[a:b], SR)
        (out_dir / f"{stem}.txt").write_text(
            f"{t['start']:.2f}-{t['end']:.2f}s  score={t['score']}\n{t['text']}\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    audio = {p.stem: p for p in root.rglob("*.mp3")}
    texts = {p.stem: p for p in root.rglob("*.txt")}
    missing = sorted(audio.keys() ^ texts.keys())
    if missing:
        print(f"WARNING: {len(missing)} stems lack audio or transcript, e.g. "
              f"{missing[:5]}", file=sys.stderr)
    return [(audio[s], texts[s]) for s in sorted(audio.keys() & texts.keys())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fareez", type=Path, default=Path("data/raw/fareez"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/fareez_align"))
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="HF id or local path of a wav2vec2 CTC model")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--only", nargs="*", default=None, help="stems to process")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--star-logprob", type=float, default=-3.0,
                    help="per-frame cost of the wildcard token (log-prob)")
    ap.add_argument("--no-turn-star", action="store_true",
                    help="only put the wildcard at the start and end")
    ap.add_argument("--check-clips", type=int, default=0,
                    help="write N random turns per interview to OUT/_check")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pairs = find_pairs(a.fareez)
    if a.only:
        keep = set(a.only)
        pairs = [p for p in pairs if p[0].stem in keep]
    if a.limit:
        pairs = pairs[:a.limit]
    if not pairs:
        sys.exit(f"no mp3/txt pairs under {a.fareez}")

    a.out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pairs
            if a.overwrite or not (a.out / f"{p[0].stem}.json").exists()]
    print(f"{len(pairs)} interviews, {len(pairs) - len(todo)} already done, "
          f"{len(todo)} to align on {device} with {a.model}")
    if not todo:
        return

    model, processor = load_model(a.model, device)
    rng = random.Random(a.seed)
    rows, failed = [], []
    for k, (apath, tpath) in enumerate(todo, 1):
        t0 = time.time()
        try:
            rec, audio = align_interview(
                apath, tpath, model, processor, device,
                star_logprob=a.star_logprob,
                star_between_turns=not a.no_turn_star)
        except Exception as e:                  # keep going; report at the end
            failed.append((apath.stem, repr(e)))
            print(f"[{k}/{len(todo)}] {apath.stem}  FAILED: {e!r}", file=sys.stderr)
            if device == "cuda":
                torch.cuda.empty_cache()
            continue
        tmp = a.out / f"{apath.stem}.json.tmp"
        tmp.write_text(json.dumps(rec))
        tmp.replace(a.out / f"{apath.stem}.json")
        if a.check_clips:
            write_check_clips(rec, audio, a.out / "_check", a.check_clips, rng)
        s = summarize(rec)
        rows.append(s)
        print(f"[{k}/{len(todo)}] {apath.stem}  {rec['duration_s'] / 60:.1f} min  "
              f"{s['words']} words  mean={s['mean_score']:.3f}  "
              f"low(<{LOW_SCORE})={s['low_frac']:.1%}  "
              f">30s turns={s['turns_over_30s']}  ({time.time() - t0:.0f}s)")

    # Rebuild the summary from every JSON on disk, not just this run.
    allrows = [summarize(json.loads(p.read_text()))
               for p in sorted(a.out.glob("*.json"))]
    cols = ["stem", "turns", "words", "mean_score", "low_frac", "turns_over_30s"]
    with open(a.out / "_summary.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in sorted(allrows, key=lambda r: r["mean_score"]):
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"\nwrote {len(rows)} alignments -> {a.out}  "
          f"(summary, worst first: {a.out / '_summary.tsv'})")
    if failed:
        print(f"{len(failed)} FAILED:", *(f"  {s}: {e}" for s, e in failed),
              sep="\n", file=sys.stderr)


if __name__ == "__main__":
    main()
