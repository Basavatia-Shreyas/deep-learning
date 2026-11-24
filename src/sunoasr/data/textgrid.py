"""Minimal Praat TextGrid reader.

PriMock57 ships transcripts as TextGrid (confirmed in the repo's
transcripts/README.md), not as plain text. Each utterance is an Interval with
xmin, xmax and text, and the two speakers are on separate tiers -- which is
also how the audio is recorded, one channel per speaker.

Two tags appear in the text and both need handling, not deleting:
    <UNSURE>...</UNSURE>   the transcriber was not confident in the enclosed words
    <UNIN/>                an unintelligible section

`clean()` must strip the CLOSING tag too. Stripping only "<UNSURE>" once left
"</UNSURE>" in every reference, which normalization turned into a fake word
"/unsure" -- one guaranteed deletion per uncertain span.

`<UNIN/>` marks missing words. An utterance containing one has an incomplete
reference, so scoring against it charges the model for words the transcriber
could not hear either. Drop those utterances from the test set
(`drop_unintelligible=True`) and report how many you dropped.

No dependency on the `textgrid` package: the format is simple, the package is
another pin to fight with NeMo over, and a parser you can read is a parser you
can debug when a file turns out to be in short form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

UNSURE = "<UNSURE>"
UNINTELLIGIBLE = "<UNIN/>"
# Any markup tag: <UNSURE>, </UNSURE>, <UNIN/>, and anything else of that shape.
_TAG = re.compile(r"</?\s*[A-Za-z][A-Za-z0-9_]*\s*/?>")


@dataclass(frozen=True)
class Interval:
    xmin: float
    xmax: float
    text: str

    @property
    def duration(self) -> float:
        return self.xmax - self.xmin

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def has_unintelligible(self) -> bool:
        return UNINTELLIGIBLE in self.text

    @property
    def is_unsure(self) -> bool:
        return UNSURE in self.text

    def clean(self) -> str:
        """Strip the transcriber tags, leaving the words."""
        t = _TAG.sub(" ", self.text)
        t = re.sub(r"\s+([,.?!;:])", r"\1", t)   # "how </UNSURE>." -> "how."
        return re.sub(r"\s+", " ", t).strip()


@dataclass
class Tier:
    name: str
    intervals: list[Interval]


_NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


def parse_textgrid(path: str | Path) -> list[Tier]:
    """Parse long-form or short-form TextGrid into tiers of intervals.

    Tolerant: unknown keys are skipped, PointTiers are returned with an empty
    interval list rather than raising. Raises only if no tier is found at all,
    which means the file is not a TextGrid.
    """
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    if "ooTextFile" not in raw and "IntervalTier" not in raw:
        raise ValueError(f"{path} does not look like a TextGrid")

    tiers = _parse_long(raw)
    if not tiers:
        tiers = _parse_short(raw)
    if not tiers:
        raise ValueError(f"{path}: no tiers found")
    return tiers


def _unquote(s: str) -> str:
    s = s.strip()
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        s = s[1:-1]
    return s.replace('""', '"')


def _parse_long(raw: str) -> list[Tier]:
    tiers: list[Tier] = []
    # Split on tier headers; everything up to the next 'class =' belongs to it.
    chunks = re.split(r'class\s*=\s*"(IntervalTier|TextTier|PointTier)"', raw)
    # chunks = [preamble, class1, body1, class2, body2, ...]
    for i in range(1, len(chunks) - 1, 2):
        cls, body = chunks[i], chunks[i + 1]
        m = re.search(r'name\s*=\s*("(?:[^"]|"")*")', body)
        name = _unquote(m.group(1)) if m else f"tier{len(tiers)+1}"
        intervals: list[Interval] = []
        if cls == "IntervalTier":
            pat = re.compile(
                r"xmin\s*=\s*" + _NUM + r"\s*\n?\s*xmax\s*=\s*" + _NUM
                + r'\s*\n?\s*text\s*=\s*("(?:[^"]|"")*")', re.MULTILINE)
            for mm in pat.finditer(body):
                intervals.append(Interval(float(mm.group(1)), float(mm.group(2)),
                                          _unquote(mm.group(3))))
        tiers.append(Tier(name=name, intervals=intervals))
    return tiers


def _parse_short(raw: str) -> list[Tier]:
    """Short form: bare values, one per line, no keys.

    Anchors on the first quoted tier-class line and reads the tier count from
    the line immediately before it, rather than counting a fixed number of
    header lines. Praat is inconsistent about whether `<exists>` is present,
    so a fixed offset works on files from one version and silently returns no
    tiers on files from another.
    """
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    classes = ('"IntervalTier"', '"TextTier"', '"PointTier"')
    first = next((k for k, l in enumerate(lines) if l in classes), None)
    if first is None or first == 0:
        return []
    try:
        n_tiers = int(float(lines[first - 1]))
    except ValueError:
        return []

    tiers: list[Tier] = []
    i = first
    for _ in range(max(n_tiers, 0)):
        if i + 4 >= len(lines) or lines[i] not in classes:
            break
        cls = _unquote(lines[i]); i += 1
        name = _unquote(lines[i]); i += 1
        i += 2                                  # tier xmin, xmax
        try:
            n = int(float(lines[i]))
        except ValueError:
            break
        i += 1
        intervals: list[Interval] = []
        if cls == "IntervalTier":
            for _ in range(n):
                if i + 2 >= len(lines):
                    break
                try:
                    xmin, xmax = float(lines[i]), float(lines[i + 1])
                except ValueError:
                    break
                intervals.append(Interval(xmin, xmax, _unquote(lines[i + 2])))
                i += 3
        else:
            i += 2 * n
        tiers.append(Tier(name=name, intervals=intervals))
    return tiers


def utterances(path: str | Path, *, min_duration: float = 0.3,
               max_duration: float = 30.0,
               drop_unintelligible: bool = True,
               drop_unsure: bool = False) -> list[tuple[str, Interval]]:
    """Flatten a TextGrid to (tier_name, interval), filtered and in time order.

    max_duration defaults to 30s because that is Whisper's receptive field.
    A longer segment is silently truncated by the feature extractor and the
    tail of the reference has no audio behind it, which shows up as a wall of
    deletions you will spend an afternoon misdiagnosing.
    """
    out: list[tuple[str, Interval]] = []
    for tier in parse_textgrid(path):
        for iv in tier.intervals:
            if iv.is_empty:
                continue
            if drop_unintelligible and iv.has_unintelligible:
                continue
            if drop_unsure and iv.is_unsure:
                continue
            if not (min_duration <= iv.duration <= max_duration):
                continue
            out.append((tier.name, iv))
    out.sort(key=lambda p: p[1].xmin)
    return out
