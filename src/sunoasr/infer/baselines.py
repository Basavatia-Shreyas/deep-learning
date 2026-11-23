"""The baseline ladder. Without these the adapter's number means nothing.

B1  unbiased            Stage-1 model, no catalog. The floor.
B2  prompt biasing      Whisper's own text-conditioning path. Free, and the
                        thing a reviewer will ask why you did not just do.
B3  hotword decoding    sherpa-onnx shallow fusion. Transducer-only, so it
                        needs Zipformer/Parakeet, not Whisper. The strongest
                        non-learned competitor.
B4  post-hoc matching   fuzzy-match the output against the catalog. The
                        "just fix it afterwards" approach, and the one a
                        developer in the PriMock57 discussion thread actually
                        shipped.

B2: the API correction worth knowing
------------------------------------
`initial_prompt` is the openai-whisper / whisper.cpp parameter. In HuggingFace
Transformers the equivalent is `prompt_ids`, built with
`processor.get_prompt_ids(text)`. Designing an experiment around
`initial_prompt` and then running it through Transformers silently does
nothing -- the kwarg is accepted and ignored by `generate`, so you get the
unbiased output and conclude prompting does not work.

B4: why it is a real baseline and not a strawman
------------------------------------------------
Fuzzy post-correction is cheap and often works. It also cannot recover
information the acoustic model discarded, and it over-corrects without any way
to abstain -- which is exactly the behaviour the over-correction rate exists to
expose. Measure it; do not assume it.
"""

from __future__ import annotations

import re
from typing import Sequence

from ..normalize import normalize_for_scoring

# torch is imported lazily inside B1/B2 so that B3 (a command-line builder) and
# B4 (pure string matching) stay importable and testable without it.


# ------------------------------------------------------------------ B1 / B2

def b1_unbiased(model, processor, audio_path: str, *, device,
                start: float = 0.0, end: float = -1.0,
                num_beams: int = 1, max_new_tokens: int = 200) -> str:
    """Transcribe [start, end) of `audio_path` with no biasing.

    Pass the utterance's start/end. The defaults read the whole file, and
    Whisper then sees only its first 30 s -- for a manifest utterance that is
    the wrong audio entirely.
    """
    import torch

    from ..data.dataset import SR, load_segment

    audio = load_segment(audio_path, start, end)
    feats = processor.feature_extractor(
        audio, sampling_rate=SR, return_tensors="pt").input_features.to(device)
    whisper = getattr(model, "whisper", model)
    with torch.no_grad():
        ids = whisper.generate(feats, language="en", task="transcribe",
                               num_beams=num_beams, max_new_tokens=max_new_tokens)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def b2_prompt(model, processor, audio_path: str, catalog: Sequence[str], *,
              device, start: float = 0.0, end: float = -1.0,
              num_beams: int = 1, max_new_tokens: int = 200,
              max_prompt_entries: int = 40) -> str:
    """Whisper prompt conditioning via `prompt_ids` (NOT `initial_prompt`).

    Whisper's prompt window is 224 tokens, shared with the generated text. A
    100-entry drug list will not fit and the overflow is silently dropped from
    the FRONT, so the entries you care about may never reach the model. Cap the
    entry count and say in the paper what the cap was -- otherwise B2 looks
    weaker than it is for a reason that has nothing to do with prompting.
    """
    import torch

    from ..data.dataset import SR, load_segment

    audio = load_segment(audio_path, start, end)
    feats = processor.feature_extractor(
        audio, sampling_rate=SR, return_tensors="pt").input_features.to(device)
    whisper = getattr(model, "whisper", model)

    prompt = ", ".join(list(catalog)[:max_prompt_entries])
    prompt_ids = processor.get_prompt_ids(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        ids = whisper.generate(feats, prompt_ids=prompt_ids, language="en",
                               task="transcribe", num_beams=num_beams,
                               max_new_tokens=max_new_tokens)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    # generate() echoes the prompt back at the start of the decode; strip it or
    # every catalog entry counts as an insertion and B2's WER is absurd.
    if prompt and text.lower().startswith(prompt.lower()):
        text = text[len(prompt):].lstrip(" ,.")
    return text


# ------------------------------------------------------------------ B3

def b3_hotword_command(model_dir: str, audio_path: str, hotwords_file: str, *,
                       hotwords_score: float = 2.0, modeling_unit: str = "bpe",
                       bpe_vocab: str | None = None) -> list[str]:
    """Build the sherpa-onnx command line for hotword decoding.

    Every constraint below is from the official sherpa-onnx hotwords docs:

      * TRANSDUCER MODELS ONLY. "Only transducer models support hotwords in
        sherpa-onnx." Whisper is an attention encoder-decoder, so B3 cannot run
        on it -- this baseline requires the Zipformer or Parakeet arm. That is
        a finding worth stating, not a gap to apologise for.
      * `--decoding-method=modified_beam_search` is REQUIRED. The default
        greedy_search does not support hotwords and will run happily while
        ignoring every one of them.
      * `--modeling-unit=bpe` for English (`cjkchar` for Chinese,
        `cjkchar+bpe` for mixed).
      * `--bpe-vocab` needs `bpe.vocab`, NOT `bpe.model`. sherpa-onnx uses its
        own sentencepiece encoder. If your model directory only has bpe.model,
        generate the vocab with the repo's `script/export_bpe_vocab.py`.

    The score is applied PER MATCHED TOKEN, so a long drug name accumulates
    more boost than a short one. Raw scores are therefore not comparable across
    terms of different length -- normalize by token count before you report a
    catalog-size ablation, or the trend you plot is partly a name-length
    artifact.
    """
    cmd = [
        "sherpa-onnx",
        f"--encoder={model_dir}/encoder.onnx",
        f"--decoder={model_dir}/decoder.onnx",
        f"--joiner={model_dir}/joiner.onnx",
        f"--tokens={model_dir}/tokens.txt",
        "--decoding-method=modified_beam_search",
        f"--modeling-unit={modeling_unit}",
        f"--hotwords-file={hotwords_file}",
        f"--hotwords-score={hotwords_score}",
    ]
    if bpe_vocab:
        cmd.append(f"--bpe-vocab={bpe_vocab}")
    cmd.append(audio_path)
    return cmd


def write_hotwords_file(path: str, catalog: Sequence[str],
                        per_word_score: float | None = None) -> None:
    """One entry per line. Per-word boost syntax: `hotword :3.5`.

    The space before the colon is required, and the score must come last.
    """
    with open(path, "w", encoding="utf-8") as fh:
        for entry in catalog:
            e = normalize_for_scoring(entry).upper()
            fh.write(f"{e} :{per_word_score}\n" if per_word_score else f"{e}\n")


# ------------------------------------------------------------------ B4

def b4_fuzzy_postcorrect(text: str, catalog: Sequence[str], *,
                         threshold: float = 0.82,
                         max_ngram: int = 3) -> tuple[str, list[tuple[str, str]]]:
    """Replace near-miss spans with the closest catalog entry.

    Returns (corrected_text, substitutions_made).

    `threshold` IS the whole baseline. Too low and it rewrites ordinary English
    into drug names; too high and it corrects nothing. Sweep it and report the
    curve rather than picking the value that flatters your method -- a reviewer
    will assume you did the latter if you report a single number.

    This has no way to abstain: given a catalog it will always prefer a catalog
    entry over an unrecognised word above the threshold, which is why its
    over-correction rate is the interesting column in the results table.

    WORD-COUNT MATCHING, AND WHY
    ----------------------------
    An n-gram span is compared ONLY against catalog entries with the same
    number of words. The obvious implementation -- compare every span of 1..3
    tokens against every entry -- has a bug that destroys exactly the
    information this project exists to protect:

        "take metroprolol 50 mg"
          span "metroprolol 50" vs "metoprolol" scores above threshold,
          consumes both tokens, and emits "metoprolol".
          THE DOSE IS GONE. Not wrong -- gone, silently.

    Matching word counts makes that impossible: a one-word entry can only
    replace a one-word span. Numeric tokens are excluded from spans as a second
    guard.
    """
    try:
        from rapidfuzz.distance import JaroWinkler
        sim = JaroWinkler.normalized_similarity
    except Exception:
        from difflib import SequenceMatcher
        def sim(a: str, b: str) -> float:          # noqa: E306
            return SequenceMatcher(None, a, b).ratio()

    by_len: dict[int, list[str]] = {}
    for c in catalog:
        n = normalize_for_scoring(c)
        if n:
            by_len.setdefault(len(n.split()), []).append(n)
    if not by_len:
        return text, []
    max_ngram = min(max_ngram, max(by_len))

    tokens = normalize_for_scoring(text).split()
    out: list[str] = []
    subs: list[tuple[str, str]] = []
    stop = {"and", "the", "for", "you", "take", "with", "your", "are", "was",
            "that", "this", "have", "has", "had", "not", "but", "any", "how",
            "mg", "mcg", "ml", "daily", "twice", "once", "day", "days"}
    numeric = re.compile(r"^[\d.]+$")

    i = 0
    while i < len(tokens):
        best: tuple[float, str, int] | None = None
        for n in range(min(max_ngram, len(tokens) - i), 0, -1):
            span_toks = tokens[i:i + n]
            if any(t in stop or numeric.match(t) for t in span_toks):
                continue
            span = " ".join(span_toks)
            if len(span) < 5:
                continue
            for c in by_len.get(n, ()):           # same word count only
                if abs(len(c) - len(span)) > 4:
                    continue
                sc = sim(span, c)
                if sc >= threshold and (best is None or sc > best[0]):
                    best = (sc, c, n)
            if best is not None:
                break
        if best is not None:
            original = " ".join(tokens[i:i + best[2]])
            if best[1] != original:
                subs.append((original, best[1]))
            out.append(best[1])
            i += best[2]
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out), subs
