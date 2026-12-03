"""PyTorch Dataset over the manifest.

Returns everything a training step needs, including the sampled catalog, so
that the catalog is drawn ONCE per (epoch, index) and is reproducible. Drawing
catalogs inside the training loop with a global RNG makes two lambda values see
different data and the sweep uninterpretable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..catalog.sampler import CatalogSampler, SamplerConfig
from ..normalize import atomize, normalize_for_scoring
from .segment import Utt, read_manifest
from .term_weights import consistency_weights, token_weights

SR = 16_000
WHISPER_WINDOW_S = 30.0
WHISPER_FRAMES_PER_S = 50          # after the 2x conv stride: 3000 mel / 2 / 30 s
WHISPER_MAX_FRAMES = 1500


def frames_for(duration_s: float) -> int:
    """Valid encoder frames for an utterance of this length.

    Whisper pads every input to 30 s, so a 4 s clip is 200 real frames followed
    by 1300 frames of padded silence. Pass the resulting mask to the bias loss
    or it will max-pool attention over that padding. See
    `models.losses.bias_loss_utterance`.
    """
    n = int(math.ceil(max(duration_s, 0.0) * WHISPER_FRAMES_PER_S))
    return max(1, min(n, WHISPER_MAX_FRAMES))


def load_segment(path: str | Path, start: float, end: float, sr: int = SR
                 ) -> np.ndarray:
    """Load [start, end) seconds as float32 mono at `sr`.

    Uses soundfile's frame offset so a 3-second clip from a 10-minute file
    reads 3 seconds, not 10 minutes. librosa is the fallback because it
    handles mp3 (Fareez) which older libsndfile builds do not.
    """
    import soundfile as sf

    path = str(path)
    try:
        info = sf.info(path)
        file_sr = info.samplerate
        offset = int(max(start, 0.0) * file_sr)
        n = -1 if end is None or end < 0 else int(max(end - start, 0.0) * file_sr)
        audio, got_sr = sf.read(path, start=offset,
                                frames=n if n > 0 else -1, dtype="float32",
                                always_2d=True)
        audio = audio.mean(axis=1)                   # mono
    except Exception:
        import librosa
        dur = None if (end is None or end < 0) else max(end - start, 0.0)
        audio, got_sr = librosa.load(path, sr=sr, offset=max(start, 0.0),
                                     duration=dur, mono=True)
        return audio.astype(np.float32)

    if got_sr != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=got_sr, target_sr=sr)
    return audio.astype(np.float32)


@dataclass
class Example:
    uid: str
    encounter_id: str
    input_features: torch.Tensor       # (80, 3000) or (128, 3000) for large-v3
    labels: torch.Tensor               # (L,) token ids
    n_frames: int                      # valid encoder frames
    catalog: list[str]                 # real entries, sentinel NOT included
    targets: list[int]                 # aligned with `catalog`
    sentinel_target: int
    text: str                          # raw reference
    text_norm: str                     # normalized + atomized reference
    token_weights: torch.Tensor | None = None   # (L,) aligned with labels; None = unweighted
    kl_weights: torch.Tensor | None = None      # (L,) consistency-loss weights; None = off


class ClinicalASRDataset(Dataset):
    """Manifest -> Whisper features + labels + a sampled patient catalog.

    Args:
        utts: utterances for ONE split (use `splits.apply_splits`).
        processor: a WhisperProcessor.
        sampler: catalog sampler. None disables catalog sampling, which is what
            you want for Stage 1 (domain fine-tuning, no biasing).
        epoch: set it every epoch via `set_epoch` so catalogs vary but stay
            reproducible.
        term_weight: loss weight for tokens spelling a term that is spoken in
            the clip AND on its sampled list (see `data.term_weights`).
            1.0 (default) = no weights, the original objective.
        allow_unaligned: Fareez records carry `needs_alignment` and are longer
            than Whisper's window. They are REFUSED by default: including them
            silently truncates the audio while keeping the full reference, and
            the resulting deletions look like a model failure.
    """

    def __init__(self, utts: Sequence[Utt], processor, *,
                 sampler: CatalogSampler | None = None,
                 drug_phrases: Sequence[str] = (),
                 epoch: int = 0,
                 language: str = "en",
                 task: str = "transcribe",
                 max_label_len: int = 448,
                 allow_unaligned: bool = False,
                 drop_fillers: bool = False,
                 term_weight: float = 1.0, consistency: bool = False):
        bad = [u for u in utts if "needs_alignment" in u.flags]
        if bad and not allow_unaligned:
            raise ValueError(
                f"{len(bad)} utterances are flagged 'needs_alignment' "
                f"(e.g. {bad[0].uid}). They are whole interviews with no "
                "timings and exceed Whisper's 30 s window. Align them, chunk "
                "them, or filter them out; pass allow_unaligned=True only if "
                "you have decided to accept truncation.")
        long = [u for u in utts if u.duration > WHISPER_WINDOW_S]
        if long and not allow_unaligned:
            raise ValueError(
                f"{len(long)} utterances exceed {WHISPER_WINDOW_S}s "
                f"(longest {max(u.duration for u in long):.1f}s). Re-run "
                "segment.py with --max-duration 30.")

        self.utts = list(utts)
        self.processor = processor
        self.sampler = sampler
        self.drug_phrases = list(drug_phrases)
        self.epoch = epoch
        self.max_label_len = max_label_len
        self.drop_fillers = drop_fillers
        self.term_weight = float(term_weight)
        self.consistency = bool(consistency)
        tok = processor.tokenizer
        self._special = set(tok.all_special_ids)
        tok.set_prefix_tokens(language=language, task=task)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int) -> Example:
        u = self.utts[i]
        audio = load_segment(u.audio_path, u.start, u.end)
        feats = self.processor.feature_extractor(
            audio, sampling_rate=SR, return_tensors="pt").input_features[0]

        labels = self.processor.tokenizer(u.text, return_tensors="pt").input_ids[0]
        if labels.numel() > self.max_label_len:
            labels = labels[:self.max_label_len]

        if self.sampler is not None:
            c = self.sampler.sample(u.text, epoch=self.epoch, idx=i)
            catalog, targets, sent = c.entries, c.targets, c.sentinel_target
            spoken = list(c.spoken)
        else:
            catalog, targets, sent, spoken = [], [], 1, []

        weights = None
        if self.term_weight != 1.0:
            on_list = [e for e, t in zip(catalog, targets) if t]
            weights = token_weights(labels.tolist(), self.processor.tokenizer, on_list,
                                    self.term_weight, self._special)

        kl_w = None
        if self.consistency:
            on = [e for e, t in zip(catalog, targets) if t]
            off = [x for x in spoken if x not in set(on)]
            kl_w = consistency_weights(labels.tolist(), self.processor.tokenizer, on, off,
                                       max(self.term_weight, 1.0), self._special)

        norm = normalize_for_scoring(u.text, drop_fillers=self.drop_fillers)
        return Example(
            uid=u.uid, encounter_id=u.encounter_id,
            input_features=feats, labels=labels,
            n_frames=frames_for(audio.shape[0] / SR),
            catalog=catalog, targets=targets, sentinel_target=sent,
            text=u.text, text_norm=atomize(norm, self.drug_phrases),
            token_weights=weights, kl_weights=kl_w)


def load_split(manifest: str | Path, splits_file: str | Path, split: str
               ) -> list[Utt]:
    import json
    utts = read_manifest(manifest)
    splits = json.loads(Path(splits_file).read_text())
    if split not in splits:
        raise KeyError(f"{split!r} not in {sorted(splits)}")
    keep = set(splits[split])
    return [u for u in utts if u.encounter_id in keep]
