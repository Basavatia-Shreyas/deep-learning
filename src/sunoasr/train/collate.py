"""Batch collation. Three things here are easy to get wrong and expensive.

1. LABEL PADDING MUST BE -100, not the tokenizer's pad id. HuggingFace's loss
   uses ignore_index=-100; padding with the pad token instead trains the model
   to emit padding and the loss looks fine while the output degrades.

2. THE BOS TOKEN. Whisper's tokenizer prepends the decoder start token, and
   `WhisperForConditionalGeneration` prepends it again internally. Strip it
   from the labels or every target is shifted by one -- the classic Whisper
   fine-tuning bug. Symptom: loss plateaus around 2-3 and the model emits
   plausible but systematically off-by-one text.

3. THE FRAME MASK. Whisper pads to 30 s, so most frames of a short utterance
   are silence. The bias loss max-pools over frames, so without this mask it
   pools over padding and learns from noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ..data.dataset import Example, WHISPER_MAX_FRAMES


@dataclass
class Batch:
    uids: list[str]
    encounter_ids: list[str]
    input_features: torch.Tensor       # (B, n_mels, 3000)
    labels: torch.Tensor               # (B, L) padded with -100
    frame_mask: torch.Tensor           # (B, T_enc) bool
    catalogs: list[list[str]]          # real entries; BiasEncoder adds the sentinel
    targets: torch.Tensor              # (B, K) float, index 0 = sentinel
    catalog_mask: torch.Tensor         # (B, K) bool
    texts: list[str]
    texts_norm: list[str]
    token_weights: torch.Tensor | None = None   # (B, L), 0 on padding
    kl_weights: torch.Tensor | None = None      # (B, L), 0 on padding; consistency loss

    def to(self, device) -> "Batch":
        return Batch(
            self.uids, self.encounter_ids,
            self.input_features.to(device), self.labels.to(device),
            self.frame_mask.to(device), self.catalogs,
            self.targets.to(device), self.catalog_mask.to(device),
            self.texts, self.texts_norm,
            None if self.token_weights is None else self.token_weights.to(device),
            None if self.kl_weights is None else self.kl_weights.to(device))


class Collator:
    """Build a Batch from Examples.

    Args:
        decoder_start_token_id: pass `model.config.decoder_start_token_id`. Any
            label sequence beginning with it has it stripped (see note 2).
        n_enc_frames: encoder output length. 1500 for every Whisper size.
    """

    def __init__(self, decoder_start_token_id: int | None = None,
                 n_enc_frames: int = WHISPER_MAX_FRAMES):
        self.bos = decoder_start_token_id
        self.T = n_enc_frames

    def __call__(self, batch: Sequence[Example]) -> Batch:
        B = len(batch)
        feats = torch.stack([ex.input_features for ex in batch])

        weighted = any(ex.token_weights is not None for ex in batch)
        with_kl = any(ex.kl_weights is not None for ex in batch)
        label_list, weight_list, kl_list = [], [], []
        for ex in batch:
            lab = ex.labels
            w = ex.token_weights if ex.token_weights is not None else torch.ones(lab.numel())
            kw = ex.kl_weights if ex.kl_weights is not None else torch.ones(lab.numel())
            if self.bos is not None and lab.numel() and int(lab[0]) == self.bos:
                lab, w, kw = lab[1:], w[1:], kw[1:]      # weights stay aligned with labels
            label_list.append(lab)
            weight_list.append(w)
            kl_list.append(kw)
        L = max(1, max(l.numel() for l in label_list))
        labels = torch.full((B, L), -100, dtype=torch.long)
        weights = torch.zeros(B, L, dtype=torch.float) if weighted else None
        klw = torch.zeros(B, L, dtype=torch.float) if with_kl else None
        for i, l in enumerate(label_list):
            labels[i, :l.numel()] = l
            if weighted:
                weights[i, :l.numel()] = weight_list[i]
            if with_kl:
                klw[i, :l.numel()] = kl_list[i]

        frame_mask = torch.zeros(B, self.T, dtype=torch.bool)
        for i, ex in enumerate(batch):
            frame_mask[i, :min(ex.n_frames, self.T)] = True

        catalogs = [ex.catalog for ex in batch]
        K = 1 + max((len(c) for c in catalogs), default=0)
        targets = torch.zeros(B, K, dtype=torch.float)
        catalog_mask = torch.zeros(B, K, dtype=torch.bool)
        catalog_mask[:, 0] = True                      # sentinel always live
        for i, ex in enumerate(batch):
            targets[i, 0] = float(ex.sentinel_target)
            n = len(ex.catalog)
            if n:
                targets[i, 1:1 + n] = torch.tensor(ex.targets, dtype=torch.float)
                catalog_mask[i, 1:1 + n] = True

        return Batch(
            uids=[ex.uid for ex in batch],
            encounter_ids=[ex.encounter_id for ex in batch],
            input_features=feats, labels=labels, frame_mask=frame_mask,
            catalogs=catalogs, targets=targets, catalog_mask=catalog_mask,
            texts=[ex.text for ex in batch],
            texts_norm=[ex.text_norm for ex in batch],
            token_weights=weights, kl_weights=klw)
