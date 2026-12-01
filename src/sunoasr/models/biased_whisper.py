"""Inject the catalog into Whisper without touching its weights.

Where the injection goes
------------------------
Whisper is an encoder-decoder.  The audio goes through the encoder once; the
decoder then cross-attends to the encoder's hidden states at every output step.
So the cheapest place to inject patient context is the encoder OUTPUT:

    h            = whisper.encoder(mel)              (B, T, d_model)
    delta, ...   = injector(h, catalog_emb, mask)
    h            = h + delta                          <-- injection
    tokens       = whisper.decoder(h, ...)

One injection, computed once per utterance, and every decoder step and every
beam sees it for free.  Injecting into the decoder instead would mean
recomputing cross-attention at each step for no extra information.

Why a forward hook
------------------
`generate()` calls the encoder internally, so there is no clean place to pass
an extra argument through.  The hook pattern sets the catalog on the wrapper
first and lets the hook pick it up, which works identically for teacher-forced
training and for beam-search generation (the encoder runs before beam
expansion, so the delta is computed once and broadcast).

Freezing
--------
Stage 2 trains ONLY the bias encoder and the injector -- a few million
parameters on top of a frozen 244M Whisper.  That is what makes the attribution
clean: any change in the output is caused by the adapter, because nothing else
moved.  Call `freeze_base()` and then assert the trainable count.
"""

from __future__ import annotations

import contextlib
from typing import Sequence

import torch
import torch.nn as nn

from .bias_encoder import BiasEncoder, CatalogContext
from .cross_attention import CatalogCrossAttention


class BiasedWhisper(nn.Module):
    """Whisper + patient-catalog cross-attention adapter.

    Example
    -------
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        proc  = WhisperProcessor.from_pretrained("openai/whisper-small")
        base  = WhisperForConditionalGeneration.from_pretrained("checkpoints/stage1")
        model = BiasedWhisper(base, d_bias=256, n_heads=4).freeze_base()

        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        ids   = model.generate(feats, catalogs=[["metoprolol", "lisinopril"]],
                               max_new_tokens=128)
        print(proc.batch_decode(ids, skip_special_tokens=True))
    """

    def __init__(self, whisper: nn.Module, *, d_bias: int = 256, n_heads: int = 4,
                 dropout: float = 0.1, use_phonemes: bool = True,
                 inject_layer: int | None = None):
        super().__init__()
        self.whisper = whisper
        d_model = whisper.config.d_model

        self.bias_encoder = BiasEncoder(d_bias=d_bias, dropout=dropout,
                                        use_phonemes=use_phonemes)
        self.injector = CatalogCrossAttention(
            query_dim=d_model, bias_dim=d_bias, out_dim=d_model,
            n_heads=n_heads, dropout=dropout)

        self._ctx: CatalogContext | None = None
        self.last_attn: torch.Tensor | None = None
        self.last_scores: torch.Tensor | None = None

        encoder = whisper.model.encoder
        target = encoder if inject_layer is None else encoder.layers[inject_layer]
        self.inject_layer = inject_layer
        self._handle = target.register_forward_hook(self._hook, with_kwargs=False)

    # ---------------- hook ----------------

    def _hook(self, module, args, output):
        if self._ctx is None:
            return output

        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output.last_hidden_state

        ctx = self._ctx
        if ctx.emb.shape[0] != h.shape[0]:
            raise RuntimeError(
                f"catalog batch {ctx.emb.shape[0]} != audio batch {h.shape[0]}. "
                "Pass exactly one catalog per utterance.")

        delta, scores, attn = self.injector(h, ctx.emb.to(h.dtype), ctx.mask)
        self.last_attn, self.last_scores = attn, scores
        h = h + delta

        if is_tuple:
            return (h,) + tuple(output[1:])
        output.last_hidden_state = h
        return output

    @contextlib.contextmanager
    def catalog(self, catalogs: Sequence[Sequence[str]] | None):
        """Scope the active catalog. Everything inside sees it; nothing outside does.

            with model.catalog([["metoprolol"]]):
                out = model.whisper(input_features=feats, labels=labels)

        `catalogs=None` runs the UNBIASED model, which is how you produce the
        paired no-catalog hypothesis for the over-correction metric from the
        exact same weights.
        """
        prev = self._ctx
        self._ctx = (self.bias_encoder(catalogs) if catalogs is not None else None)
        try:
            yield self
        finally:
            self._ctx = prev

    # ---------------- forward / generate ----------------

    def forward(self, input_features: torch.Tensor,
                catalogs: Sequence[Sequence[str]] | None = None, **kw):
        """Teacher-forced forward. Pass `labels=` through to get the ASR loss.

        Returns the HuggingFace Seq2SeqLMOutput; the attention used for the
        bias loss is on `self.last_attn` / `self.last_scores`.
        """
        with self.catalog(catalogs):
            return self.whisper(input_features=input_features, **kw)

    @torch.no_grad()
    def generate(self, input_features: torch.Tensor,
                 catalogs: Sequence[Sequence[str]] | None = None, **kw):
        with self.catalog(catalogs):
            return self.whisper.generate(input_features, **kw)

    # ---------------- parameter management ----------------

    def freeze_base(self) -> "BiasedWhisper":
        for p in self.whisper.parameters():
            p.requires_grad = False
        self.whisper.eval()               # also disables dropout in the backbone
        return self

    def unfreeze_base(self) -> "BiasedWhisper":
        for p in self.whisper.parameters():
            p.requires_grad = True
        return self

    def adapter_parameters(self):
        yield from self.bias_encoder.parameters()
        yield from self.injector.parameters()

    def param_counts(self) -> dict[str, int]:
        base = sum(p.numel() for p in self.whisper.parameters())
        bias_enc = sum(p.numel() for p in self.bias_encoder.parameters())
        inj = sum(p.numel() for p in self.injector.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"whisper": base, "bias_encoder": bias_enc, "injector": inj,
                "adapter_total": bias_enc + inj, "trainable": train}

    def train(self, mode: bool = True):
        """Keep the frozen backbone in eval mode even when the adapter trains.

        Without this, `model.train()` re-enables Whisper's dropout. The weights
        would not change, but the hidden states the adapter sees would be noisy
        and different every epoch, which makes the adapter learn to compensate
        for dropout noise instead of learning the catalog.
        """
        super().train(mode)
        if not any(p.requires_grad for p in self.whisper.parameters()):
            self.whisper.eval()
        return self

    # ---------------- state dict: adapter only ----------------

    def adapter_state_dict(self) -> dict:
        """Just the adapter. ~5 MB instead of ~1 GB.

        Stage 1 produced the backbone; it is already on disk. Saving it again
        inside every lambda-sweep checkpoint will fill your PACE scratch quota
        and the run will die at epoch 4 of 10.
        """
        return {"bias_encoder": self.bias_encoder.state_dict(),
                "injector": self.injector.state_dict(),
                "config": {"d_bias": self.bias_encoder.d_bias,
                           "n_heads": self.injector.h,
                           "use_phonemes": self.bias_encoder.use_phonemes,
                           "inject_layer": self.inject_layer}}

    def load_adapter_state_dict(self, sd: dict) -> "BiasedWhisper":
        if "out.bias" in sd["injector"]:
            raise ValueError(
                "this adapter was trained before the zero-value sentinel fix (it has an "
                "output bias, so it shifted every frame regardless of the catalog). "
                "Retrain it with the current code.")
        self.bias_encoder.load_state_dict(sd["bias_encoder"])
        self.injector.load_state_dict(sd["injector"])
        return self

    def remove_hook(self) -> None:
        """Detach the hook. Call before pickling the model or the handle leaks."""
        self._handle.remove()
