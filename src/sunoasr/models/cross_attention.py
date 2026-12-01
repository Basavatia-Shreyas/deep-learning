"""Catalog cross-attention with a zero-initialized output projection.

What this computes
------------------
Every encoder frame asks "does anything in this patient's catalog sound like
what I am hearing right now?"  The frame is the query; catalog entries are keys
and values; the answer is a context vector added back onto the frame.

Two design decisions carry the whole module.

1. THE NO-MATCH SENTINEL (index 0, supplied by BiasEncoder)
   Softmax output sums to 1.  With a catalog of only real drugs, every frame --
   including silence, including "how are you feeling today" -- is forced to
   distribute its full attention mass across drug names.  There is no way to
   say "none of these."  The model's only escape is to make the context vector
   small via the value projection, which it does badly and at the cost of also
   weakening real matches.

   The sentinel is a learned slot that absorbs that mass.  Abstention becomes
   representable: attention to index 0 means "nothing here."  The attention
   weight on the sentinel is also directly readable as a confidence signal, and
   it is what the bias loss supervises on negative catalogs.

   The sentinel's VALUE is fixed at zero, and the output projection has no
   bias. Attending to "nothing here" must contribute nothing. With a learned
   sentinel value (or an output bias), frames that attend to the sentinel --
   ~99% of all frames -- receive the same learned shift W_o v_sentinel + b_o.
   That is a catalog-independent offset on every encoder state: an extra
   fine-tune of the frozen backbone, trained on the Stage-2 mix. It ignores the
   medication list and it overfit (val ASR loss rose from the Stage-1 baseline
   in the first sweep). With a zero value, delta is nonzero only where
   attention lands on a real catalog entry, so drug-free audio is untouched.

   The sentinel also gets a learned logit offset, initialised to SENTINEL_INIT.
   Without it attention starts uniform, so the sentinel holds only 1/K of the
   mass and every frame attends mostly to (random) real entries -- the same
   catalog-independent-shift shortcut through the entries' values. Starting
   "closed" (sentinel ~0.8 at K=100, ~0.95 at K=20) means the adapter has to
   learn to open on a drug instead of learning to close everywhere else.

2. ZERO-INITIALIZED OUTPUT PROJECTION
   `self.out` starts at exactly zero, so `delta = 0` and the wrapped ASR model
   reproduces its unbiased output bit for bit at step 0.  Training then departs
   from a known-good model instead of a randomly perturbed one.  Without this,
   the first few hundred steps inject noise into a frozen encoder's hidden
   states and the ASR loss spikes; with a frozen backbone it may never recover,
   because nothing else in the model can compensate.

   Same trick as LoRA's zero-init B matrix and ControlNet's zero convolutions.
   It is worth an ablation figure -- the loss curves are strikingly different.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CatalogCrossAttention(nn.Module):
    """Multi-head cross-attention from audio frames to catalog entries.

    forward() returns (delta, scores, attn):
        delta  (B, T, out_dim)  to be ADDED to the encoder hidden states
        scores (B, T, K)        pre-softmax, head-averaged. Use these for any
                                log-probability loss: log_softmax(scores) is
                                stable, log(softmax(scores)) is not.
        attn   (B, T, K)        post-softmax probabilities, head-averaged,
                                for the utterance loss and for plotting.
    """

    SENTINEL_INIT = 6.0     # logit head start for "no match"; see module docstring

    def __init__(self, query_dim: int, bias_dim: int, out_dim: int,
                 n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if bias_dim % n_heads != 0:
            raise ValueError(f"bias_dim {bias_dim} must be divisible by n_heads {n_heads}")
        self.h = n_heads
        self.dim = bias_dim
        self.head_dim = bias_dim // n_heads

        self.q = nn.Linear(query_dim, bias_dim, bias=False)
        self.k = nn.Linear(bias_dim, bias_dim, bias=False)
        self.v = nn.Linear(bias_dim, bias_dim, bias=False)
        self.out = nn.Linear(bias_dim, out_dim, bias=False)   # no bias: see docstring
        self.sentinel_logit = nn.Parameter(torch.tensor(self.SENTINEL_INIT))
        self.drop = nn.Dropout(dropout)

        # The whole point. Do not "improve" this to xavier_uniform_.
        nn.init.zeros_(self.out.weight)

    def forward(self, query: torch.Tensor, catalog_emb: torch.Tensor,
                catalog_mask: torch.Tensor):
        """
        query        (B, T, query_dim)   encoder hidden states
        catalog_emb  (B, K, bias_dim)    from BiasEncoder, sentinel at index 0
        catalog_mask (B, K) bool         True = real entry
        """
        if query.dim() != 3:
            raise ValueError(f"query must be (B, T, D), got {tuple(query.shape)}")
        B, T, _ = query.shape
        if catalog_emb.shape[0] != B or catalog_mask.shape[0] != B:
            raise ValueError("batch size mismatch between query and catalog")
        if catalog_emb.shape[1] != catalog_mask.shape[1]:
            raise ValueError("catalog_emb and catalog_mask disagree on K")
        # An all-masked row makes every logit -inf, softmax returns NaN, and the
        # NaN propagates into every parameter on the backward pass. The sentinel
        # guarantees at least one live slot, so this only fires if someone built
        # the context by hand.
        if not bool(catalog_mask.any(dim=-1).all()):
            raise ValueError("every catalog row must have >=1 unmasked entry "
                             "(did you forget the sentinel?)")

        Q = self.q(query).view(B, T, self.h, self.head_dim).transpose(1, 2)
        K = self.k(catalog_emb).view(B, -1, self.h, self.head_dim).transpose(1, 2)
        V = self.v(catalog_emb).view(B, -1, self.h, self.head_dim).transpose(1, 2)
        # Sentinel (index 0) carries a zero value: "no match" adds nothing.
        V = torch.cat([torch.zeros_like(V[:, :, :1]), V[:, :, 1:]], dim=2)

        scores = (Q @ K.transpose(-2, -1)) / self.head_dim ** 0.5   # (B,h,T,K)
        offset = torch.zeros(scores.shape[-1], dtype=scores.dtype, device=scores.device)
        offset[0] = 1.0
        scores = scores + self.sentinel_logit.to(scores.dtype) * offset
        # Mask BEFORE softmax. Masking after renormalizes nothing and silently
        # trains the model to attend to padding slots.
        scores = scores.masked_fill(~catalog_mask[:, None, None, :], float("-inf"))

        attn = scores.softmax(dim=-1)
        ctx = (attn @ V).transpose(1, 2).reshape(B, T, self.dim)
        delta = self.out(self.drop(ctx))

        # Average heads for the losses and for plotting. Keep -inf out of the
        # returned scores so downstream log_softmax does not see NaN after the
        # mean; -1e9 is finite and softmaxes to ~0.
        safe = scores.masked_fill(~catalog_mask[:, None, None, :], -1e9)
        return delta, safe.mean(dim=1), attn.mean(dim=1)

    @torch.no_grad()
    def is_identity(self, tol: float = 0.0) -> bool:
        """True while the adapter is still an exact no-op. Assert this at step 0."""
        return bool(self.out.weight.abs().max() <= tol)
