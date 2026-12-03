"""Loss functions.

The total objective is

    L = L_ASR + lambda * L_bias

L_ASR is whatever the backbone already optimizes (cross-entropy over decoder
tokens for Whisper, RNN-T loss for Parakeet).  L_bias is the new term: it
supervises WHERE the cross-attention looks, not just what comes out.

Why a separate bias term at all?  Because L_ASR alone gives the adapter almost
no gradient signal about the catalog.  A drug name is a few tokens out of a few
hundred in an utterance; the ASR loss averaged over tokens barely moves when it
changes, so the adapter has no incentive to learn a sharp catalog match and
instead settles into outputting a near-constant delta.  The bias loss makes
"attend to the entry that is actually being said, and to the sentinel when none
is" an explicit objective.

Two variants, in increasing cost:

    bias_loss_utterance   needs only which entries appear SOMEWHERE in the
                          utterance. No alignment required. Start here.
    bias_loss_frame       needs frame-level alignment (forced alignment or CTC
                          peaks). Sharper supervision, more machinery. This is
                          the stretch goal; do not block Stage 2 on it.

Choosing lambda
---------------
Sweep it; do not guess.  Too small and the adapter is a no-op (it already
starts as one -- see cross_attention zero-init -- so it simply stays there);
too large and the model learns to satisfy the attention objective while the
ASR output degrades, which shows up as a rising over-correction rate with a
falling medication error rate.  0.1, 0.3, 1.0, 3.0 is a reasonable grid.
Report WER and over-correction at every point, not just the best one.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100


def _bce(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Elementwise BCE on probabilities, written out by hand.

    F.binary_cross_entropy is banned under CUDA autocast (it raises even for
    float32 inputs), and the callers already clamp p into (eps, 1 - eps).
    """
    return -(t * torch.log(p) + (1.0 - t) * torch.log1p(-p))


def bias_loss_utterance(
    attn: torch.Tensor,
    targets: torch.Tensor,
    catalog_mask: torch.Tensor,
    *,
    frame_mask: torch.Tensor | None = None,
    supervise_sentinel: bool = True,
    sentinel_index: int = 0,
    pos_weight: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Binary cross-entropy on pooled attention, pooled differently per slot type.

    attn         (B, T, K) post-softmax attention probabilities
    targets      (B, K) 1 where the entry is spoken; index `sentinel_index`
                 carries the sentinel target (1 iff no real entry is correct),
                 exactly as `SampledCatalog.with_sentinel()` returns it
    catalog_mask (B, K) bool, True = real slot
    frame_mask   (B, T) bool, True = this frame covers real audio. PASS THIS
                 FOR WHISPER -- see the warning below.

    REAL ENTRIES ARE MAX-POOLED over time.  An entry is "attended" if ANY frame
    attends to it.  Mean-pooling would require a drug mentioned once in a
    30-second utterance to dominate the average, which pushes the model to
    attend to it at every frame -- precisely the behaviour that produces
    over-correction.

    THE SENTINEL IS MIN-POOLED, and this is not a detail.  Max-pooling the
    sentinel is wrong in a way that is easy to miss and fatal if you miss it:
    in any utterance that contains a drug, the sentinel still (correctly) holds
    almost all the attention during the other 90% of frames, so its max-pooled
    value is ~1.0.  With an utterance-level target of 0 the loss then charges a
    huge penalty for the sentinel doing exactly its job, and the gradient
    fights the mechanism the sentinel exists to provide.

    Min-pooling states the right requirement in both directions with one
    expression:
        positive utterance (sentinel target 0) -> SOME frame must release the
            sentinel, so min over frames should be low
        negative utterance (sentinel target 1) -> NO frame may release it, so
            min over frames should be high

    `supervise_sentinel=False` drops the term entirely.  That is a legitimate
    configuration, not a degraded one: because each attention row sums to 1,
    pushing every real entry's attention down on a negative catalog already
    forces the mass onto the sentinel implicitly.  Run both; the explicit term
    usually converges faster, and the ablation is worth a line in the paper.

    `pos_weight` compensates class imbalance: with a 100-entry catalog and one
    correct drug, 99% of slots are negative. Roughly (K - n_pos) / n_pos. Leave
    it None first and look at the attention heatmap before reaching for it.

    WHISPER PADS EVERY INPUT TO 30 SECONDS.  A 4-second utterance is 200 real
    frames followed by 1300 frames of padded silence, and the attention over
    those is unconstrained garbage. Max-pooling across them will report a
    confident match for a drug that was never said, so the loss trains on
    noise and the over-correction rate climbs for a reason you will not find
    by reading the model code. Compute it as
        n = ceil(duration_seconds * 50)        # Whisper: 50 encoder frames/s
        frame_mask[b, :n] = True
    and pass it. `collate.py` builds it for you.
    """
    if attn.dim() != 3:
        raise ValueError(f"attn must be (B, T, K), got {tuple(attn.shape)}")
    B, T, K = attn.shape
    if targets.shape != (B, K) or catalog_mask.shape != (B, K):
        raise ValueError(
            f"shape mismatch: attn {tuple(attn.shape)}, targets "
            f"{tuple(targets.shape)}, mask {tuple(catalog_mask.shape)}")
    if not 0 <= sentinel_index < K:
        raise ValueError(f"sentinel_index {sentinel_index} out of range for K={K}")
    if frame_mask is not None:
        if frame_mask.shape != (B, T):
            raise ValueError(
                f"frame_mask must be (B, T) = {(B, T)}, got {tuple(frame_mask.shape)}")
        if not bool(frame_mask.any(dim=-1).all()):
            raise ValueError("every frame_mask row must have >=1 valid frame")

    # float32 throughout: in bf16, 1 - 1e-6 rounds to 1.0 and log(1 - p) = -inf.
    a = attn.float().masked_fill(~catalog_mask[:, None, :], 0.0)
    if frame_mask is not None:
        fm = frame_mask[:, :, None]
        a_for_max = a.masked_fill(~fm, 0.0)       # 0 is the floor for a probability
        a_for_min = a.masked_fill(~fm, 1.0)       # 1 is the ceiling
    else:
        a_for_max = a_for_min = a

    tgt = targets.to(a.dtype)

    # ---- real entries: max-pool
    real = catalog_mask.clone()
    real[:, sentinel_index] = False
    pooled = a_for_max.max(dim=1).values.clamp(eps, 1.0 - eps)        # (B, K)
    loss = _bce(pooled, tgt)
    if pos_weight is not None:
        loss = loss * torch.where(tgt > 0.5,
                                  torch.full_like(pooled, float(pos_weight)),
                                  torch.ones_like(pooled))
    rm = real.to(loss.dtype)
    num = (loss * rm).sum()
    den = rm.sum()

    # ---- sentinel: min-pool
    if supervise_sentinel:
        s_min = a_for_min[:, :, sentinel_index].min(dim=1).values.clamp(eps, 1.0 - eps)
        s_loss = _bce(s_min, tgt[:, sentinel_index])
        num = num + s_loss.sum()
        den = den + float(B)

    return num / torch.as_tensor(den, dtype=num.dtype, device=num.device).clamp(min=1.0)


def weighted_token_ce(logits: torch.Tensor, labels: torch.Tensor,
                      weights: torch.Tensor) -> torch.Tensor:
    """Token cross-entropy as a WEIGHTED mean: sum(w * ce) / sum(w).

    logits (B, L, V) decoder logits (HF Whisper: logits[:, i] predicts labels[:, i])
    labels (B, L) with IGNORE (-100) on padding
    weights (B, L) per-token weights (see `data.term_weights`)

    With every weight 1 this equals the HuggingFace ASR loss. Dividing by the
    weight sum (not the token count) keeps the loss on the same scale, so the
    learning rate and gradient clipping need no retuning.
    """
    ce = F.cross_entropy(logits.float().transpose(1, 2), labels,
                         ignore_index=IGNORE, reduction="none")            # (B, L)
    w = weights.to(ce.dtype) * (labels != IGNORE).to(ce.dtype)
    return (ce * w).sum() / w.sum().clamp(min=1.0)


def consistency_kl(logits: torch.Tensor, base_logits: torch.Tensor,
                   labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean over tokens of KL(Stage 1 || adapter).

    `base_logits` come from the same model with no list (the adapter is then an
    exact no-op), so this is 0 wherever the adapter changes nothing. Padding
    (labels == IGNORE) is excluded.
    """
    lp = F.log_softmax(logits.float(), dim=-1)
    lq = F.log_softmax(base_logits.float(), dim=-1)
    kl = (lq.exp() * (lq - lp)).sum(-1)                         # (B, L)
    w = weights.to(kl.dtype) * (labels != IGNORE).to(kl.dtype)
    return (kl * w).sum() / w.sum().clamp(min=1.0)


def frame_targets_from_mask(frame_targets: torch.Tensor,
                            frame_mask: torch.Tensor) -> torch.Tensor:
    """Set padded frames to IGNORE so the frame loss skips them."""
    return frame_targets.masked_fill(~frame_mask, IGNORE)


def bias_loss_frame(
    scores: torch.Tensor,
    frame_targets: torch.Tensor,
    catalog_mask: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy per frame over catalog slots. Needs alignment.

    scores        (B, T, K) PRE-softmax scores from CatalogCrossAttention
    frame_targets (B, T) long: the catalog index this frame belongs to, 0 for
                  frames inside no drug mention (the sentinel), or IGNORE
                  (-100) for padded frames
    catalog_mask  (B, K) bool

    Uses log_softmax on the raw scores rather than log() of already-softmaxed
    attention. Mathematically the same, numerically not: log(softmax(x)) loses
    precision and returns -inf for any slot that softmaxed to 0.

    Getting frame_targets: run forced alignment (torchaudio's
    `forced_align`, or MFA) on the reference, map each drug mention's time span
    to encoder frames (Whisper: 50 frames/s after the conv stack, so
    frame = round(t_seconds * 50)), and fill the span with that entry's catalog
    index. Everything else is 0. Off-by-one in the frame rate is the usual bug:
    verify by plotting one aligned utterance before training on 5,000.
    """
    if scores.shape[:2] != frame_targets.shape:
        raise ValueError(
            f"scores {tuple(scores.shape)} and frame_targets "
            f"{tuple(frame_targets.shape)} disagree on (B, T)")
    B, T, K = scores.shape
    scores = scores.masked_fill(~catalog_mask[:, None, :], -1e9)
    return F.cross_entropy(
        scores.reshape(B * T, K),
        frame_targets.reshape(B * T),
        ignore_index=IGNORE,
        label_smoothing=label_smoothing,
    )


def sentinel_attention(attn: torch.Tensor,
                       frame_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean attention mass on the sentinel, per example. (B,)

    Log this every validation step. It is the single most diagnostic number in
    Stage 2:
      near 1.0 everywhere  -> the adapter has learned to ignore the catalog
      near 0.0 everywhere  -> it is forcing a match on every frame; expect the
                              over-correction rate to be terrible
      high on drugless utterances and low on drug mentions -> working
    """
    s = attn[:, :, 0]
    if frame_mask is None:
        return s.mean(dim=1)
    m = frame_mask.to(s.dtype)
    return (s * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def combined_loss(
    asr_loss: torch.Tensor,
    attn: torch.Tensor,
    targets: torch.Tensor,
    catalog_mask: torch.Tensor,
    *,
    lam: float = 0.3,
    scores: torch.Tensor | None = None,
    frame_targets: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    supervise_sentinel: bool = True,
    pos_weight: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """L_ASR + lambda * L_bias, plus the numbers worth logging.

    Returns (loss, metrics). Log every key in `metrics` -- when a run goes
    wrong, `sentinel` and `bias` tell you which half of the objective broke.
    """
    if frame_targets is not None:
        if scores is None:
            raise ValueError("frame_targets requires scores (pre-softmax)")
        if frame_mask is not None:
            frame_targets = frame_targets_from_mask(frame_targets, frame_mask)
        l_bias = bias_loss_frame(scores, frame_targets, catalog_mask)
        kind = "frame"
    else:
        l_bias = bias_loss_utterance(attn, targets, catalog_mask,
                                     frame_mask=frame_mask,
                                     supervise_sentinel=supervise_sentinel,
                                     pos_weight=pos_weight)
        kind = "utterance"

    total = asr_loss + lam * l_bias
    with torch.no_grad():
        metrics = {
            "loss": float(total.detach()),
            "asr": float(asr_loss.detach()),
            "bias": float(l_bias.detach()),
            "bias_kind_frame": 1.0 if kind == "frame" else 0.0,
            "lambda": float(lam),
            "sentinel": float(sentinel_attention(attn, frame_mask).mean().detach()),
        }
    return total, metrics
