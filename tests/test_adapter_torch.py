"""Real torch tests for the adapter. RUN THESE ON PACE OR COLAB.

Skipped automatically when torch is absent, so a green run on a machine
without torch proves nothing about this file. The numpy mirror in
`test_adapter_math_numpy.py` checks the algebra; this checks the torch calls:
head reshaping, masked_fill, packed sequences, the forward hook, dtype and
device handling, and that gradients reach the adapter and nothing else.

    module load anaconda3 && conda activate asr-hf
    pytest tests/test_adapter_torch.py -v
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from sunoasr.models.bias_encoder import (BiasEncoder, CatalogContext,  # noqa: E402
                                         PHONE_VOCAB, CHAR_VOCAB, encode_chars,
                                         pad_2d)
from sunoasr.models.cross_attention import CatalogCrossAttention  # noqa: E402
from sunoasr.models.losses import (bias_loss_frame, bias_loss_utterance,  # noqa: E402
                                   combined_loss, sentinel_attention)

B, T, Dq, Db, Do, H = 2, 9, 32, 16, 32, 4
CATALOGS = [["metoprolol", "lisinopril", "advair diskus"], ["warfarin"]]


# ------------------------------------------------------------------ encoder

def test_bias_encoder_shapes_and_sentinel():
    enc = BiasEncoder(d_bias=Db, use_phonemes=True)
    ctx = enc(CATALOGS)
    K = 1 + max(len(c) for c in CATALOGS)
    assert ctx.emb.shape == (len(CATALOGS), K, Db)
    assert ctx.mask.shape == (len(CATALOGS), K)
    assert ctx.mask[:, 0].all(), "sentinel must never be masked"
    # Row 1 has one entry: slots 2.. are padding.
    assert ctx.mask[1].tolist() == [True, True, False, False]
    assert torch.allclose(ctx.emb[0, 0], ctx.emb[1, 0]), \
        "the sentinel embedding is shared across the batch"


def test_bias_encoder_sentinel_is_a_free_parameter():
    enc = BiasEncoder(d_bias=Db)
    assert enc.sentinel_embedding.requires_grad
    assert enc.sentinel_embedding.shape == (Db,)


def test_bias_encoder_empty_catalog_still_has_sentinel():
    enc = BiasEncoder(d_bias=Db)
    ctx = enc([[], []])
    assert ctx.emb.shape == (2, 1, Db)
    assert ctx.mask.all()


def test_bias_encoder_pooling_ignores_padding():
    """Two entries of different length must not contaminate each other.

    Encoding ['a', 'metoprolol'] together must give the same vectors as
    encoding each alone -- if the BiGRU pooled the last timestep instead of the
    last REAL timestep, the short one would pick up padding.
    """
    enc = BiasEncoder(d_bias=Db).eval()
    with torch.no_grad():
        both = enc.encode_strings(["a", "metoprolol"])
        solo_a = enc.encode_strings(["a"])
        solo_m = enc.encode_strings(["metoprolol"])
    assert torch.allclose(both[0], solo_a[0], atol=1e-5)
    assert torch.allclose(both[1], solo_m[0], atol=1e-5)


def test_phoneme_ablation_keeps_d_bias_constant():
    a = BiasEncoder(d_bias=Db, use_phonemes=True)
    b = BiasEncoder(d_bias=Db, use_phonemes=False)
    assert a(CATALOGS).emb.shape[-1] == b(CATALOGS).emb.shape[-1] == Db


def test_char_ids_in_range():
    ids, mask = pad_2d([encode_chars("metoprolol"), encode_chars("x")])
    assert int(ids.max()) < CHAR_VOCAB
    assert mask[1].tolist()[:1] == [True]


def test_g2p_fallback_produces_valid_phone_ids():
    enc = BiasEncoder(d_bias=Db)
    ids = enc.g2p("metoprolol")
    assert ids and all(0 <= i < PHONE_VOCAB for i in ids)


# ------------------------------------------------------------------ attention

@pytest.fixture
def xattn():
    return CatalogCrossAttention(query_dim=Dq, bias_dim=Db, out_dim=Do, n_heads=H)


@pytest.fixture
def ctx():
    mask = torch.ones(B, 5, dtype=torch.bool)
    mask[1, 3:] = False
    return torch.randn(B, 5, Db), mask


def test_zero_init_is_exact_noop(xattn, ctx):
    emb, mask = ctx
    q = torch.randn(B, T, Dq)
    delta, scores, attn = xattn(q, emb, mask)
    assert xattn.is_identity()
    assert torch.equal(delta, torch.zeros_like(delta))
    assert torch.equal(q[:, :, :Do] + delta, q[:, :, :Do])
    assert delta.shape == (B, T, Do)
    assert scores.shape == attn.shape == (B, T, 5)


def test_sentinel_only_gives_zero_delta_even_after_training():
    """Attending to "no match" must add nothing, however the weights moved.
    An empty catalog leaves only the sentinel, so all attention lands there."""
    xattn = CatalogCrossAttention(query_dim=Dq, bias_dim=Db, out_dim=Do, n_heads=H)
    for prm in xattn.parameters():
        nn.init.normal_(prm, std=0.5)                  # far from the no-op init
    enc = BiasEncoder(d_bias=Db, use_phonemes=True)
    ctx = enc([[], []])
    delta, _, attn = xattn(torch.randn(2, T, Dq), ctx.emb, ctx.mask)
    assert torch.allclose(attn[:, :, 0], torch.ones(2, T))
    assert delta.abs().max().item() == 0.0
    assert xattn.out.bias is None


def test_sentinel_starts_with_most_attention():
    """At init the adapter should look at "no match", not spread over random drugs."""
    xattn = CatalogCrossAttention(query_dim=Dq, bias_dim=Db, out_dim=Do, n_heads=H)
    enc = BiasEncoder(d_bias=Db, use_phonemes=True)
    ctx = enc([[f"drug{i}" for i in range(20)]])
    _, _, attn = xattn(torch.randn(1, T, Dq), ctx.emb, ctx.mask)
    assert attn[0, :, 0].min().item() > 0.8


def test_attention_normalizes_and_masks(xattn, ctx):
    emb, mask = ctx
    _, _, attn = xattn(torch.randn(B, T, Dq), emb, mask)
    assert torch.allclose(attn.sum(-1), torch.ones(B, T), atol=1e-5)
    assert torch.equal(attn[1, :, 3:], torch.zeros(T, 2))


def test_scores_are_finite_for_log_softmax(xattn, ctx):
    """-inf in the returned scores would NaN out log_softmax downstream."""
    emb, mask = ctx
    _, scores, _ = xattn(torch.randn(B, T, Dq), emb, mask)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(torch.log_softmax(scores, dim=-1)).all()


def test_all_masked_row_raises_not_nan(xattn, ctx):
    emb, mask = ctx
    dead = mask.clone()
    dead[0, :] = False
    with pytest.raises(ValueError, match="unmasked"):
        xattn(torch.randn(B, T, Dq), emb, dead)


def test_bad_head_divisor_raises():
    with pytest.raises(ValueError, match="divisible"):
        CatalogCrossAttention(query_dim=Dq, bias_dim=18, out_dim=Do, n_heads=4)


def test_batch_mismatch_raises(xattn, ctx):
    emb, mask = ctx
    with pytest.raises(ValueError, match="batch size"):
        xattn(torch.randn(B + 1, T, Dq), emb, mask)


def test_gradient_flows_into_adapter(xattn, ctx):
    emb, mask = ctx
    emb = emb.clone().requires_grad_(True)
    nn.init.normal_(xattn.out.weight, std=0.05)       # leave the no-op regime
    delta, _, _ = xattn(torch.randn(B, T, Dq), emb, mask)
    delta.sum().backward()
    assert xattn.q.weight.grad is not None
    assert xattn.q.weight.grad.abs().sum() > 0
    assert emb.grad is not None


def test_dtype_follows_input(xattn, ctx):
    emb, mask = ctx
    xattn = xattn.to(torch.float64)
    delta, _, _ = xattn(torch.randn(B, T, Dq, dtype=torch.float64),
                        emb.to(torch.float64), mask)
    assert delta.dtype == torch.float64


# ------------------------------------------------------------------ losses

def test_utterance_loss_shapes_and_mask():
    K = 4
    attn = torch.rand(B, T, K)
    attn = attn / attn.sum(-1, keepdim=True)
    targets = torch.zeros(B, K)
    targets[0, 1] = 1.0
    targets[1, 0] = 1.0                   # negative example: sentinel
    mask = torch.ones(B, K, dtype=torch.bool)
    loss = bias_loss_utterance(attn, targets, mask)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_utterance_loss_bf16_saturated_is_finite():
    """bf16 attention with probabilities of exactly 0 and 1 (bf16 rounds
    1 - eps to 1.0) must still give a finite float32 loss and gradient."""
    attn = torch.zeros(B, T, 4)
    attn[0, :, 1] = 1.0                       # all mass on a real entry
    attn[1, :, 0] = 1.0                       # all mass on the sentinel
    attn = attn.to(torch.bfloat16).requires_grad_(True)
    targets = torch.tensor([[0., 0., 1., 0.], [0., 1., 0., 0.]])   # both wrong
    mask = torch.ones(B, 4, dtype=torch.bool)
    loss = bias_loss_utterance(attn, targets, mask)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(attn.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast check")
def test_utterance_loss_runs_under_cuda_autocast():
    attn = torch.softmax(torch.randn(B, T, 4, device="cuda"), -1)
    targets = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    mask = torch.ones(B, 4, dtype=torch.bool, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = bias_loss_utterance(attn, targets, mask)
    assert torch.isfinite(loss)


def test_utterance_loss_rejects_bad_shapes():
    attn = torch.rand(B, T, 4)
    with pytest.raises(ValueError, match="shape mismatch"):
        bias_loss_utterance(attn, torch.zeros(B, 3), torch.ones(B, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="frame_mask"):
        bias_loss_utterance(attn, torch.zeros(B, 4),
                            torch.ones(B, 4, dtype=torch.bool),
                            frame_mask=torch.ones(B, T + 1, dtype=torch.bool))


def test_sentinel_not_punished_for_silent_frames():
    """Torch-side companion to the numpy regression test."""
    K = 2
    attn = torch.zeros(1, 50, K)
    attn[0, :, 0] = 1.0
    attn[0, 20:23, 0] = 0.05
    attn[0, 20:23, 1] = 0.95
    targets = torch.tensor([[0.0, 1.0]])
    mask = torch.ones(1, K, dtype=torch.bool)
    assert float(bias_loss_utterance(attn, targets, mask)) < 0.5


def test_frame_mask_changes_the_loss():
    K = 3
    attn = torch.zeros(1, 20, K)
    attn[0, :15] = torch.tensor([0.9, 0.05, 0.05])
    attn[0, 15:] = torch.tensor([0.02, 0.96, 0.02])
    targets = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.ones(1, K, dtype=torch.bool)
    fm = torch.zeros(1, 20, dtype=torch.bool)
    fm[0, :15] = True
    assert float(bias_loss_utterance(attn, targets, mask, frame_mask=fm)) < \
        float(bias_loss_utterance(attn, targets, mask))


def test_frame_loss_ignores_padding():
    K = 4
    scores = torch.randn(B, T, K)
    ft = torch.zeros(B, T, dtype=torch.long)
    ft[:, 5:] = -100
    mask = torch.ones(B, K, dtype=torch.bool)
    loss = bias_loss_frame(scores, ft, mask)
    assert torch.isfinite(loss)


def test_frame_loss_shape_check():
    with pytest.raises(ValueError, match="disagree"):
        bias_loss_frame(torch.randn(B, T, 4), torch.zeros(B, T + 1, dtype=torch.long),
                        torch.ones(B, 4, dtype=torch.bool))


def test_combined_loss_metrics():
    K = 4
    attn = torch.rand(B, T, K)
    attn = attn / attn.sum(-1, keepdim=True)
    targets = torch.zeros(B, K)
    targets[0, 2] = 1.0
    mask = torch.ones(B, K, dtype=torch.bool)
    total, m = combined_loss(torch.tensor(1.5), attn, targets, mask, lam=0.3)
    assert set(m) >= {"loss", "asr", "bias", "lambda", "sentinel"}
    assert m["lambda"] == 0.3
    assert abs(m["loss"] - (m["asr"] + 0.3 * m["bias"])) < 1e-5


def test_combined_loss_frame_requires_scores():
    attn = torch.rand(B, T, 4)
    with pytest.raises(ValueError, match="requires scores"):
        combined_loss(torch.tensor(1.0), attn, torch.zeros(B, 4),
                      torch.ones(B, 4, dtype=torch.bool),
                      frame_targets=torch.zeros(B, T, dtype=torch.long))


def test_sentinel_attention_respects_frame_mask():
    attn = torch.zeros(1, 10, 2)
    attn[0, :5, 0] = 1.0
    attn[0, 5:, 0] = 0.0
    fm = torch.zeros(1, 10, dtype=torch.bool)
    fm[0, :5] = True
    assert float(sentinel_attention(attn, fm)[0]) == 1.0
    assert float(sentinel_attention(attn)[0]) == 0.5


# ------------------------------------------------------------------ wrapper

def test_biased_whisper_end_to_end():
    """Needs the HF checkpoint. Skipped offline; run it once before training."""
    transformers = pytest.importorskip("transformers")
    from sunoasr.models.biased_whisper import BiasedWhisper

    name = "openai/whisper-tiny"            # tiny keeps the test fast
    try:
        base = transformers.WhisperForConditionalGeneration.from_pretrained(name)
    except Exception as e:                   # no network / no cache
        pytest.skip(f"could not load {name}: {e}")

    model = BiasedWhisper(base, d_bias=Db, n_heads=4).freeze_base()
    counts = model.param_counts()
    assert counts["trainable"] == counts["adapter_total"], \
        "with a frozen backbone, trainable params must be adapter params only"
    assert counts["trainable"] < counts["whisper"] / 5

    feats = torch.randn(1, 80, 3000)
    labels = torch.tensor([[50258, 50363, 1234, 50257]])

    # Zero-init: the biased forward must equal the unbiased forward exactly.
    model.eval()
    with torch.no_grad():
        plain = model.whisper(input_features=feats, labels=labels).logits
        biased = model(feats, catalogs=[["metoprolol"]], labels=labels).logits
    assert torch.allclose(plain, biased, atol=1e-6), \
        "a zero-initialized adapter must not change the output at all"
    assert model.last_attn is not None
    assert model.last_attn.shape[-1] == 2        # sentinel + one entry

    # After perturbing the adapter it MUST change the output.
    nn.init.normal_(model.injector.out.weight, std=0.05)
    with torch.no_grad():
        biased2 = model(feats, catalogs=[["metoprolol"]], labels=labels).logits
    assert not torch.allclose(plain, biased2, atol=1e-6)

    # catalogs=None runs the unbiased model from the same weights.
    with torch.no_grad():
        none_out = model(feats, catalogs=None, labels=labels).logits
    assert torch.allclose(plain, none_out, atol=1e-6)


def test_biased_whisper_catalog_batch_mismatch():
    transformers = pytest.importorskip("transformers")
    from sunoasr.models.biased_whisper import BiasedWhisper
    try:
        base = transformers.WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-tiny")
    except Exception as e:
        pytest.skip(f"could not load checkpoint: {e}")
    model = BiasedWhisper(base, d_bias=Db, n_heads=4).freeze_base()
    with pytest.raises(RuntimeError, match="catalog batch"):
        model(torch.randn(2, 80, 3000), catalogs=[["metoprolol"]])
