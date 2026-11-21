"""NumPy mirror of the adapter's tensor algebra.

WHY THIS FILE EXISTS -- READ BEFORE TRUSTING IT
-----------------------------------------------
This does NOT test `models/cross_attention.py` or `models/losses.py`. It tests
a NumPy reimplementation of the same equations, because the environment these
were written in had no PyTorch available.

What it does buy you: the algebra is checked numerically rather than by eye --
shape contracts, that masking happens before softmax, that the zero-init output
projection is an exact no-op, that attention rows normalize, that the
max-pooled BCE moves in the right direction, and that an all-masked row is the
NaN hazard the torch code guards against.

What it does NOT buy you: correctness of the torch calls themselves
(`masked_fill`, `pack_padded_sequence`, head reshaping, device/dtype handling).
RUN `tests/test_adapter_torch.py` ON PACE OR COLAB BEFORE TRAINING ANYTHING.
That file is skipped automatically when torch is missing, so a green local run
means less than it looks like.
"""

import numpy as np
import pytest

NEG = -1e9


# --------------------------------------------------------------------------
# Mirror implementations
# --------------------------------------------------------------------------

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def cross_attention(query, catalog_emb, catalog_mask, Wq, Wk, Wv, Wo, bo, n_heads):
    """Mirror of CatalogCrossAttention.forward.

    query        (B, T, Dq)
    catalog_emb  (B, K, Db)
    catalog_mask (B, K) bool
    returns delta (B, T, Do), scores (B, T, K), attn (B, T, K)
    """
    B, T, _ = query.shape
    K = catalog_emb.shape[1]
    Db = catalog_emb.shape[-1]
    assert Db % n_heads == 0
    hd = Db // n_heads
    assert catalog_mask.any(axis=-1).all(), "every row needs >=1 unmasked slot"

    Q = (query @ Wq).reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
    Kk = (catalog_emb @ Wk).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)
    V = (catalog_emb @ Wv).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)

    scores = (Q @ Kk.transpose(0, 1, 3, 2)) / np.sqrt(hd)       # (B,h,T,K)
    m = ~catalog_mask[:, None, None, :]
    scores_inf = np.where(m, -np.inf, scores)
    attn = softmax(scores_inf, axis=-1)
    ctx = (attn @ V).transpose(0, 2, 1, 3).reshape(B, T, Db)
    delta = ctx @ Wo + bo
    safe = np.where(m, NEG, scores)
    return delta, safe.mean(axis=1), attn.mean(axis=1)


def bias_loss_utterance(attn, targets, catalog_mask, frame_mask=None,
                        supervise_sentinel=True, sentinel_index=0, eps=1e-6):
    """Mirror of losses.bias_loss_utterance: max-pool real slots, min-pool sentinel."""
    B, T, K = attn.shape
    a = np.where(catalog_mask[:, None, :], attn, 0.0)
    if frame_mask is not None:
        fm = frame_mask[:, :, None]
        a_max = np.where(fm, a, 0.0)
        a_min = np.where(fm, a, 1.0)
    else:
        a_max = a_min = a

    t = targets.astype(float)

    def bce(p, y):
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    real = catalog_mask.copy()
    real[:, sentinel_index] = False
    loss = bce(a_max.max(axis=1), t)
    num = (loss * real.astype(float)).sum()
    den = real.astype(float).sum()

    if supervise_sentinel:
        s_min = a_min[:, :, sentinel_index].min(axis=1)
        num += bce(s_min, t[:, sentinel_index]).sum()
        den += float(B)
    return float(num / max(den, 1.0))


def make_params(rng, Dq, Db, Do, scale=0.1, zero_out=True):
    return dict(
        Wq=rng.normal(0, scale, (Dq, Db)),
        Wk=rng.normal(0, scale, (Db, Db)),
        Wv=rng.normal(0, scale, (Db, Db)),
        Wo=np.zeros((Db, Do)) if zero_out else rng.normal(0, scale, (Db, Do)),
        bo=np.zeros(Do),
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

B, T, K, Dq, Db, Do, H = 3, 7, 5, 16, 8, 16, 4


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    query = rng.normal(0, 1, (B, T, Dq))
    emb = rng.normal(0, 1, (B, K, Db))
    mask = np.ones((B, K), dtype=bool)
    mask[0, 3:] = False          # row 0 has 3 live slots
    mask[1, 4:] = False          # row 1 has 4
    return rng, query, emb, mask


def test_shape_contract(setup):
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do)
    delta, scores, attn = cross_attention(query, emb, mask, n_heads=H, **p)
    assert delta.shape == (B, T, Do)
    assert scores.shape == (B, T, K)
    assert attn.shape == (B, T, K)


def test_zero_init_output_is_exact_noop(setup):
    """delta must be EXACTLY zero at init, so h + delta == h bit for bit."""
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do, zero_out=True)
    delta, _, _ = cross_attention(query, emb, mask, n_heads=H, **p)
    assert np.all(delta == 0.0)
    h = query[:, :, :Do] if Do <= Dq else np.pad(query, ((0, 0), (0, 0), (0, Do - Dq)))
    assert np.array_equal(h + delta, h)


def test_nonzero_output_actually_changes_states(setup):
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do, zero_out=False)
    delta, _, _ = cross_attention(query, emb, mask, n_heads=H, **p)
    assert np.abs(delta).max() > 1e-6


def test_masked_slots_get_exactly_zero_attention(setup):
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do)
    _, _, attn = cross_attention(query, emb, mask, n_heads=H, **p)
    assert np.all(attn[~mask[:, None, :].repeat(T, axis=1)] == 0.0)


def test_attention_rows_sum_to_one(setup):
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do)
    _, _, attn = cross_attention(query, emb, mask, n_heads=H, **p)
    assert np.allclose(attn.sum(axis=-1), 1.0, atol=1e-10)


def test_masking_before_softmax_changes_the_result(setup):
    """Masking AFTER softmax leaves the live slots un-renormalized.

    This is the bug the comment in cross_attention.py warns about: the rows
    still sum to <1 and the model is effectively trained on padding.
    """
    rng, query, emb, mask = setup
    p = make_params(rng, Dq, Db, Do)
    _, _, correct = cross_attention(query, emb, mask, n_heads=H, **p)

    hd = Db // H
    Q = (query @ p["Wq"]).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
    Kk = (emb @ p["Wk"]).reshape(B, K, H, hd).transpose(0, 2, 1, 3)
    raw = softmax((Q @ Kk.transpose(0, 1, 3, 2)) / np.sqrt(hd), axis=-1)
    wrong = np.where(mask[:, None, None, :], raw, 0.0).mean(axis=1)

    assert not np.allclose(correct.sum(-1), wrong.sum(-1))
    assert wrong[0].sum(-1).max() < 1.0 - 1e-6


def test_all_masked_row_is_the_nan_hazard(setup):
    """Confirms why the sentinel must always be unmasked."""
    rng, query, emb, mask = setup
    dead = mask.copy()
    dead[0, :] = False
    p = make_params(rng, Dq, Db, Do)
    with pytest.raises(AssertionError):
        cross_attention(query, emb, dead, n_heads=H, **p)

    # Without the guard, softmax over all -inf yields NaN and poisons the batch.
    row = np.full(K, -np.inf)
    with np.errstate(invalid="ignore"):
        assert np.isnan(softmax(row)).all()


def test_sentinel_absorbs_mass_when_nothing_matches():
    """Give the sentinel a key that matches the query; it should dominate."""
    rng = np.random.default_rng(1)
    Db_, H_ = 8, 2
    query = np.ones((1, 4, Db_))
    emb = np.zeros((1, 3, Db_))
    emb[0, 0] = 1.0                    # sentinel aligned with the query
    emb[0, 1] = -1.0
    emb[0, 2] = -1.0
    mask = np.ones((1, 3), dtype=bool)
    p = dict(Wq=np.eye(Db_), Wk=np.eye(Db_), Wv=np.eye(Db_),
             Wo=np.zeros((Db_, Db_)), bo=np.zeros(Db_))
    _, _, attn = cross_attention(query, emb, mask, n_heads=H_, **p)
    assert attn[0, :, 0].min() > 0.9


def test_utterance_loss_rewards_attending_to_the_truth():
    """Loss must fall as attention on the correct entry rises."""
    mask = np.ones((1, 4), dtype=bool)
    targets = np.array([[0, 1, 0, 0]])          # sentinel 0, entry 1 spoken
    losses = []
    for p_true in (0.05, 0.3, 0.6, 0.95):
        rest = (1 - p_true) / 3
        attn = np.tile(np.array([rest, p_true, rest, rest]), (1, 5, 1))
        losses.append(bias_loss_utterance(attn, targets, mask))
    assert losses == sorted(losses, reverse=True), losses


def test_utterance_loss_penalizes_attending_to_a_drug_not_said():
    """The over-correction counterweight, in the loss itself."""
    mask = np.ones((1, 4), dtype=bool)
    targets = np.array([[1, 0, 0, 0]])          # negative catalog: sentinel only
    quiet = np.tile(np.array([0.9, 0.04, 0.03, 0.03]), (1, 5, 1))
    noisy = np.tile(np.array([0.1, 0.7, 0.1, 0.1]), (1, 5, 1))
    assert bias_loss_utterance(noisy, targets, mask) > \
        bias_loss_utterance(quiet, targets, mask)


def test_sentinel_is_not_punished_for_holding_mass_on_silent_frames():
    """REGRESSION. This is why the sentinel is min-pooled, not max-pooled.

    A positive utterance says the drug for 3 frames out of 50. For the other 47
    the sentinel correctly holds ~all the attention, so its MAX over time is
    ~1.0. Max-pooling it against an utterance target of 0 charges -log(1e-6)
    ~= 13.8 for correct behaviour, and the gradient then fights the mechanism
    the sentinel exists to provide. Min-pooling asks the right question: did
    SOME frame release the sentinel?
    """
    mask = np.ones((1, 2), dtype=bool)
    targets = np.array([[0, 1]])
    attn = np.zeros((1, 50, 2))
    attn[0, :, 0] = 1.0
    attn[0, 20:23, 0] = 0.05
    attn[0, 20:23, 1] = 0.95

    good = bias_loss_utterance(attn, targets, mask)          # min-pooled sentinel

    def max_pooled_sentinel(a, t, m, eps=1e-6):
        p = np.clip(np.where(m[:, None, :], a, 0.0).max(axis=1), eps, 1 - eps)
        y = t.astype(float)
        return float((-(y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / m.sum())

    bad = max_pooled_sentinel(attn, targets, mask)
    assert good < bad
    assert bad > 5.0          # the spurious penalty is enormous, not marginal
    assert good < 0.5         # correct behaviour scores as correct


def test_sentinel_term_is_symmetric():
    """Min-pooling states both requirements with one expression."""
    mask = np.ones((1, 3), dtype=bool)
    # Negative catalog: sentinel must stay high at EVERY frame.
    neg = np.array([[1, 0, 0]])
    held = np.tile(np.array([0.95, 0.025, 0.025]), (1, 10, 1))
    released = held.copy()
    released[0, 4] = [0.05, 0.9, 0.05]        # one frame leaks to a drug
    assert bias_loss_utterance(released, neg, mask) > \
        bias_loss_utterance(held, neg, mask)


def test_frame_mask_excludes_padded_frames():
    """Whisper pads to 30s; attention over the padding is noise.

    Without a frame mask, one spurious high-attention padded frame makes the
    max-pool report a confident match for a drug that was never said.
    """
    mask = np.ones((1, 3), dtype=bool)
    targets = np.array([[1, 0, 0]])           # negative: nothing was said
    attn = np.tile(np.array([0.9, 0.05, 0.05]), (1, 20, 1))
    attn[0, 15:] = [0.02, 0.96, 0.02]         # frames 15-19 are padding garbage

    fm = np.zeros((1, 20), dtype=bool)
    fm[0, :15] = True

    unmasked = bias_loss_utterance(attn, targets, mask)
    masked = bias_loss_utterance(attn, targets, mask, frame_mask=fm)
    assert masked < unmasked
    assert masked < 0.5


def test_max_pool_beats_mean_pool_for_a_single_mention():
    """A drug said once in a long utterance must not be penalized for it."""
    mask = np.ones((1, 2), dtype=bool)
    targets = np.array([[0, 1]])
    attn = np.zeros((1, 50, 2))
    attn[0, :, 0] = 1.0
    attn[0, 20:23, 0] = 0.05
    attn[0, 20:23, 1] = 0.95

    # Real-entry term only, so the comparison isolates the pooling choice.
    maxed = bias_loss_utterance(attn, targets, mask, supervise_sentinel=False)

    def mean_pooled(a, t, m, eps=1e-6):
        real = m.copy(); real[:, 0] = False
        p = np.clip(np.where(m[:, None, :], a, 0.0).mean(axis=1), eps, 1 - eps)
        y = t.astype(float)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float((loss * real.astype(float)).sum() / real.astype(float).sum())

    assert maxed < mean_pooled(attn, targets, mask)


def test_loss_ignores_padded_catalog_slots():
    """Padded slots must not dilute the mean."""
    targets = np.array([[0, 1, 0, 0]])
    attn = np.tile(np.array([0.05, 0.9, 0.025, 0.025]), (1, 3, 1))
    full = np.ones((1, 4), dtype=bool)
    part = np.array([[True, True, False, False]])
    assert bias_loss_utterance(attn, targets, full) != \
        bias_loss_utterance(attn, targets, part)
