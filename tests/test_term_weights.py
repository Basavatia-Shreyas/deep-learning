"""Term-token loss weights: span finding, token alignment, collation, weighted CE."""

import pytest

torch = pytest.importorskip("torch")

from sunoasr.data.term_weights import term_char_spans, token_weights
from sunoasr.models.losses import IGNORE, weighted_token_ce


class ChunkTokenizer:
    """Byte-level-BPE-like toy: each word (with its leading space) is cut into
    3-character pieces. ids 0-2 are special tokens."""
    SPECIAL = {0: "<sot>", 1: "<en>", 2: "<eot>"}

    def __init__(self):
        self.vocab = {}

    def encode(self, text):
        ids = [0, 1]
        for i, word in enumerate(text.split(" ")):
            piece = word if i == 0 else " " + word
            for k in range(0, len(piece), 3):
                ids.append(self.vocab.setdefault(piece[k:k + 3], 10 + len(self.vocab)))
        return ids + [2]

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids if i not in self.SPECIAL)


def test_spans_case_hyphen_and_word_boundaries():
    t = "Take Lipitor, not co-codamol; lipitorx is not a drug."
    spans = term_char_spans(t, ["lipitor", "co codamol"])
    assert sorted(t[s:e] for s, e in spans) == ["Lipitor", "co-codamol"]


def test_weights_mark_exactly_the_term_tokens():
    tok = ChunkTokenizer()
    text = "you take Paracetamol daily"
    ids = tok.encode(text)
    w = token_weights(ids, tok, ["paracetamol"], 30.0, special_ids=tok.SPECIAL)
    assert len(w) == len(ids)
    marked = tok.decode([i for i, x in zip(ids, w) if x == 30.0])
    assert marked.strip() == "Paracetamol"
    assert all(x == 1.0 for i, x in zip(ids, w) if i in tok.SPECIAL)


def test_no_names_or_unit_weight_is_all_ones():
    tok = ChunkTokenizer()
    ids = tok.encode("take paracetamol")
    assert token_weights(ids, tok, [], 30.0, tok.SPECIAL).eq(1).all()
    assert token_weights(ids, tok, ["paracetamol"], 1.0, tok.SPECIAL).eq(1).all()


def test_weighted_ce_reduces_to_plain_ce_with_unit_weights():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11)
    labels = torch.tensor([[1, 2, 3, IGNORE, IGNORE], [4, 5, 6, 7, 8]])
    plain = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=IGNORE)
    assert torch.allclose(weighted_token_ce(logits, labels, torch.ones(2, 5)), plain)
    w = torch.ones(2, 5); w[1, 2] = 30.0
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels,
                                           ignore_index=IGNORE, reduction="none")
    valid = (labels != IGNORE).float()
    want = (ce * w * valid).sum() / (w * valid).sum()
    assert torch.allclose(weighted_token_ce(logits, labels, w), want)


def test_collator_keeps_weights_aligned_after_bos_strip():
    from sunoasr.data.dataset import Example
    from sunoasr.train.collate import Collator

    def ex(labels, weights):
        return Example(uid="u", encounter_id="e", input_features=torch.zeros(80, 3000),
                       labels=torch.tensor(labels), n_frames=10, catalog=["a"], targets=[1],
                       sentinel_target=0, text="", text_norm="",
                       token_weights=None if weights is None else torch.tensor(weights))
    b = Collator(decoder_start_token_id=0)([ex([0, 5, 6, 7], [1., 1., 30., 1.]),
                                            ex([0, 8], None)])
    assert b.labels.tolist() == [[5, 6, 7], [8, IGNORE, IGNORE]]
    assert b.token_weights.tolist() == [[1., 30., 1.], [1., 0., 0.]]
    unweighted = Collator(decoder_start_token_id=0)([ex([0, 8], None)])
    assert unweighted.token_weights is None


def test_consistency_weights_free_on_list_strong_off_list():
    from sunoasr.data.term_weights import consistency_weights
    tok = ChunkTokenizer()
    ids = tok.encode("take paracetamol and ibuprofen now")
    w = consistency_weights(ids, tok, ["paracetamol"], ["ibuprofen"], 30.0, tok.SPECIAL)
    assert tok.decode([i for i, x in zip(ids, w) if x == 0.0]).strip() == "paracetamol"
    assert tok.decode([i for i, x in zip(ids, w) if x == 30.0]).strip() == "ibuprofen"
    assert all(x == 1.0 for i, x in zip(ids, w) if i in tok.SPECIAL)


def test_consistency_kl_zero_when_equal_and_weighted():
    from sunoasr.models.losses import consistency_kl
    torch.manual_seed(0)
    a = torch.randn(2, 4, 7)
    labels = torch.tensor([[1, 2, 3, IGNORE], [4, 5, 6, 0]])
    w = torch.ones(2, 4)
    assert float(consistency_kl(a, a, labels, w)) < 1e-6
    b = a.clone(); b[0, 3, 0] += 5.0               # change only a padding position
    assert float(consistency_kl(b, a, labels, w)) < 1e-6
    b = a.clone(); b[1, 1, 2] += 3.0
    w0 = w.clone(); w0[1, 1] = 0.0               # an on-list term token: free to change
    assert float(consistency_kl(b, a, labels, w0)) < 1e-6
    assert float(consistency_kl(b, a, labels, w)) > 0


def test_collator_aligns_kl_weights():
    from sunoasr.data.dataset import Example
    from sunoasr.train.collate import Collator
    ex = Example(uid="u", encounter_id="e", input_features=torch.zeros(80, 3000),
                 labels=torch.tensor([0, 5, 6, 7]), n_frames=10, catalog=["a"], targets=[1],
                 sentinel_target=0, text="", text_norm="",
                 kl_weights=torch.tensor([1., 0., 30., 1.]))
    b = Collator(decoder_start_token_id=0)([ex])
    assert b.kl_weights.tolist() == [[0., 30., 1.]] and b.token_weights is None
