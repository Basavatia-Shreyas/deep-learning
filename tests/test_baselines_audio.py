"""Baseline arms must decode the UTTERANCE, not the start of the file.

Regression: b1/b2 loaded load_segment(path, 0.0, -1.0), so every manifest
utterance was transcribed from the first 30 s of its interview.
"""

import pytest

torch = pytest.importorskip("torch")

import sunoasr.data.dataset as dataset  # noqa: E402
from sunoasr.infer.baselines import b1_unbiased, b2_prompt  # noqa: E402


class _FE:
    def __call__(self, audio, sampling_rate, return_tensors):
        class R:  # noqa: N801
            input_features = torch.zeros(1, 80, 3000)
        return R()


class _Proc:
    feature_extractor = _FE()

    def batch_decode(self, ids, skip_special_tokens):
        return ["hello"]

    def get_prompt_ids(self, text, return_tensors):
        return torch.zeros(3, dtype=torch.long)


class _Model:
    def generate(self, feats, **kw):
        return torch.zeros(1, 2, dtype=torch.long)


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_load(path, start, end, sr=16000):
        seen.append((path, start, end))
        return torch.zeros(16000).numpy()

    monkeypatch.setattr(dataset, "load_segment", fake_load)
    return seen


def test_b1_reads_the_utterance_window(calls):
    b1_unbiased(_Model(), _Proc(), "a.mp3", start=12.5, end=16.0, device="cpu")
    assert calls == [("a.mp3", 12.5, 16.0)]


def test_b2_reads_the_utterance_window(calls):
    b2_prompt(_Model(), _Proc(), "a.mp3", ["metoprolol"], start=3.0, end=5.5,
              device="cpu")
    assert calls == [("a.mp3", 3.0, 5.5)]
