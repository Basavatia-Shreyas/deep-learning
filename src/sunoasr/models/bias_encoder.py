"""Encode a patient's catalog into vectors the ASR model can attend over.

Two channels, because drug-name errors are PHONETIC errors
----------------------------------------------------------
Apple's own `contextualStrings` documentation says it plainly: "you might also
include domain-specific terminology or unusual or made-up words, but the system
may not estimate their pronunciation correctly."  A character-only encoder has
the same weakness -- it knows 'metoprolol' and 'metolazone' differ by four
characters but not that they differ by two phones in a stressed syllable.

So each catalog entry is encoded twice:

    grapheme channel   char embeddings -> BiGRU   (spelling, robust to OOV)
    phoneme channel    ARPAbet phones  -> BiGRU   (how it SOUNDS)

and the two are concatenated.  The phoneme channel is what lets the adapter
match acoustic evidence to a catalog entry it has never seen in training --
which is the whole point, since a patient's drug list is open-vocabulary.

Character-level, not wordpiece
------------------------------
Deliberate.  A wordpiece tokenizer shatters rare drug names into meaningless
fragments and the embedding table has no useful entry for them.  Characters are
a closed set of ~40 symbols, so there is no OOV problem at all.

The sentinel
------------
`sentinel_embedding` is a free nn.Parameter, NOT the encoding of the string
"<no_match>".  It has to be learnable independently of any spelling, because
its job is to be a destination for attention mass, not to represent a word.
See `cross_attention.py` for why that destination has to exist.
"""

from __future__ import annotations

import os
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------

PAD, UNK = 0, 1
CHARS = string.ascii_lowercase + string.digits + " -_'./%"
CHAR_STOI = {c: i + 2 for i, c in enumerate(CHARS)}
CHAR_VOCAB = len(CHAR_STOI) + 2

# ARPAbet without stress digits (39 phones). Stress is not informative for
# name matching and tripling the vocabulary costs data.
ARPABET = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY "
    "P R S SH T TH UH UW V W Y Z ZH"
).split()
PHONE_STOI = {p: i + 2 for i, p in enumerate(ARPABET)}
PHONE_VOCAB = len(PHONE_STOI) + 2


def encode_chars(text: str, max_len: int = 48) -> list[int]:
    return [CHAR_STOI.get(c, UNK) for c in text.lower()[:max_len]] or [UNK]


# --------------------------------------------------------------------------
# Grapheme-to-phoneme
# --------------------------------------------------------------------------

class G2P:
    """ARPAbet phones for a word.

    Tries `g2p_en` (a small seq2seq model + CMUdict). If unavailable, falls
    back to a crude letter-to-sound map so the code still RUNS -- but the
    phoneme channel then carries little information, so check
    `G2P().available` in your training log and do not report a phoneme-channel
    ablation from a fallback run.
    """

    _LTS = {
        "ph": ["F"], "th": ["TH"], "ch": ["CH"], "sh": ["SH"], "ck": ["K"],
        "qu": ["K", "W"], "ng": ["NG"], "oo": ["UW"], "ee": ["IY"],
        "ea": ["IY"], "ou": ["AW"], "ai": ["EY"], "ay": ["EY"],
        "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"],
        "f": ["F"], "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"],
        "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "o": ["AA"],
        "p": ["P"], "q": ["K"], "r": ["R"], "s": ["S"], "t": ["T"],
        "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"], "y": ["Y"],
        "z": ["Z"],
    }

    def __init__(self) -> None:
        self._g2p = None
        # Memoized: every training step encodes up to batch x 100 catalog
        # entries, most of them out-of-dictionary drug names that g2p_en runs
        # through its neural model (milliseconds each). The lexicon is finite,
        # so after the first epoch every lookup is a dict hit.
        self._cache: dict[tuple[str, int], list[int]] = {}
        try:
            # g2p_en downloads its NLTK data on first use, by default into the home
            # folder. Keep it in the project (data/raw is gitignored) instead.
            import nltk
            if "NLTK_DATA" not in os.environ:
                nltk_dir = Path(__file__).resolve().parents[3] / "data" / "raw" / "nltk_data"
                nltk_dir.mkdir(parents=True, exist_ok=True)
                if str(nltk_dir) not in nltk.data.path:
                    nltk.data.path.insert(0, str(nltk_dir))
            from g2p_en import G2p          # type: ignore
            self._g2p = G2p()
        except Exception:
            self._g2p = None

    @property
    def available(self) -> bool:
        return self._g2p is not None

    def __call__(self, text: str, max_len: int = 48) -> list[int]:
        key = (text, max_len)
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = self._lookup(text, max_len)
        return list(hit)

    def _lookup(self, text: str, max_len: int) -> list[int]:
        text = text.lower().strip()
        if not text:
            return [UNK]
        if self._g2p is not None:
            try:
                phones = [p.rstrip("012") for p in self._g2p(text)
                          if p and p[0].isalpha()]
                ids = [PHONE_STOI.get(p, UNK) for p in phones][:max_len]
                return ids or [UNK]
            except Exception:
                pass
        return self._fallback(text, max_len)

    def _fallback(self, text: str, max_len: int) -> list[int]:
        out: list[str] = []
        i = 0
        while i < len(text) and len(out) < max_len:
            two = text[i:i + 2]
            if two in self._LTS:
                out += self._LTS[two]
                i += 2
                continue
            one = text[i]
            if one in self._LTS:
                out += self._LTS[one]
            i += 1
        ids = [PHONE_STOI.get(p, UNK) for p in out][:max_len]
        return ids or [UNK]


# --------------------------------------------------------------------------
# Padding helpers
# --------------------------------------------------------------------------

def pad_2d(seqs: Sequence[Sequence[int]], device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, L) ids and (N, L) bool mask (True = real token)."""
    n = len(seqs)
    L = max(1, max((len(s) for s in seqs), default=1))
    ids = torch.zeros(n, L, dtype=torch.long, device=device)
    mask = torch.zeros(n, L, dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        if not s:
            continue
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :len(s)] = True
    return ids, mask


@dataclass
class CatalogContext:
    """What the injector needs. Built once per batch, reused by every decode step.

    emb:  (B, K, d_bias)  entry embeddings, index 0 is the sentinel
    mask: (B, K) bool     True = real entry (the sentinel is always True)
    """
    emb: torch.Tensor
    mask: torch.Tensor
    entries: list[list[str]]

    def to(self, device) -> "CatalogContext":
        return CatalogContext(self.emb.to(device), self.mask.to(device), self.entries)


class BiasEncoder(nn.Module):
    """Catalog strings -> (B, K, d_bias) embeddings, sentinel at index 0."""

    def __init__(self, d_bias: int = 256, d_char: int = 64, d_phone: int = 64,
                 n_layers: int = 1, dropout: float = 0.1, use_phonemes: bool = True):
        super().__init__()
        if d_bias % 2 != 0:
            raise ValueError("d_bias must be even (two concatenated channels)")
        self.d_bias = d_bias
        self.use_phonemes = use_phonemes
        half = d_bias // 2

        self.char_emb = nn.Embedding(CHAR_VOCAB, d_char, padding_idx=PAD)
        self.char_gru = nn.GRU(d_char, half // 2, num_layers=n_layers,
                               batch_first=True, bidirectional=True)
        if use_phonemes:
            self.phone_emb = nn.Embedding(PHONE_VOCAB, d_phone, padding_idx=PAD)
            self.phone_gru = nn.GRU(d_phone, half // 2, num_layers=n_layers,
                                    batch_first=True, bidirectional=True)
        else:
            # Keep d_bias constant across ablations so the injector is unchanged.
            self.char_gru = nn.GRU(d_char, d_bias // 2, num_layers=n_layers,
                                   batch_first=True, bidirectional=True)

        self.norm = nn.LayerNorm(d_bias)
        self.drop = nn.Dropout(dropout)
        # Index 0 of every catalog. Small init so it does not dominate the
        # attention logits before it has learned anything.
        self.sentinel_embedding = nn.Parameter(torch.randn(d_bias) * 0.02)
        self.g2p = G2P()

    @staticmethod
    def _pool(gru: nn.GRU, emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Run a BiGRU and take the last REAL timestep per sequence.

        Not the last timestep -- that is padding for every sequence shorter than
        the longest one, and pooling padding is the single most common silent
        bug in this kind of module.
        """
        lengths = mask.sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(-1))
        return out.gather(1, idx).squeeze(1)

    def encode_strings(self, strings: Sequence[str]) -> torch.Tensor:
        """(N, d_bias) for a flat list of entry strings."""
        device = self.sentinel_embedding.device
        cids, cmask = pad_2d([encode_chars(s) for s in strings], device)
        ch = self._pool(self.char_gru, self.char_emb(cids), cmask)
        if not self.use_phonemes:
            return self.drop(self.norm(ch))
        pids, pmask = pad_2d([self.g2p(s) for s in strings], device)
        ph = self._pool(self.phone_gru, self.phone_emb(pids), pmask)
        return self.drop(self.norm(torch.cat([ch, ph], dim=-1)))

    def forward(self, catalogs: Sequence[Sequence[str]]) -> CatalogContext:
        """Encode a batch of catalogs, prepending the sentinel to each.

        `catalogs` must NOT already contain the sentinel -- this adds it. Pass
        `SampledCatalog.entries`, not `SampledCatalog.with_sentinel()[0]`.
        """
        device = self.sentinel_embedding.device
        B = len(catalogs)
        K = 1 + max((len(c) for c in catalogs), default=0)

        flat = [s for c in catalogs for s in c]
        enc = (self.encode_strings(flat) if flat
               else torch.zeros(0, self.d_bias, device=device))

        emb = torch.zeros(B, K, self.d_bias, device=device, dtype=enc.dtype)
        mask = torch.zeros(B, K, dtype=torch.bool, device=device)
        emb[:, 0] = self.sentinel_embedding.to(enc.dtype)
        mask[:, 0] = True                     # the sentinel is never masked

        pos = 0
        for b, c in enumerate(catalogs):
            n = len(c)
            if n:
                emb[b, 1:1 + n] = enc[pos:pos + n]
                mask[b, 1:1 + n] = True
                pos += n
        return CatalogContext(emb=emb, mask=mask,
                              entries=[["<no_match>"] + list(c) for c in catalogs])
