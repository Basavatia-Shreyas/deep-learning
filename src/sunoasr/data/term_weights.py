"""Per-token loss weights that make list terms count in the ASR loss.

Why
---
The first Stage-2 sweep showed the adapter learns to POINT at the right list
entry (val_hit_correct ~0.67) but not to WRITE it: on the test set the oracle
list (spoken drug present) and the absent list (spoken drug removed) gave the
same transcripts, drug for drug. The ASR loss is averaged over every token, and
a drug name is ~0.1% of them, so copying a name from the list barely moves the
loss and the adapter's output path never learns to do it.

What
----
Tokens that spell a term which is BOTH spoken in the clip AND on the clip's
list get weight `w`; every other token gets 1. Only list terms are weighted:
a spoken drug that is NOT on the list (a negative catalog) would reward the
adapter for fixing drugs without the list, which is a list-independent nudge
-- the shortcut we are trying to remove, not the behaviour we want.

How the tokens are found
------------------------
Each content token's character span is recovered by decoding the token
sequence cumulatively, and term mentions are found in that decoded string. So
the spans are consistent with the tokenizer by construction, whatever its
whitespace handling. Cost: one short decode per token, only for clips whose
list holds a spoken term (a few percent of clips).
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import torch


def term_char_spans(text: str, names: Iterable[str]) -> list[tuple[int, int]]:
    """Character spans of every mention of `names` in `text` (case-insensitive,
    whole words, any run of spaces or hyphens between a term's words)."""
    low = text.lower()
    spans = []
    for name in set(names):
        words = name.lower().split()
        if not words:
            continue
        pat = r"(?<![a-z0-9])" + r"[\s\-]+".join(map(re.escape, words)) + r"(?![a-z0-9])"
        spans += [(m.start(), m.end()) for m in re.finditer(pat, low)]
    return spans


def token_weights(ids: Sequence[int], tokenizer, names: Sequence[str], weight: float,
                  special_ids: Iterable[int] = ()) -> torch.Tensor:
    """Weights aligned with `ids`: `weight` on tokens overlapping a mention of
    one of `names`, 1.0 elsewhere (special tokens included)."""
    w = torch.ones(len(ids), dtype=torch.float)
    if not names or weight == 1.0:
        return w
    special = set(special_ids)
    pos = [i for i, t in enumerate(ids) if int(t) not in special]
    content = [int(ids[i]) for i in pos]
    bounds, prev = [], ""
    for j in range(len(content)):
        cur = tokenizer.decode(content[:j + 1], skip_special_tokens=True,
                               clean_up_tokenization_spaces=False)
        # a partial multi-byte character can decode shorter than its prefix
        bounds.append((min(len(prev), len(cur)), len(cur)))
        prev = cur
    spans = term_char_spans(prev, names)
    for (s, e), i in zip(bounds, pos):
        if e > s and any(s < te and e > ts for ts, te in spans):
            w[i] = float(weight)
    return w
