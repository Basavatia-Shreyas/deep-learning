# suno-asr

Patient-conditioned contextual biasing for on-device clinical ASR.

A trained cross-attention adapter that conditions a speech model on an
individual patient's medication list, evaluated on clinical error categories
rather than WER — and always reported alongside an over-correction rate, so a
system that simply forces catalog entries into the output cannot look good.

**Read `BOOKLET.md`.** It is the step-by-step build guide: every phase, the code
that matters inline, what can go wrong, and how to tell when a step is done.

## Quick start

```bash
conda env create -f environment.yml && conda activate asr-hf
pip install -e .
make test            # 95 tests, no GPU, ~1.5s
make help            # everything else
```

## Status

- **Tested and passing:** normalization, metrics, TextGrid parsing, FHIR record
  parsing, catalog construction, the `p_negative` sampler, the B4 baseline.
- **Verified numerically via a NumPy mirror:** the cross-attention algebra
  (`tests/test_adapter_math_numpy.py`).
- **Written but never executed:** everything that imports torch. Run
  `pytest tests/test_adapter_torch.py -v` on a GPU node before training.

## Layout

| Path | What |
|---|---|
| `src/sunoasr/normalize.py` | two-level text normalization |
| `src/sunoasr/metrics.py` | five category error rates, over-correction, clustered bootstrap |
| `src/sunoasr/catalog/` | drug lexicon, FHIR → catalog, distractors, `p_negative` sampler |
| `src/sunoasr/models/` | bias encoder, zero-init cross-attention, Whisper wrapper, losses |
| `src/sunoasr/train/` | Stage 1 fine-tuning (full/LoRA/decoder-only), Stage 2 adapter |
| `src/sunoasr/infer/` | record→catalog→transcript, baselines B1–B4 |
| `src/sunoasr/eval/` | decode, score, figures |
| `scripts/` | PACE ICE Slurm scripts |

## Data

PriMock57 (CC BY 4.0 — cite it) and Fareez et al. (CC0). `make data` fetches
both; see `src/sunoasr/data/download.py` for the verified sources and the two
download traps (Git LFS, and figshare's API being the only scriptable route).
