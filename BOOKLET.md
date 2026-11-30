# Patient-Conditioned Contextual Biasing for On-Device Clinical ASR
## Build booklet

Shreyas Basavatia · CS 7643 · companion to the `suno-asr` repository

---

## 0. How to use this

Every step has the same four parts:

| Part | What it is |
|---|---|
| **Goal** | one sentence, the thing that is true afterwards |
| **Do** | the commands, and the code if the code is the point |
| **Done when** | a check you can actually run — not "it works" |
| **Goes wrong** | the specific failure, and how to recognise it |

Steps are labelled to match your ClickUp tasks (A1–A16, B1–B2, C1–C4, D1–D4,
E1–E3, F1–F4), so the booklet and the schedule are the same plan.

**The code is already written.** This booklet explains it; the repository runs
it. Where a section shows code, that code is the real file contents, not a
sketch. The file map is §12.

Three things before you start:

1. **Run `make test` first.** 95 tests, no GPU, under two seconds. If they pass,
   the metrics, normalization, catalog and record-parsing layers work and you
   can stop worrying about them.
2. **Do Phase A properly.** Everything downstream reads the manifest and the
   splits. An error there is invisible and contaminates every number you
   report.
3. **One thing is not verified: the PyTorch code has never been executed.**
   It was written in an environment with no torch and no GPU. The tensor
   algebra is checked numerically through a NumPy mirror
   (`tests/test_adapter_math_numpy.py`) and the torch-level behaviour has a
   full test file ready to run — `tests/test_adapter_torch.py`, which skips
   itself when torch is missing. **Run it on PACE before you train anything.**
   §6.0 is that step.

---

## 1. What you are building

### In one paragraph

A doctor says "I've got you on metoprolol fifty milligrams." Whisper hears
"metropolol" or "Metropolitan," because drug names are rare, long, and sound
like each other. But the patient's own medication list is sitting right there in
the record, and `metoprolol` is on it. This project trains a small module that
reads that list and feeds it into the speech model *while it is listening* — not
as a find-and-replace afterwards. The hard part is not boosting the right word.
The hard part is **not** boosting the wrong one when the list is out of date, or
when the patient is talking about their holiday.

### The architecture

```
  audio ──► Whisper encoder ──► h  (B, T, 768)
                                 │
                                 ├──────────────► + delta ──► Whisper decoder ──► text
                                 │                   ▲
                                 │                   │
                       query     │          CatalogCrossAttention
                                 ▼                   ▲
                      ┌──────────────────┐           │
  patient record ────►│   BiasEncoder    ├───────────┘
  (FHIR / EHR)        │ chars + phonemes │  keys, values
                      │  + <no_match>    │
                      └──────────────────┘
```

Every encoder frame asks the catalog: *does anything here sound like what I am
hearing right now?* The answer is a vector added back onto that frame. One
injection, computed once, and every decoder step and every beam sees it.

### The three ideas that make it work

**1. The no-match sentinel.** Softmax sums to 1. Give the attention a catalog of
nothing but real drug names, and every frame — including silence, including
"how was your weekend" — is *forced* to spread its full attention mass across
drug names. There is no way to say "none of these." The sentinel is a learned
slot that absorbs that mass. Abstention becomes representable, and the attention
weight on the sentinel is directly readable as a confidence signal.

**2. Zero-initialized output projection.** The adapter's final linear layer
starts at exactly zero, so `delta = 0` and the wrapped model reproduces its
unbiased output bit for bit at step 0. Training departs from a known-good model
instead of a randomly perturbed one. (Same trick as LoRA's zero-init `B` and
ControlNet's zero convolutions.)

**3. `p_negative`.** A fraction of training catalogs contain *no* correct entry.
Without this, "copy something from the catalog" is always a winning strategy
during training, and the model learns it. At inference, on a stale record, it
will confidently substitute a catalog drug for whatever was actually said. That
is not a bug you patch later — it is baked in by the training distribution.

### Why this is publishable

Contextual biasing for ASR is well-trodden. Three things here are not:

- **The bias signal is one patient's own record**, not a domain vocabulary or a
  meeting's attendee list. Nobody has used an individual EHR this way.
- **The evaluation is clinical, not WER.** `take 100 mg` → `take 10 mg` and
  `take 100 mg` → `take 100 mg uh` score identically under WER. One is a tenfold
  dose error. Five category-restricted error rates separate them.
- **Over-correction is reported alongside every gain.** A system that forces
  every catalog entry into the output posts a superb medication error rate and
  is clinically useless. Reporting the pair is the honest version of the
  experiment — and the most interesting figure in the paper.

### Why it satisfies the class rubric

CS 7643 requires "significant training or non-trivial fine-tuning," not frozen
models and API calls. This has two trained stages, a custom loss function, a
custom architecture component, and three testable hypotheses:

| Rubric cell | Where it is satisfied |
|---|---|
| Loss function | `models/losses.py` — a two-term objective you wrote |
| Network inputs/outputs | catalog → embeddings → attention → delta |
| Hypotheses | H1 biasing beats prompting; H2 the sentinel controls over-correction; H3 phonemes beat graphemes |
| Training | Stage 1 (three variants) + Stage 2 (λ sweep) |
| Ablations | `p_negative=0`, no sentinel loss, no phoneme channel |

---

## 2. Setup — step A4

**Goal.** A working environment on PACE, a GPU you can see, and a green test
suite.

**Do.** Get an interactive node *first*. Every bug you hit in week one — a shape
mismatch, a missing package, an OOM at batch size 8 — costs one queue wait each
if you find it by submitting a batch job. On an interactive node you find all of
them in twenty minutes.

```bash
# On PACE ICE. Note: Slurm, not PBS — PACE migrated in 2023 and anything
# online using qsub is out of date.
salloc --account=gts-YOUR_PI --partition=ice-gpu --gres=gpu:1 \
       --cpus-per-task=8 --mem=32G --time=01:00:00

module load anaconda3
conda env create -f environment.yml      # creates `asr-hf`
conda activate asr-hf
pip install -e .                          # installs sunoasr in editable mode

# Caches on scratch, NOT home. Home has a hard quota and HF model caches plus
# checkpoints will blow through it mid-run.
export HF_HOME=$HOME/scratch/huggingface_cache   # sunoasr sets this itself on PACE
mkdir -p $HF_HOME

python -c "import torch; print(torch.__version__, torch.cuda.is_available(),
           torch.cuda.get_device_name(0))"
make test
```

**Done when.** `torch.cuda.is_available()` is `True`, you can name the GPU, and
`make test` reports 95 passed.

**Goes wrong.**

- `CUDA available: False` on a login node — that is correct, login nodes have no
  GPU. You must `salloc`.
- A V100 has no bfloat16. The scripts detect this and fall back to fp16 with a
  GradScaler, but **check your loss log for `nan`** on a V100 run; fp16 can
  produce `inf` in attention scores.
- Phase E (NeMo/Parakeet) needs **its own conda environment**. NeMo and
  `transformers` pin conflicting versions of several packages. Do not try to
  make one env serve both; you will spend a day on dependency resolution and
  break Phase D in the process.

---

## 3. Phase A — metrics and data (steps A1–A16)

This phase has no models in it. That is deliberate: it builds the ruler before
anything gets measured, so you are never tempted to adjust the ruler to flatter
a result.

### A1–A3 · Reading

Do these alongside the engineering, not before it. The HuggingFace Audio Course
(Units 1, 2, 5) is the fastest route into feature extraction, CTC and
seq2seq ASR. Then three papers, in this order:

1. **Whisper** — Radford et al., *Robust Speech Recognition via Large-Scale Weak
   Supervision* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)). The
   backbone. Note the 30-second window; it shapes the whole data pipeline.
2. **RNN-T** — Graves, *Sequence Transduction with Recurrent Neural Networks*
   ([arXiv:1211.3711](https://arxiv.org/abs/1211.3711)). The loss that
   marginalizes over alignments. You need this for Parakeet in Phase E.
3. **Contextual adapters** — Sathyendra et al., *Contextual Adapters for
   Personalized Speech Recognition in Neural Transducers*. The closest prior
   work: cross-attention over a catalog, injected into a transducer. Your
   difference is the bias signal (one patient's record) and the evaluation.

Also worth the hour: **FastConformer**
([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)) and **TDT**
([arXiv:2304.06795](https://arxiv.org/abs/2304.06795)) before Phase E,
and **Zipformer** ([arXiv:2310.11230](https://arxiv.org/abs/2310.11230)) if you
take that arm. The arXiv page for Zipformer lists no peer-reviewed venue —
it is widely cited as ICLR 2024, so confirm before you put a venue in the `.bib`.

### A5 · Download the data

```bash
python -m sunoasr.data.download --dest data/raw
```

Both corpora are verified as of 2026-11-04:

| | PriMock57 | Fareez et al. |
|---|---|---|
| Source | `github.com/babylonhealth/primock57` | figshare article `16550013` |
| Size | 57 consultations, 8h38m | `Data.zip`, 1.03 GB |
| Audio | wav 16-bit/16 kHz, **separate doctor and patient channels** | mp3 |
| Transcripts | **Praat TextGrid** with timings | plain text, **no timings** |
| Licence | CC BY 4.0 (attribution required — cite it) | CC0 |

Two traps, both handled by the script but worth knowing:

- **PriMock57 audio is in Git LFS.** A plain `git clone` without `git-lfs`
  installed gives you pointer files of a few hundred bytes, and every audio load
  fails later with a cryptic format error. The downloader checks for files under
  10 KB and refuses to continue.
- **The figshare article page and the DOI link both reject scripted clients.**
  The API endpoint works. The script resolves through
  `api.figshare.com/v2/articles/16550013` and falls back to the verified direct
  URL. It also checks the md5 (`9c79f2050dbdaf13fb1c2c5d38587d60`) — a truncated
  1 GB download unzips "successfully" minus its tail, and you find the missing
  interviews three weeks later while debugging a split.

**Done when.** `ls data/raw/primock57/audio/*.wav | wc -l` is non-zero and the
files are megabytes, not bytes.

### A6 · Open three transcripts by hand

**Do this before writing any pipeline code.** Open three TextGrid files and read
them. You are looking for: how fillers are transcribed, whether numbers are
digits or words, how drug names are capitalised, what the `<UNSURE>` and
`<UNIN/>` tags look like in context.

Then run the audit:

```bash
python -m sunoasr.data.segment --audit
```

The number that matters most is `filler_rate` per corpus. If PriMock57
transcribes "uh" and Fareez does not, scoring them together without
`--drop-fillers` charges the model for a transcription convention rather than a
recognition error.

**Goes wrong.** Skipping this step. Every surprising result in Phase B traces
back to a transcript convention you did not look at.

### A7–A9 · The metrics

This is the intellectual core of the evaluation, and it is already written and
tested. The motivating example, from `tests/test_metrics.py`:

```python
ref      = "take 100 mg of metoprolol daily and rest"
h_dose   = "take 10 mg of metoprolol daily and rest"    # tenfold dose error
h_filler = "take 100 mg of metoprolol uh daily and rest"  # a filler word

count_all(ref, h_dose).rate   == count_all(ref, h_filler).rate   # IDENTICAL WER
count_all(ref, h_dose,   is_dosage).attributable_rate == 0.5
count_all(ref, h_filler, is_dosage).attributable_rate == 0.0
```

Identical WER; 50% versus 0% dosage error. That gap is the argument for the
whole metric suite.

**The five categories.** Error rate for a category is
`(substitutions + deletions on reference tokens of that category) / (reference
tokens of that category)`. Insertions have no reference token to be charged to,
so they are reported separately — except for medications, where an inserted drug
name is exactly the hallucination you want to catch.

| Category | Tokens |
|---|---|
| `medication` | drug names, **scored atomically** (see below) |
| `dosage` | numbers and units |
| `negation` | no / not / denies / without / … |
| `laterality` | left / right / bilateral |
| `temporal` | days / weeks / ago / daily / bid / … |

**Atomic medication scoring.** `hydrochlorothiazide` mis-transcribed as
`hydro chloro thiazide` is one drug wrong. Token-wise it is 1 deletion + 3
insertions, so it hurts four times as much as it should, and `Advair Diskus` →
`Advair Diskin` scores 50% (one of two tokens) rather than 100% (one of one
drug). `normalize.atomize` joins known multi-word names into single tokens
before scoring, so the medication error rate means *fraction of drugs the model
got wrong* — the clinically meaningful quantity.

**The counterweight.** `over_correction_rate` is what stops the headline number
being gameable:

```python
def over_correction_rate(scored):
    """Fraction of NEGATIVE utterances where a catalog term was output anyway."""
    neg = [s for s in scored if s.catalog_negative]   # reference has no catalog term
    if not neg:
        return float("nan")
    return sum(s.catalog_false_alarm for s in neg) / len(neg)
```

The denominator is the negative subset only — the one place a false alarm is
unambiguously identifiable. **Report it with every medication error rate or
report neither.**

**Counts, not rates, until the very end.** `ErrorCounts` objects add; rates do
not. The mean of per-utterance WERs is not the corpus WER, and on short
utterances the difference is large. An empty reference gives `NaN`, not `0.0` —
zero would silently pull the mean down.

**Confidence intervals cluster by encounter.** Utterances from one consultation
share speakers, acoustics and a drug list. Resampling utterances treats 30
correlated observations as 30 independent ones and produces intervals about
√30 too narrow, which is how people accidentally claim significance. There is a
test that asserts the clustered interval is strictly wider.

For every "we beat the baseline" claim, use `paired_bootstrap_delta`: same
utterances, paired by uid. Pairing removes utterance difficulty, which is most of
the variance.

**Done when.** `pytest tests/test_metrics.py -q` passes and you can explain,
out loud, why the two hypotheses above have the same WER.

### A11–A13 · Manifest, normalization, splits

```bash
python -m sunoasr.data.segment --out data/processed/manifest.jsonl
python -m sunoasr.data.splits  --manifest data/processed/manifest.jsonl \
                               --out data/processed/splits.json
```

**One manifest is the source of truth.** Every later stage reads it and nothing
else. That is what makes the paired bootstrap valid — baseline, fine-tune and
adapter are scored on byte-identical segments.

**Normalization is two levels, in this order.** Level 1 removes differences that
are not recognition errors (casing, punctuation, "ten milligrams" → "10 mg").
Level 2 atomizes multi-word drug names. Running them in the other order
re-splits the names you just joined.

Writing it surfaced four bugs that are now regression tests — all four are the
kind that silently corrupt a metric rather than crash:

```python
"1,000 units"                        -> "1000 unit"   # not "1 000 unit"
"blood pressure one twenty over eighty" -> "... 120 over 80"  # not 21
"Advair Diskus (two puffs) daily"    -> "advair diskus 2 puff daily"
"take it B.I.D."                     -> "take it bid"
```

The second is worth dwelling on. English speakers say vitals and three-digit
doses by *concatenation*: "one twenty" is 120, not 1 + 20. The giveaway is a 1–9
unit word immediately followed by a tens word, which never occurs in additive
form — you say "twenty one," never "one twenty," when you mean 21. An additive
parser turns every blood pressure in the corpus into a two-digit number and your
dosage error rate becomes meaningless.

What is deliberately **not** normalized: frequency abbreviations ("twice a day"
vs "BID"), negation phrasing, laterality words. Those differences *are* the
errors you are measuring.

**Splits are on `encounter_id`. Always.** Random utterance splits put utterances
from the same consultation in train and test — same speakers, same microphone,
same room, same drug list. A model that memorizes "this voice says metoprolol"
scores beautifully and has learned nothing. The loss curves look perfect. The
split uses a SHA-256 hash of the encounter id, not Python's `hash()`, which is
salted per process and would reshuffle your "held-out" set between runs.

**Two split schemes; pick one per run.** Both split by encounter, each
corpus separately, with exact counts (encounters ordered by hash, cut at
`round(frac * n)`).

| Scheme | Fareez | PriMock57 | Claim it supports |
|---|---|---|---|
| `mixed` (default) | 70/15/15 | 50/15/35 | trained on diverse audio; per-corpus test results |
| `holdout` | 70/15/15 | 0/0/100 (test only) | generalizes to a corpus never seen in training |

PriMock gets a bigger test share under `mixed` because it has only 57
consultations; at 15% its test set would be ~9 encounters. **The Fareez
encounters land in the same splits under both schemes**, so Fareez test
numbers are directly comparable across the two runs.

```bash
make splits                    # -> splits_mixed.json
make splits SCHEME=holdout     # -> splits_holdout_primock57.json
```

Every later target takes the same `SCHEME=` and writes under
`checkpoints/<tag>/` and `results/<tag>/`, so a second run with the other
scheme never overwrites the first. For sbatch, pass the tag:
`sbatch --export=ALL,TAG=holdout_primock57 scripts/pace_stage1.sbatch lora`.
Always report test results **per corpus** as well as pooled (`make score`
does both).

> **The overlap you must resolve.** If you use the Ellis et al.
> clinician-labelled severity judge set, note it is built from **21 PriMock57
> consultations**. Using it to score a system while also training on PriMock57
> is double-dipping — the judge's labels were derived from
> those recordings. Either exclude those 21 encounters
> (`--exclude-file ellis_overlap.txt`) or report the overlap explicitly. Pick
> one and write it down.

**Done when.** `splits.json` exists and is committed to git. Results from a
different split are not comparable to each other.

### A14 · The EDA that decides the design

```bash
python -m sunoasr.data.segment --audit
```

Then compute, by hand or in a notebook, the one number this project turns on:

> **What fraction of utterances contain at least one medication name?**

If it is 5%, then 95% of your test set cannot possibly be improved by catalog
biasing, your corpus-level medication error rate is computed over a small
denominator with wide CIs, and your headline WER will barely move no matter how
well the adapter works. That is not a failure — but you must know it *before*
you design the experiment, because it changes what you report: per-category
rates on the drug-bearing subset, with the subset size stated, rather than a
corpus WER that is mathematically incapable of showing your effect.

**Done when.** You can state that number, and you have decided what your
headline metric is in light of it.

### A15–A16 · Catalog construction

Neither corpus ships patient records, so catalogs must be constructed — and
*how* decides whether your result means anything.

```python
from sunoasr.catalog.build import CatalogSpec, oracle_catalog, ConfusableIndex
from sunoasr.catalog.lexicon import DrugMatcher, default_lexicon

matcher = DrugMatcher(default_lexicon())        # 173-entry seed lexicon
index   = ConfusableIndex(matcher.entries)

cat, truth = oracle_catalog(
    "I have you on metoprolol fifty milligrams and lisinopril ten milligrams",
    CatalogSpec(size=12, confusable_fraction=0.5, seed=1),
    matcher=matcher, index=index)
# truth == ['metoprolol', 'lisinopril']
```

**Distractors are the part that makes the task hard.** Random drugs are too
easy — the model separates `metoprolol` from `cetirizine` acoustically without
help. `ConfusableIndex` draws same-class first, then orthographic neighbours:

```
confusable('metoprolol') -> atenolol, carvedilol, bisoprolol, propranolol, propofol
confusable('clonazepam') -> diazepam, lorazepam, alprazolam, chlorphenamine
```

If your catalogs are random-only, expect a large gain that evaporates on any
realistic record.

**A bug worth knowing about,** because it is the kind that survives review:
`include_truth=False` originally only removed the spoken drug from `truth`. Both
distractor pools drew from the full lexicon, so the correct answer wandered back
in as a "distractor" and a catalog built as *negative* silently contained the
answer. That would have destroyed the `p_negative` ablation and the absent-drug
subset of experiment E3 — while every number still looked plausible. There is a
30-seed regression test for it now.

**A note on the lexicon.** `data/lexicons/drugs_seed.txt` has 173 entries, chosen
to cover what actually appears in primary-care dialogue. It is a seed, not
RxNorm. For a published result, swap in real RxNorm: take `RXNCONSO.RRF`, keep
`SAB=RXNORM` and `TTY ∈ {IN, BN, PIN}`, and write name/rxcui/class columns in the
same TSV format. ~30k entries; the matcher handles it. Validate NER
precision/recall on 30 hand-checked utterances (step A16) before trusting it —
`DrugMatcher.names_in` is a gazetteer, so its recall is exactly its coverage.

---

## 4. Phase B — the first baseline (steps B1–B2)

**Goal.** A number on the board. Off-the-shelf Whisper-small on the held-out
test set, scored with your own metrics.

```bash
python -m sunoasr.eval.decode --manifest data/processed/manifest.jsonl \
    --splits data/processed/splits.json --split test \
    --arm b1 --stage1 openai/whisper-small --out results/b0_pretrained.jsonl

python -m sunoasr.eval.score --manifest data/processed/manifest.jsonl \
    --hyps results/b0_pretrained.jsonl --out results/b0.md
```

**Done when.** You have a WER and five category error rates, and the medication
error rate is clearly the worst of them. If it is not, something is wrong with
your drug lexicon — check `DrugMatcher.names_in` on ten utterances by hand.

**B2: reproduce Faulkenberry's drug-name error rates.** Published on-device
clinical ASR numbers exist for these models. Landing in the same neighbourhood
is how you confirm your pipeline is sane before you start changing things. If
you are 20 points off, the problem is your normalization or your segmentation,
not the model.

**Goes wrong.** Decoding the wrong split. Decode `test`, score `test`,
and never look at the test set again until Phase F. Every time you peek and
adjust, you spend a little of its validity.

---

## 5. Phase C — Stage 1 domain fine-tuning (steps C1–C4)

**Goal.** A Whisper checkpoint adapted to clinical speech, with no biasing in
it at all.

**Notebooks.** `notebooks/01_eda_and_data.ipynb` runs the medical-term EDA
(RxNorm lexicon via RxNav, scispaCy UMLS tagging in a separate `med-eda` env,
optional Claude second annotator) and builds the extra training data
(AfriSpeech clinical, MultiMed English, United-Syn-Med, Kaggle medical speech;
train-only) as `DATA=ext`. `notebooks/02_stage1.ipynb` runs Stage 1 with every
knob exposed (`DATA`, `VARIANT`, `LORA_R`, `CORPUS_WEIGHTS`, ...), decodes the
test set and compares runs. Makefile equivalents: `make stage1 SCHEME=holdout
DATA=ext VARIANT=lora`.

### Why two stages

If you fine-tune the backbone and add the adapter at once, you cannot say which
produced the improvement. Stage 1 adapts Whisper to clinical speech; Stage 2
freezes that and trains *only* the adapter. Any change Stage 2 produces is then
attributable to patient conditioning. **This separation is the experimental
design, not a convenience.**

### Three variants — and the comparison is a result

```bash
sbatch scripts/pace_stage1.sbatch full
sbatch scripts/pace_stage1.sbatch lora
sbatch scripts/pace_stage1.sbatch decoder_only
```

| Variant | Trains | Why |
|---|---|---|
| `full` | all 244M | strongest fit, most overfitting risk, ~3 GB of Adam state |
| `lora` | rank-16 on `q/k/v/out_proj`, ~1% | fits a V100, low-rank acts as a regularizer, folds into the base weights at inference so it costs nothing on device |
| `decoder_only` | decoder only, encoder frozen | tests whether the clinical gain is a **language** problem or an **acoustic** one |

That last one is the cheap, genuinely informative experiment. If `decoder_only`
matches `full`, the problem is lexical — the decoder has simply never seen these
drug names — and that reframes your entire paper.

### The LoRA learning rate

```python
lr = {"full": 1e-5, "lora": 1e-3, "decoder_only": 1e-5}[variant]
```

LoRA needs ~100× the learning rate of full fine-tuning. Its `B` matrix starts at
zero, and `1e-5` will barely move it — which looks exactly like "LoRA doesn't
work on this task." It is the single most common wasted week in a LoRA project.

### Two Whisper-specific bugs that are already handled

**The BOS token, in `train/collate.py`:**

```python
for ex in batch:
    lab = ex.labels
    if self.bos is not None and lab.numel() and int(lab[0]) == self.bos:
        lab = lab[1:]          # the model prepends it AGAIN internally
    label_list.append(lab)
```

The tokenizer prepends `decoder_start_token_id`, and
`WhisperForConditionalGeneration` prepends it again. Leave both and every target
is shifted by one. The symptom is not a crash: the loss plateaus around 2–3 and
the model emits plausible but systematically off-by-one text.

**Label padding must be `-100`,** not the tokenizer's pad id. HuggingFace's loss
uses `ignore_index=-100`; padding with the pad token trains the model to emit
padding, and the loss looks fine while the output degrades.

### C4 · The overfitting analysis

Keep the checkpoint with the best **validation** loss, not the last epoch. On a
few hundred encounters, Whisper-small starts overfitting within 2–3 epochs and
the final checkpoint is routinely worse than epoch 2. `stage1_finetune.py` saves
on improvement only.

Validation loss is token-weighted, not batch-averaged — a batch of short
utterances is not worth as much as a batch of long ones, and averaging per batch
silently reweights your validation set.

**Done when.** Three checkpoints exist, you have a plot of train/val loss for
each, and you have written down `checkpoints/stage1_lora/best/metrics.json`'s
`val_loss`. **You need that number in Phase D.**

---

## 6. Phase D — the adapter (steps D1–D4)

This is the novel part. Everything up to here was scaffolding.

**Notebook.** `notebooks/03_stage2.ipynb` runs this phase end to end: the torch
tests, an EDA of the drugs and simulated records the adapter sees, the step-0
smoke test, the λ sweep and test decodes as background jobs (one queue per
GPU), and the results table and figures. Simulated test records are built per
encounter (`decode --record-scope encounter`), so every utterance of a visit
gets the same catalog.

### 6.0 · Run the torch tests first

Before any of this: the PyTorch code in this repository has never been executed.
It was written without torch available. Run:

```bash
pytest tests/test_adapter_torch.py -v
```

That file checks head reshaping, `masked_fill`, packed sequences, the forward
hook, dtype handling, and that gradients reach the adapter and nothing else. It
also loads `whisper-tiny` and asserts the zero-init adapter produces
**bit-identical** logits to the unbiased model. Twenty minutes here saves a day
of debugging a training run.

### D1 · BiasEncoder — turning strings into vectors

Drug-name errors are **phonetic** errors. Apple's own `contextualStrings`
documentation says it outright: *"you might also include domain-specific
terminology or unusual or made-up words, but the system may not estimate their
pronunciation correctly."* A character-only encoder knows `metoprolol` and
`metolazone` differ by four characters, but not that they differ by two phones
in a stressed syllable.

So each entry is encoded twice and concatenated:

```python
class BiasEncoder(nn.Module):
    def __init__(self, d_bias=256, d_char=64, d_phone=64, use_phonemes=True, ...):
        half = d_bias // 2
        self.char_emb  = nn.Embedding(CHAR_VOCAB,  d_char,  padding_idx=PAD)
        self.char_gru  = nn.GRU(d_char,  half // 2, batch_first=True, bidirectional=True)
        self.phone_emb = nn.Embedding(PHONE_VOCAB, d_phone, padding_idx=PAD)
        self.phone_gru = nn.GRU(d_phone, half // 2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(d_bias)
        # Index 0 of every catalog. A FREE parameter, not the encoding of the
        # string "<no_match>": its job is to be a destination for attention
        # mass, not to represent a word.
        self.sentinel_embedding = nn.Parameter(torch.randn(d_bias) * 0.02)
        self.g2p = G2P()
```

**Character-level, not wordpiece** — deliberate. A wordpiece tokenizer shatters
rare drug names into meaningless fragments with no useful embeddings.
Characters are a closed set of ~40 symbols, so there is no OOV problem at all.

**The pooling trap.** The BiGRU must take the last **real** timestep, not the
last timestep:

```python
@staticmethod
def _pool(gru, emb, mask):
    lengths = mask.sum(dim=1).clamp(min=1)
    packed  = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(),
                                                batch_first=True, enforce_sorted=False)
    out, _  = gru(packed)
    out, _  = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
    idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(-1))
    return out.gather(1, idx).squeeze(1)
```

Pool the last timestep instead and every short entry in a batch picks up the
padding of the longest one. `test_bias_encoder_pooling_ignores_padding` asserts
that encoding `["a", "metoprolol"]` together gives the same vectors as encoding
each alone.

**On g2p.** `g2p_en` gives real ARPAbet; there is a crude letter-to-sound
fallback so the code still runs without it. The fallback carries little
information, so `stage2_adapter.py` logs `g2p_available` and warns. **Do not
report a phoneme-channel ablation from a fallback run.**

### D1 · CatalogCrossAttention — the injection

```python
class CatalogCrossAttention(nn.Module):
    def __init__(self, query_dim, bias_dim, out_dim, n_heads=4, dropout=0.0):
        super().__init__()
        if bias_dim % n_heads != 0:
            raise ValueError(f"bias_dim {bias_dim} must be divisible by n_heads {n_heads}")
        self.h, self.dim = n_heads, bias_dim
        self.head_dim = bias_dim // n_heads
        self.q   = nn.Linear(query_dim, bias_dim, bias=False)
        self.k   = nn.Linear(bias_dim,  bias_dim, bias=False)
        self.v   = nn.Linear(bias_dim,  bias_dim, bias=False)
        self.out = nn.Linear(bias_dim,  out_dim)
        # THE WHOLE POINT. Do not "improve" this to xavier_uniform_.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query, catalog_emb, catalog_mask):
        B, T, _ = query.shape
        # An all-masked row makes every logit -inf, softmax returns NaN, and the
        # NaN propagates into every parameter on the backward pass. The sentinel
        # guarantees a live slot, so this only fires on a hand-built context.
        if not bool(catalog_mask.any(dim=-1).all()):
            raise ValueError("every catalog row must have >=1 unmasked entry "
                             "(did you forget the sentinel?)")

        Q = self.q(query).view(B, T, self.h, self.head_dim).transpose(1, 2)
        K = self.k(catalog_emb).view(B, -1, self.h, self.head_dim).transpose(1, 2)
        V = self.v(catalog_emb).view(B, -1, self.h, self.head_dim).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / self.head_dim ** 0.5     # (B,h,T,K)
        # Mask BEFORE softmax. Masking after renormalizes nothing and silently
        # trains the model to attend to padding slots.
        scores = scores.masked_fill(~catalog_mask[:, None, None, :], float("-inf"))

        attn  = scores.softmax(dim=-1)
        ctx   = (attn @ V).transpose(1, 2).reshape(B, T, self.dim)
        delta = self.out(self.drop(ctx))

        # Keep -inf OUT of the returned scores: downstream log_softmax would
        # otherwise see NaN after the head-mean. -1e9 is finite and softmaxes to ~0.
        safe = scores.masked_fill(~catalog_mask[:, None, None, :], -1e9)
        return delta, safe.mean(dim=1), attn.mean(dim=1)
```

Three things to hold onto:

- **`delta` is exactly zero at init**, so `h + delta == h` bit for bit. Without
  this, the first few hundred steps inject noise into a *frozen* encoder's
  hidden states and the ASR loss spikes — and with a frozen backbone it may
  never recover, because nothing else in the model can compensate.
- **Masking happens before softmax.** `test_masking_before_softmax_changes_the_result`
  in the NumPy mirror demonstrates that masking afterwards leaves rows summing
  to less than 1.
- **Pre-softmax `scores` are returned separately** from post-softmax `attn`,
  because the frame-level loss needs `log_softmax(scores)` and
  `log(softmax(x))` loses precision and returns `-inf` for anything that
  softmaxed to zero.

### D1 · BiasedWhisper — where the injection goes

Whisper is encoder–decoder. The audio goes through the encoder once; the decoder
cross-attends to its hidden states at every output step. So inject at the
**encoder output**: one injection, computed once per utterance, and every
decoder step and every beam gets it free.

`generate()` calls the encoder internally, so there is nowhere to pass an extra
argument. Hence a forward hook plus a scoped context:

```python
@contextlib.contextmanager
def catalog(self, catalogs):
    """Everything inside sees it; nothing outside does.

    catalogs=None runs the UNBIASED model, which is how you produce the paired
    no-catalog hypothesis for the over-correction metric from identical weights.
    """
    prev = self._ctx
    self._ctx = self.bias_encoder(catalogs) if catalogs is not None else None
    try:
        yield self
    finally:
        self._ctx = prev

def _hook(self, module, args, output):
    if self._ctx is None:
        return output
    is_tuple = isinstance(output, tuple)
    h = output[0] if is_tuple else output.last_hidden_state
    delta, scores, attn = self.injector(h, self._ctx.emb.to(h.dtype), self._ctx.mask)
    self.last_attn, self.last_scores = attn, scores
    h = h + delta
    if is_tuple:
        return (h,) + tuple(output[1:])
    output.last_hidden_state = h
    return output
```

One subtlety worth the three lines it costs:

```python
def train(self, mode=True):
    """Keep the frozen backbone in eval mode even when the adapter trains."""
    super().train(mode)
    if not any(p.requires_grad for p in self.whisper.parameters()):
        self.whisper.eval()
    return self
```

Without it, `model.train()` re-enables Whisper's dropout. The weights do not
change, but the hidden states the adapter sees are noisy and different every
epoch — so the adapter learns to compensate for dropout noise instead of
learning the catalog.

And save the adapter alone (~5 MB), not the whole model (~1 GB): a λ sweep that
writes a full checkpoint per epoch will fill your PACE scratch quota and die at
epoch 4 of 10.

### D2 · The loss — and a design flaw that testing caught

The objective is `L = L_ASR + λ · L_bias`. `L_ASR` alone gives the adapter almost
no signal about the catalog: a drug name is a few tokens out of a few hundred,
so the token-averaged loss barely moves when it changes, and the adapter settles
into emitting a near-constant delta. `L_bias` makes *"attend to the entry being
said, and to the sentinel when none is"* an explicit objective.

**Real entries are max-pooled over time.** An entry is "attended" if *any* frame
attends to it. Mean-pooling would require a drug mentioned once in a 30-second
utterance to dominate the average — pushing the model to attend to it at every
frame, which is precisely the behaviour that produces over-correction.

**The sentinel is min-pooled, and this is not a detail.** The first version of
this loss max-pooled everything. Writing the test exposed why that is fatal:

> In any utterance that *contains* a drug, the sentinel still correctly holds
> almost all the attention during the other ~90% of frames. Its max-pooled value
> is therefore ~1.0. With an utterance-level target of 0, the loss charges
> `-log(1e-6) ≈ 13.8` for the sentinel **doing exactly its job** — and the
> gradient fights the mechanism the sentinel exists to provide.

Min-pooling states the right requirement in both directions with one expression:

- positive utterance (sentinel target 0) → **some** frame must release the
  sentinel, so the min should be low
- negative utterance (sentinel target 1) → **no** frame may release it, so the
  min should be high

```python
a = attn.masked_fill(~catalog_mask[:, None, :], 0.0)
fm = frame_mask[:, :, None]
a_for_max = a.masked_fill(~fm, 0.0)      # 0 is the floor for a probability
a_for_min = a.masked_fill(~fm, 1.0)      # 1 is the ceiling

real = catalog_mask.clone()
real[:, sentinel_index] = False
pooled = a_for_max.max(dim=1).values.clamp(eps, 1 - eps)
loss   = F.binary_cross_entropy(pooled, tgt, reduction="none")
num, den = (loss * real).sum(), real.sum()

if supervise_sentinel:                                   # min-pool the sentinel
    s_min  = a_for_min[:, :, sentinel_index].min(dim=1).values.clamp(eps, 1 - eps)
    num = num + F.binary_cross_entropy(s_min, tgt[:, sentinel_index],
                                       reduction="none").sum()
    den = den + float(B)
return num / den
```

`supervise_sentinel=False` is a legitimate configuration, not a degraded one:
because each attention row sums to 1, pushing every real entry's attention down
on a negative catalog already forces the mass onto the sentinel implicitly. Run
both — the explicit term usually converges faster, and the ablation is worth a
line in the paper.

**The frame mask is mandatory for Whisper.** Whisper pads every input to 30
seconds. A 4-second utterance is 200 real frames followed by 1,300 frames of
padded silence, over which attention is unconstrained garbage. Max-pool across
them and you will get a confident match for a drug that was never said — so the
loss trains on noise, the over-correction rate climbs, and you will not find the
reason by reading the model code.

```python
n = ceil(duration_seconds * 50)     # Whisper: 50 encoder frames/s
frame_mask[b, :n] = True
```

`collate.py` builds it. `test_frame_mask_excludes_padded_frames` asserts it
matters.

**Log the sentinel every epoch.** It is the most diagnostic number in Stage 2:

| `sentinel` | Meaning |
|---|---|
| ~1.0 everywhere | the adapter has learned to ignore the catalog — raise λ |
| ~0.0 everywhere | it is forcing a match on every frame — lower λ, raise `p_negative`, and expect a terrible over-correction rate |
| high on drugless utterances, low on drug mentions | **working** |

### D2 · The catalog sampler — `p_negative`

```python
@dataclass
class SamplerConfig:
    p_negative: float = 0.3
    size_choices: tuple = (5, 10, 20, 40, 60, 100)
    size_weights: tuple = (0.15, 0.25, 0.25, 0.15, 0.10, 0.10)
    confusable_fraction: float = 0.5

    def __post_init__(self):
        if self.p_negative == 0.0:
            warnings.warn(
                "p_negative=0.0: every training catalog will contain the correct "
                "answer. The adapter will learn to always copy from the catalog "
                "and will over-correct at inference. Use this only as a "
                "deliberate ablation.", RuntimeWarning, stacklevel=2)
```

**Start at 0.3. Report the ablation at 0.0** — that row is the most convincing
single result in the paper, because it shows the over-correction rate blowing up
while the medication error rate barely moves. It demonstrates that your headline
number is not the whole story and that you knew it.

Two more things the sampler gets right:

- **Catalog size is sampled per example.** Real catalogs range from 5 to 100
  entries. Train on one fixed size and the model degrades off it.
- **Drugless utterances are kept** — and they are *free negatives*. The catalog
  is populated, nothing in it is correct, and they are the majority of real
  speech. They are also exactly where over-correction happens. Filtering them
  out, which is tempting because "they have no drug to get right," removes the
  only training signal against false alarms.

Audit before training. Do not trust the config:

```python
summarize(sampler, references)
# {'frac_negative': 0.65, 'frac_drugless_reference': 0.50,
#  'mean_catalog_size': 34.5, 'mean_positives_when_positive': 1.0}
```

`frac_negative` should be about `p_negative + drugless_share`. If it is 1.0,
your drug matcher is finding nothing — a lexicon problem, not a sampler problem.

### D3 · Training the adapter

```bash
sbatch scripts/pace_stage2.sbatch      # a job ARRAY: four λ in parallel
```

A job array, not a bash loop. Four λ values run on four GPUs instead of serially
on one, and a crash at λ=1.0 does not cost you the other three.

**Two assertions that catch almost every failure in this phase:**

```python
counts = model.param_counts()
assert counts["trainable"] == counts["adapter_total"], "backbone is not frozen"
assert model.injector.is_identity(), "adapter must start as an exact no-op"

# ... and then, before the first optimizer step:
zero = evaluate(model, dl_va, ...)
assert abs(zero["val_asr"] - baseline_asr_loss) < 1e-3
```

That last one is why you wrote down the Stage-1 validation loss in C4. Pass it
as `--baseline-asr-loss` and the step-0 check becomes an assertion. If the
zero-init adapter changes the output at all, then the catalog is leaking through
some other path, the backbone is not actually frozen, or you loaded the wrong
checkpoint. **Stop and find out which.** It will not fix itself, and six hours
later you will have a quiet null result and no idea why.

**On λ.** Sweep `0.1, 0.3, 1.0, 3.0`. Too small and the adapter is a no-op — it
already starts as one, so it simply stays there. Too large and it learns to
satisfy the attention objective while the ASR output degrades: rising
over-correction, falling medication error. Report WER *and* over-correction at
every point, not just the best one.

### D4 · Frame-level loss (stretch — scheduled for January)

```python
def bias_loss_frame(scores, frame_targets, catalog_mask, label_smoothing=0.0):
    B, T, K = scores.shape
    scores = scores.masked_fill(~catalog_mask[:, None, :], -1e9)
    return F.cross_entropy(scores.reshape(B * T, K), frame_targets.reshape(B * T),
                           ignore_index=IGNORE, label_smoothing=label_smoothing)
```

Sharper supervision, but it needs frame-level alignment: run forced alignment
(torchaudio's `forced_align`, or MFA) on the reference, map each drug mention's
time span to encoder frames (`frame = round(t_seconds * 50)`), and fill the span
with that entry's catalog index. Everything else is 0 (the sentinel).

Off-by-one in the frame rate is the usual bug. **Plot one aligned utterance
before training on 5,000.** This is correctly scheduled as a stretch goal — do
not block Stage 2 on it.

---

## 7. The patient record path — from EHR to catalog at inference

This is the part that makes the method a product feature rather than an
experiment, and it is what Suno would actually ship.

```
record (FHIR Bundle or flat JSON)
  → PatientRecord                       catalog/fhir.py
  → catalog: list[str]                  record.to_catalog(as_of=visit_date)
  → embeddings + sentinel               models/bias_encoder.py
  → added to encoder hidden states      models/cross_attention.py
  → transcript                          whisper.generate
```

### Parsing the record

```python
from sunoasr.catalog.fhir import load_record
import datetime as dt

record  = load_record("examples/patient_fhir_bundle.json")
catalog = record.to_catalog(active_only=True,
                            include_allergies=True,
                            as_of=dt.date(2024, 6, 1),   # THE ENCOUNTER DATE
                            max_entries=100)
```

The resources that matter:

| FHIR resource | What you get |
|---|---|
| `MedicationRequest` | prescriptions — the main source |
| `MedicationStatement` | patient-reported meds, including OTC |
| `MedicationDispense` | what the pharmacy actually handed over |
| `AllergyIntolerance` | drug names that *must* be transcribed correctly |
| `Condition` | problem list → disease terms, not drugs |

The parser is deliberately tolerant — unknown resource types, missing codings
and absent dates are skipped rather than raised, because real bundles are messy
and a crash mid-corpus costs a whole run. What it will **not** do is invent a
medication name: a resource with no resolvable name is dropped and counted in
`parse_fhir_bundle.dropped`. It prefers RxNorm codings over free text, resolves
`medicationReference` into `contained` resources, and excludes resolved
conditions.

### Status and date filtering is the point, not an option

A real record contains stopped, completed and entered-in-error medications going
back years. Dump all of them and you get a 60-entry catalog of mostly wrong
answers — which is precisely the condition experiment E3 measures.

**`as_of` is exclusive, and that matters.** A prescription written *during* the
consultation carries that consultation's date. An inclusive `<=` leaves it in
the catalog and hands the model the answer to the sentence it is about to
transcribe. This was a real bug in this code, caught by a test:

```python
rec.to_catalog(as_of=dt.date(2024, 6, 1))
# 'amoxicillin' (authored 2024-06-01, AT the visit) is EXCLUDED  ✓
# 'metoprolol'  (authored 2024-02-14)               is kept      ✓
```

The leak is invisible in every metric. It just makes the method look excellent
retrospectively and worse the day it goes live — the hardest kind of regression
to diagnose. Set `--visit-date` always; `transcribe.py` warns loudly when you do
not.

**The 100-entry cap matches Apple's documented `contextualStrings` limit**
("Limit the total number of phrases across all tags to no more than 100"), so a
catalog that fits here also fits the on-device baseline. Ordering is by recency,
most recent first, which is what decides *which* drugs survive the truncation.

### Running it

```bash
python -m sunoasr.infer.transcribe \
    --audio consultation.wav \
    --record examples/patient_fhir_bundle.json \
    --visit-date 2024-06-01 \
    --stage1 checkpoints/stage1_lora/best \
    --adapter checkpoints/stage2_lam0.3/adapter_best.pt
```

Output includes the readable diagnostic:

```
--- consultation.wav
and you take metoprolol fifty milligrams twice a day
    sentinel=0.61  top=[{'entry': 'metoprolol', 'peak_attention': 0.83},
                        {'entry': 'lisinopril', 'peak_attention': 0.09}]
```

`peak_attention` per entry is *"which catalog entry did the model think it heard,
and where."* It is the figure for the paper and the debugging tool for
everything else.

### PHI

Nothing in this code logs catalog contents. Keep it that way — a debug print of
a catalog is a disclosure. `--debug-catalog` exists for development on synthetic
records only, and says so.

### Simulated records for the experiments

No public dialogue corpus ships paired records, so E3 uses
`build.simulated_record`: spoken drugs become active prescriptions dated before
the encounter; confusable and random drugs fill in history and stopped entries.
Then `staleness_variant` degrades it the way real records degrade:

| Mode | What it is |
|---|---|
| `fresh` | active meds as of the encounter date — the ceiling |
| `stale` | active meds as of 12 months earlier — misses new drugs |
| `all_history` | every med ever recorded, active or not — realistic worst case |
| `dropped` | fresh, minus one random active med — the drug under discussion may be the missing one |
| `empty` | no catalog — the floor |

`fresh` and `empty` bracket the result; the three in between are what a deployed
system actually sees. **Reporting only `fresh` overstates the method and a
reviewer will say so.** This is a simulation and the paper must state that its
purpose is to make the staleness curve measurable at all.

---

## 8. Phase E — the second architecture (steps E1–E3)

Scheduled for January, for the Interspeech submission rather than the class
report. That ordering is right: the class project is complete without it.

**The biggest hidden risk in this project is that it needs three training
stacks** — HuggingFace (Whisper), NeMo (Parakeet), and k2/icefall or sherpa-onnx
(Zipformer). Three frameworks, three manifest formats, three sets of dependency
pins that conflict. Separate conda environments, non-negotiable.

### E1 · Parakeet v2, not v3

Your proposal currently says v3. Change it. Two independent reasons:

1. Faulkenberry benchmarks `parakeet-tdt-0.6b-v2`, so **v2 is what reproduces
   his baseline.**
2. v3 spreads the same 600M parameters across 25 European languages. For an
   English-only clinical task that is capacity spent on nothing you need.

Parakeet is a FastConformer encoder with a TDT (Token-and-Duration Transducer)
decoder — it predicts a token *and* how many frames it spans, letting it skip
frames at inference. Being a transducer rather than an attention
encoder–decoder changes where the injection goes: the natural place is the
**encoder output feeding the joiner**, so the same `CatalogCrossAttention` works
with a different `query_dim`.

### E3 · The hotword baseline, and what it reveals

```python
b3_hotword_command("models/zipformer", "a.wav", "hw.txt", hotwords_score=2.0)
# sherpa-onnx --encoder=... --decoder=... --joiner=... --tokens=...
#   --decoding-method=modified_beam_search --modeling-unit=bpe
#   --hotwords-file=hw.txt --hotwords-score=2.0 a.wav
```

Every constraint is from the official sherpa-onnx documentation:

- **Transducer models only.** *"Only transducer models support hotwords in
  sherpa-onnx."* Whisper is an attention encoder–decoder, so **B3 cannot run on
  the Whisper arm at all.** That is a finding to state plainly, not a gap to
  apologise for: the strongest non-learned competitor is architecturally
  unavailable to the model you would actually ship on an iPhone.
- **`--decoding-method=modified_beam_search` is required.** The default
  `greedy_search` does not support hotwords and will run happily while ignoring
  every one of them.
- **`--bpe-vocab` needs `bpe.vocab`, not `bpe.model`.** sherpa-onnx uses its own
  sentencepiece encoder. If your model directory only has `bpe.model`, generate
  the vocab with the repo's `script/export_bpe_vocab.py`.
- **The score is applied per matched token.** A long drug name accumulates more
  boost than a short one, so raw hotword scores are not comparable across terms
  of different length. Normalize by token count before plotting a catalog-size
  ablation, or part of the trend you show is a name-length artifact.

---

## 9. Phase F — experiments, figures, report (steps F1–F4)

### The pipeline

Decoding and scoring are separate on purpose: decoding needs a GPU and takes
hours, scoring is instant and you will do it twenty times while arguing with the
metrics.

```bash
make decode      # all four arms on test, hypotheses to results/*.jsonl
make score       # metrics, CIs, paired deltas, confusion table
make figures     # the six figures
```

**Always decode B1 on the same split in the same run.** The paired bootstrap
needs matched uids, and the over-correction rate is only interpretable against
the unbiased hypothesis from the same weights.

### The baseline ladder

| Arm | What it is | Why it is in the table |
|---|---|---|
| **B1** | unbiased Stage-1 model | the floor |
| **B2** | Whisper `prompt_ids` conditioning | free, and the thing a reviewer will ask why you did not just do |
| **B3** | sherpa-onnx hotwords | strongest non-learned competitor; transducer arm only |
| **B4** | fuzzy post-hoc correction | the "just fix it afterwards" approach |

**B2 — an API correction worth knowing.** `initial_prompt` is the
`openai-whisper` / `whisper.cpp` parameter. In HuggingFace Transformers the
equivalent is `prompt_ids`, built with `processor.get_prompt_ids(text)`. Design
the experiment around `initial_prompt` and run it through Transformers and the
kwarg is accepted and ignored — you get the unbiased output and conclude that
prompting does not work. Also: Whisper's prompt window is 224 tokens, shared
with the generated text, so a 100-entry drug list will not fit. Cap the entries
and state the cap, or B2 looks weaker than it is for a reason unrelated to
prompting.

**B4 — and a bug that would have been a clinical error.** Fuzzy post-correction
is cheap and often works. The first implementation compared every 1–3 token span
against every catalog entry, and:

```
"take metroprolol 50 mg"
   span "metroprolol 50"  vs  "metoprolol"  scores above threshold
   → consumes both tokens → emits "metoprolol"
   THE DOSE IS GONE. Not wrong — gone, silently.
```

The fix is to match word counts: a one-word entry can only replace a one-word
span. It is now a regression test. Note that B4 has *no way to abstain* — given
a catalog it always prefers a catalog entry above the threshold, which is why
its over-correction rate is the interesting column.

### The six figures

All six render from placeholder numbers right now, so you can check layout
before results exist:

```bash
make figures-demo
```

| Figure | Question it answers |
|---|---|
| `fig1_error_rates` | Which arm wins, and on which category? |
| `fig2_lambda_sweep` | What does λ trade away? |
| `fig3_catalog_size` | Does it survive a realistic catalog size? |
| `fig4_staleness` | Does it survive a realistic *record*? |
| `fig5_attention` | Is it attending to the right entry, or just averaging? |
| `fig6_training` | Did Stage 2 train, and did the sentinel behave? |

Two rules the plotting code enforces, both worth knowing for every chart you
ever make:

- **One axis per chart. Never a dual y-axis.** `fig6` shows ASR loss, bias loss
  and sentinel attention as three stacked panels sharing x, not one chart with
  three scales. Twinned axes let you slide the apparent crossover anywhere by
  choosing the scales, which turns a figure into an argument rather than
  evidence.
- **Every bar carries its value as text.** Two of the four series colours sit
  below 3:1 contrast on white, and the figure has to survive a greyscale
  printout. The four-colour palette is validated: worst adjacent pair separates
  by ΔE 9.1 under protanopia and 22.9 under normal vision. A **fifth** arm does
  not get a fifth generated hue — fold it into the table or use small multiples.

Every figure also writes a `.csv` of its own numbers beside the `.pdf`. Do this
always: a figure a reader cannot get numbers out of is one they must take on
trust, and you will want the CSV yourself when a reviewer asks for one value six
weeks from now.

### Read the confusion table before you plot anything

```python
error_table(scored, top=25)
# [('metoprolol', 'metolazone', 14), ('<ins>', 'uh', 11), ...]
```

Every surprising result in this project will be explained by this table. Run it
on the Stage-1 baseline before you build the adapter.

### F4 · What to write

The report writes itself if you have been honest throughout. The structure that
matches the rubric:

1. **Problem and significance** — the WER-vs-clinical-safety argument, with the
   `100 mg` / `10 mg` example. One paragraph.
2. **Approach** — the three ideas from §1. The sentinel is the one a reader will
   remember; lead with it.
3. **Experiments** — the baseline ladder, the λ sweep, the ablations.
4. **Results** — fig1 and fig2, the paired deltas with CIs, the confusion table.
5. **What did not work** — write this section. Include `p_negative=0`, the
   max-pooled sentinel, anything that surprised you. It is the most credible
   part of any report and it costs you nothing.
6. **Limitations** — simulated records; a 173-entry seed lexicon; PriMock57 is
   UK English and 8h38m is small; the Ellis judge-set overlap; no on-device
   latency measurement yet.

Two honesty rules that will do more for the grade than another experiment:

- **Never report a medication error rate without the over-correction rate next
  to it.**
- **If the CIs overlap, say so in the caption** instead of claiming the
  difference.

---

## 10. Failure modes — the index

When something is wrong, find the symptom here first.

| Symptom | Almost certainly |
|---|---|
| Loss plateaus ~2–3, output plausible but shifted | BOS token not stripped in the collator |
| Loss fine, output degrades over training | labels padded with pad id instead of `-100` |
| Val loss beautiful, test terrible | utterance-level split instead of encounter-level |
| LoRA "doesn't work" | learning rate 1e-5 instead of 1e-3 |
| Wall of deletions on long files | utterance exceeds Whisper's 30 s window |
| Audio files load as garbage | PriMock57 cloned without git-lfs — pointer files |
| `NaN` immediately in Stage 2 | all-masked catalog row (no sentinel), or fp16 on V100 |
| Step-0 val ASR ≠ Stage-1 baseline | backbone not frozen, or wrong checkpoint |
| `sentinel` ~1.0 and never moves | λ too small — the adapter stays the no-op it started as |
| `sentinel` ~0.0 | λ too large or `p_negative` too small; check over-correction |
| Medication ER great, over-correction awful | `p_negative=0`, or λ too high |
| Adapter helps on oracle catalogs, nothing on simulated | distractors were random, not confusable |
| Over-correction rate is `NaN` | no negative utterances in the test set |
| Prompting baseline does literally nothing | used `initial_prompt` instead of `prompt_ids` |
| Hotwords ignored silently | `greedy_search` instead of `modified_beam_search` |
| Blood pressures come out as two-digit numbers | number normalizer parsing "one twenty" additively |
| PACE job dies at exactly the wall time | `--time` too short and no checkpoint saved |
| PACE job dies writing a checkpoint | home quota — put `HF_HOME` and checkpoints on scratch |
| Results change between two "identical" runs | `hash()` instead of a stable hash in the split, or an unseeded catalog sampler |

---

## 11. The honest state of this code

Worth knowing precisely, because it determines where to spend your first day.

**Tested and passing (95 tests, ~1.5 s, no GPU):**
normalization and the number parser · all five category metrics · alignment ·
bootstrap and paired bootstrap · TextGrid parsing (long and short form) · FHIR
parsing and `as_of` filtering · staleness variants · catalog construction,
confusables and targets · the `p_negative` sampler · the B4 baseline.

**Verified numerically through a NumPy mirror, not executed in torch:**
the cross-attention algebra — shape contract, masking before softmax, zero-init
no-op, row normalization, the all-masked NaN hazard, max- vs min-pooling, and
the frame mask. See `tests/test_adapter_math_numpy.py`, whose own docstring says
exactly what it does and does not buy you.

**Written, reviewed by hand, never run:**
`bias_encoder.py`, `cross_attention.py`, `biased_whisper.py`, `losses.py`, both
training scripts, `decode.py`, `transcribe.py`. torch could not be installed in
the environment these were written in. `tests/test_adapter_torch.py` is written
and waiting; it skips itself without torch, so a green local run proves nothing
about it. **Run it on PACE first (§6.0).**

**Verified against the live sources on 2026-11-04:**
the PriMock57 repository layout, LFS requirement, format, duration and licence;
the Fareez figshare article id, file name, size, md5, download URL and licence.

**Not verified:** the internal directory layout of Fareez's `Data.zip` — the
archive was not downloaded. `segment_fareez` pairs audio to transcripts by
filename stem and warns if it finds nothing. Check it against the real extract.

---

## 12. File map

```
suno-asr/
├── BOOKLET.md                     this document
├── Makefile                       make help
├── environment.yml                conda env (Phases A–D, F)
├── data/lexicons/drugs_seed.txt   173-entry seed lexicon
├── examples/                      a FHIR bundle and a flat record to test with
├── configs/stage2_default.yaml    the reference Stage-2 configuration
├── scripts/
│   ├── pace_interactive.sh        salloc — do this first
│   ├── pace_stage1.sbatch         sbatch scripts/pace_stage1.sbatch lora
│   └── pace_stage2.sbatch         job array: the λ sweep
├── src/sunoasr/
│   ├── normalize.py               two-level normalization  ← A12
│   ├── metrics.py                 five category ERs, over-correction, bootstrap ← A7–A9
│   ├── data/
│   │   ├── download.py            PriMock57 (LFS) + Fareez (figshare API)  ← A5
│   │   ├── textgrid.py            Praat TextGrid parser
│   │   ├── segment.py             manifest + audit  ← A6, A11
│   │   ├── splits.py              encounter-level splits  ← A13
│   │   └── dataset.py             Whisper features + labels + catalog
│   ├── catalog/
│   │   ├── lexicon.py             gazetteer, longest-match  ← A16
│   │   ├── fhir.py                EHR → catalog, staleness  ← §7
│   │   ├── build.py               oracle catalogs, confusables  ← A15
│   │   └── sampler.py             p_negative  ← D2
│   ├── models/
│   │   ├── bias_encoder.py        chars + phonemes + sentinel  ← D1
│   │   ├── cross_attention.py     zero-init injection  ← D1
│   │   ├── biased_whisper.py      the wrapper  ← D3
│   │   └── losses.py              L_ASR + λ·L_bias  ← D2, D4
│   ├── train/
│   │   ├── collate.py             BOS, -100, frame mask
│   │   ├── stage1_finetune.py     full / lora / decoder_only  ← C1–C3
│   │   └── stage2_adapter.py      frozen backbone + λ sweep  ← D3
│   ├── infer/
│   │   ├── transcribe.py          record → catalog → transcript  ← §7
│   │   └── baselines.py           B1–B4  ← B1, E3, F
│   └── eval/
│       ├── decode.py              run an arm, write hypotheses
│       ├── score.py               the results table  ← F
│       ├── style.py               validated palette
│       └── figures.py             the six figures  ← F3
└── tests/                         95 passing + the torch file to run on PACE
```

### Commands cheat sheet

```bash
make test                 # 95 tests, no GPU
make data                 # download both corpora
make audit                # corpus statistics
make manifest splits      # Phase A output
make stage1               # Stage 1 (LoRA)
make stage2               # Stage 2 at λ=0.3
make decode score         # Phase F
make figures-demo         # six figures with placeholder numbers

sbatch scripts/pace_stage1.sbatch lora
sbatch scripts/pace_stage2.sbatch        # job array over λ
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqTRES
```

### Three corrections to carry back into the proposal

1. **Parakeet v3 → v2.** Matches Faulkenberry's benchmark; v3 spends capacity on
   24 languages you do not need.
2. **Cite Apple's `contextualStrings` documentation, not just the forum thread.**
   The 100-phrase cap and the `DictationTranscriber` scoping are official, and
   Apple's own sentence about domain-specific terminology being mispronounced is
   the best available motivation for the pronunciation channel — sourced from the
   vendor.
3. **Whisper prompting is `prompt_ids`, not `initial_prompt`,** in HuggingFace
   Transformers. Do not design the B2 baseline around the wrong API.

---

*Companion repository: `suno-asr`. Run `make test` before anything else, and*
*`pytest tests/test_adapter_torch.py` on PACE before you train.*
