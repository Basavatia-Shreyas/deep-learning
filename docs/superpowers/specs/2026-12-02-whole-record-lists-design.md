# Whole-record lists: medications + conditions + procedures + tests

**Status:** implemented (notebook `04_stage2_terms.ipynb`), not yet run on the cluster.

## Intent
The goal is a local model that transcribes a person's doctor's visit accurately. The bet is that
the terms in that person's medical record come up in the visit, so feeding the record in at
transcription time is worth it. The drug-only adapter (notebook 03) tests this for medications.
This experiment tests it for the whole record, the way MyChart, Apple Health or a typed list
presents it.

## Goals
- The list holds what a record holds: medications, conditions/diagnoses, procedures, tests, and
  other names for the same concept (brand ↔ generic, lay ↔ clinical).
- A holistic **medical term error rate**, and a per-category one, that every arm can be scored on,
  including the drug-only adapter and the baselines.
- Nothing in notebook 03's runs or results changes.

## Non-goals and anti-goals
- Not replacing the drug-only result. It stays the main experiment.
- Symptoms, anatomy and devices are **scored but not listed** by default. Records rarely list them,
  and they are everyday words that Whisper already gets right. Listing them is an ablation
  (`LIST_CATS += ["symptom"]`).
- It must not "improve" term error by forcing list entries into the output. Over-correction is
  reported next to every error rate.

## Decisions
| Question | Decision | Why |
|---|---|---|
| Where non-drug terms come from | scispaCy + UMLS tags from notebook 01, filtered by linker score ≥ 0.85, ≥ 2 tags, and **tag precision ≥ 0.5** (tagged in at least half of the string's occurrences) | RxNorm is drugs only. The precision filter removes strings that are only sometimes medical ("cold"), which matters because every consumer matches plain strings |
| Vocabulary scope | All splits by default (`allowed_uids` restricts it) | Test terms must be scorable. This is a vocabulary, not labels, and is stated in the write-up |
| Alias groups | RxNorm brand map (`rx:<ingredients>`), UMLS CUI (`cui:<CUI>`) | Free, and already in the data |
| Distractors | Same-category lookalikes, then category-weighted random filler | A list should look like a record, not 90% drugs |
| Negatives | Each spoken term is dropped independently with probability `p_negative` | Several record terms per clip are common, so partial negatives are realistic. For one term it matches the drug-only behaviour |
| Simulated record | Dated entries per category with active and inactive statuses. A spoken concept is recorded under a random alias | Lets `staleness_variant` work unchanged, and makes alias expansion measurable (`fresh_noalias`) |
| Scoring | New `sunoasr.eval.score_terms`. `eval.score` stays the source of WER and RxNorm medication error | Keeps the main table identical. The term scorer works on any hypothesis file |
| Isolation | New flags (`--lexicon`, `--catalog-categories`, `--no-aliases`) that are off by default. New folders `stage2terms_*`, `results/.../stage2terms_*`. Job names `terms_*`. New lexicon file `data/lexicons/terms_v1.tsv` | Notebook 03 never passes the flags, so its code paths are byte-for-byte the old ones |

## Approaches considered
1. **One combined lexicon through the existing pipeline (chosen).** The lexicon gains `category`
   and `group` columns, and the matcher, index and sampler interfaces are reused. This is the
   smallest change, with no model changes, because the bias encoder already reads any string.
2. Contextual NER labels (scispaCy spans) as training targets instead of string matching. This
   is more precise, but it needs tags at decode and score time and for every new transcript, and
   string matching is what a deployed system does with a record anyway.
3. Separate adapters or attention heads per category. More parameters and more to explain, and
   nothing suggests one shared list attention can't handle categories.

## Left open
- Whether the headroom on conditions (notebook 04 §2.2) is large enough to matter.
- The `TERM_TARGET_SHARE` value (0.4) and the category weights for filler are first guesses.
