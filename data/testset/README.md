# Test and dev sets

Real speech only. Rebuild with `python -m sunoasr.data.testsets build`, then
`python -m sunoasr.catalog.testset_records`.

| File | What it is |
|---|---|
| `exclusion_list.tsv` | `source<TAB>conversation_id` for every test and dev conversation, using each source's own ids. Training must drop these and any near-duplicate text. |
| `transcripts/<split>/<source>/<encounter_id>.jsonl` | Full text, one `{"speaker", "text"}` turn per line. |
| `terms.txt` | Every medical term in the test set, one per line, with every other name we have for it (brand, generic, lay). |
| `terms.tsv` | The same terms with category, concept id and mentions per source. |
| `conversations.tsv` | Source, accent, roles, speaker ids, length and licence per conversation. |
| `fareez_test_split.tsv` | Fareez test ids, and whether their actors also appear in train. |
| `speakers.json` | Voice clusters behind `speaker_id` where the source does not name speakers. |
| `records/<version>/<encounter_id>.json` | Patient record per visit: fresh, missing, stale, wrong_patient, messy. |
| `eda/` | Share of utterances naming an RxNorm drug, per source (`python -m sunoasr.eda.testset_coverage`). |
| `records/provenance.jsonl` | Which record entries are spoken. Scoring only: never show it to a model. |

The utterance manifest is `data/processed/manifest_testset.jsonl` (same fields as `manifest.jsonl`
plus `accent` and `speaker_id`), with `data/processed/splits_testset.json`; `val` is the dev set.

## Things to know

- `speaker_id` comes from the source for Eka. For Fareez, AfriSpeech-Dialog and PriMock57 clinicians
  it is a voice cluster, which can merge two similar voices but is set to avoid splitting one person.
- Fareez actors recur in train. `fareez_test_split.tsv` compares each test voice with a sample of 24
  of the 190 train interviews: `yes` is similarity >= 0.95, `likely` >= 0.93; no doctor/patient pair
  from the same visit (known different people) reached 0.93. `not_found` only means not in that
  sample. So use Fareez train text, not its audio, and take no Fareez interview as dev.
- `speakers.json` is an input to the build (voice embeddings from `microsoft/wavlm-base-plus-sv`):
  `id` is the speaker, `group` is a looser cluster used to keep similar voices on one side.
- Dev omits Eka clips whose sentence is also read in test; they stay on the exclusion list.
- The `missing` record equals `fresh` when the fresh record holds nothing spoken. Compare those two
  only on visits whose `spoken_in_record` in `provenance.jsonl` is not empty.
- Fareez speakers are Canadian, labelled `other`. The US set is Kazi et al.
- Eka is mostly read speech (`read_speech`, `isolated_terms` flags); only the clips flagged
  `conversation` are visits, and only those have records.
- Records are synthetic and rule based: visit date 2024-06-01, every entry dated earlier.
- AfriSpeech-Dialog is CC BY-NC-SA 4.0: non-commercial, share alike. PriMock57 is CC BY 4.0: cite it.
- Kazi et al. (the US set): 898 selected clips from 71 sessions, not whole conversations. All were
  drafted by Deepgram Nova-3; 352 were then approved by a person using the flashcards and 546 only
  against the source script and Google's text (flag `not_heard`). About half of the first 333
  flashcard answers came faster than the clip could play at 3x speed. Do not score Deepgram on this
  set. Accent is set to US but the source does not document it (flag `accent_unverified`). The
  speakers are eight students acting; `speaker_id` finds 11 voices, so a few people have two ids.
- Kazi patient facts in the records were read off the sessions by hand (`KAZI_FACTS`), because
  patients often describe someone else's illness.

## Checking the Kazi transcripts

`kazi_to_check/` holds Deepgram Nova-3 drafts. They are not ground truth: scoring against them would
reward models that make Deepgram's mistakes. Only clips a person has verified enter the test set.

1. `python3 src/sunoasr/data/kazi_cards.py` opens flashcards at http://localhost:8790. Every answer
   is saved straight away to the session sheets; `_log.jsonl` keeps the text before and after.
2. `python -m sunoasr.data.kazi status` shows progress.
3. Run the two build commands at the top.

In the sheets, `y` was checked by ear. `c` was corrected or confirmed by an AI from the source script,
Google's text and context, without hearing it; those clips carry the flag `not_heard` in the manifest,
so drop them for a strictly human-checked set. `_log.jsonl` marks these edits `"by": "ai"`.

489 of the `c` clips were approved by a rule: every medical term also appears at that spot in the
script or in Google's text, no content word is contradicted by both, no unsupported word has Deepgram
confidence under 0.75, at least 85% of words are supported, and no word looks misspelled. On 165 clips
a person had played for long enough to hear, 146 pass the rule and 1 of those needed a fix (not a
medical term). That is agreement with one listener, not proof of accuracy.

`python -m sunoasr.data.kazi focus` puts doubtful words first, from every row of all 71 sessions:
misspelled or misheard drug names and garbled words. It compares the draft with
the source scripts and Google's text. A drug misheard as ordinary words that neither of those shows
will still be missed.

Cards cover the clips with a medical term (or where the recognisers disagree about one), then 100
random other clips. Say in the paper that the Kazi set is limited to these clips: a term that both
Deepgram and Google misheard is not in it, which slightly favours such systems. The 100 random clips
estimate how often that happens. In `transcripts/`, Kazi turns carry `verified`; the rest are drafts.
