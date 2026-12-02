"""Run one system over one split and write hypotheses. GPU step.

Decoding and scoring are separate on purpose: decoding needs a GPU and takes
minutes to hours, scoring is instant and you will do it twenty times while you
argue with the metrics. Keeping the hypotheses on disk means you never re-decode
to answer a question about them.

Output: JSON Lines, one per utterance.

    {"uid": "...", "encounter_id": "...", "arm": "adapter",
     "hyp": "and you take metoprolol fifty milligrams",
     "catalog": ["metoprolol", "..."], "sentinel_mean": 0.41}

The arms
--------
    b1          unbiased Stage-1 model, no catalog
    b2          Whisper prompt_ids conditioning
    b4          b1 output, fuzzy post-corrected against the catalog
    adapter     the trained patient-conditioning adapter

Catalog sources
---------------
    --catalog-source oracle     drugs in the reference + distractors (ceiling)
    --catalog-source simulated  a synthetic record, then a staleness mode
                                (this is what E3 reports). One record per
                                encounter by default (--record-scope).
    --catalog-source none       empty catalog (the floor; equals b1)

ALWAYS decode b1 on the same split in the same run order. The paired bootstrap
needs matched uids, and the over-correction rate is only interpretable against
the unbiased hypothesis from the same weights.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import torch

from ..catalog.build import ConfusableIndex, CatalogSpec, oracle_catalog, simulated_record
from ..catalog.fhir import staleness_variant
from ..catalog.lexicon import DrugMatcher, default_lexicon
from ..data.dataset import SR, load_segment, load_split
from ..infer.baselines import b1_unbiased, b2_prompt, b4_fuzzy_postcorrect
from ..models.biased_whisper import BiasedWhisper

ARMS = ("b1", "b2", "b4", "adapter")


_RECORD_CACHE: dict[str, list[str]] = {}


def build_catalog(utt, args, matcher, index, rng_seed: int,
                  encounter_text: dict[str, str] | None = None) -> list[str]:
    if args.catalog_source == "none":
        return []
    if args.catalog_source == "oracle":
        cat, _ = oracle_catalog(
            utt.text,
            CatalogSpec(size=args.catalog_size,
                        include_truth=not args.absent_drug,
                        confusable_fraction=args.confusable_fraction,
                        seed=rng_seed),
            matcher=matcher, index=index)
        return cat
    # simulated record -> staleness mode
    import random
    import zlib
    enc_date = dt.date.fromisoformat(args.visit_date)
    if args.record_scope == "encounter":
        # One record per patient visit, built from every drug spoken anywhere in
        # the encounter, and the SAME catalog for every utterance in it -- which
        # is what a deployed system sees. Utterances that name no drug still get
        # the visit's drugs, so over-correction is measured where it happens.
        if utt.encounter_id not in _RECORD_CACHE:
            seed = args.seed * 10_000 + zlib.crc32(utt.encounter_id.encode())
            text = (encounter_text or {}).get(utt.encounter_id, utt.text)
            rec = simulated_record(text, encounter_date=enc_date, matcher=matcher,
                                   index=index, seed=seed, patient_id=utt.encounter_id)
            _RECORD_CACHE[utt.encounter_id] = staleness_variant(
                rec, mode=args.staleness, encounter_date=enc_date,
                rng=random.Random(seed), max_entries=args.catalog_size)
        return list(_RECORD_CACHE[utt.encounter_id])
    rec = simulated_record(utt.text, encounter_date=enc_date, matcher=matcher,
                           index=index, seed=rng_seed,
                           patient_id=utt.encounter_id)
    return staleness_variant(rec, mode=args.staleness, encounter_date=enc_date,
                             rng=random.Random(rng_seed),
                             max_entries=args.catalog_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--adapter", default=None, help="required for --arm adapter")
    ap.add_argument("--base-model", default="openai/whisper-small")
    ap.add_argument("--out", type=Path, required=True)
    # catalog
    ap.add_argument("--catalog-source", choices=["oracle", "simulated", "none"],
                    default="oracle")
    ap.add_argument("--catalog-size", type=int, default=20)
    ap.add_argument("--confusable-fraction", type=float, default=0.5)
    ap.add_argument("--lexicon", type=Path, default=None,
                    help="multi-category term lexicon (sunoasr.catalog.terms); "
                         "unset = the drug-only lists, unchanged")
    ap.add_argument("--catalog-categories", default=None,
                    help="with --lexicon: categories a list may contain")
    ap.add_argument("--no-aliases", action="store_true",
                    help="with --lexicon: no alias names in the lists")
    ap.add_argument("--absent-drug", action="store_true",
                    help="oracle source, truth removed: the absent-drug subset")
    ap.add_argument("--staleness", default="fresh",
                    choices=["fresh", "stale", "all_history", "dropped", "empty"])
    ap.add_argument("--visit-date", default="2024-06-01",
                    help="simulated source only; anchors the record's dates")
    ap.add_argument("--record-scope", choices=["encounter", "utterance"],
                    default="encounter",
                    help="simulated source only: one record per visit (realistic, "
                         "default) or per utterance (an easier, oracle-like setting)")
    # decoding
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--b4-threshold", type=float, default=0.82)
    ap.add_argument("--b2-max-entries", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    if a.arm == "adapter" and not a.adapter:
        ap.error("--arm adapter requires --adapter")

    from transformers import WhisperProcessor

    from ..train.stage2_adapter import load_stage1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = WhisperProcessor.from_pretrained(a.base_model)
    base = load_stage1(a.stage1, a.base_model)

    model = None
    if a.arm == "adapter":
        sd = torch.load(a.adapter, map_location="cpu")
        cfg = sd.get("config", {})
        model = BiasedWhisper(base, d_bias=cfg.get("d_bias", 256),
                              n_heads=cfg.get("n_heads", 4),
                              use_phonemes=cfg.get("use_phonemes", True),
                              inject_layer=cfg.get("inject_layer"))
        model.load_adapter_state_dict(sd)
        model.freeze_base().eval().to(device)
    else:
        base.eval().to(device)

    if a.lexicon is None:
        matcher = DrugMatcher(default_lexicon())
        index = ConfusableIndex(matcher.entries)
        make_catalog = build_catalog
    else:
        from ..catalog.lexicon import load_lexicon
        from ..catalog.term_catalog import TermIndex, build_term_catalog, parse_categories
        index = TermIndex(load_lexicon(a.lexicon), parse_categories(a.catalog_categories))
        matcher = index.matcher()
        make_catalog = build_term_catalog
    utts = load_split(a.manifest, a.splits, a.split)
    if a.limit:
        utts = utts[:a.limit]
    encounter_text: dict[str, str] = {}
    if a.catalog_source == "simulated" and a.record_scope == "encounter":
        # Built from the FULL split, before --limit, so a smoke test sees the
        # same records as the real run.
        for u in load_split(a.manifest, a.splits, a.split):
            encounter_text[u.encounter_id] = encounter_text.get(u.encounter_id, "") + " " + u.text
    print(f"decoding {len(utts)} utterances, arm={a.arm}, "
          f"catalog={a.catalog_source}/{a.staleness}, size={a.catalog_size}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Write to a .part file and rename only when every utterance is done: a
    # decode killed mid-way (session ended) must not leave a file that looks
    # finished, or the notebook skips it and the results table scores a subset.
    part = a.out.with_name(a.out.name + ".part")
    with open(part, "w", encoding="utf-8") as fh:
        for i, u in enumerate(utts):
            catalog = make_catalog(u, a, matcher, index, rng_seed=a.seed * 10_000 + i,
                                    encounter_text=encounter_text)
            rec: dict = {"uid": u.uid, "encounter_id": u.encounter_id,
                         "arm": a.arm, "catalog": catalog,
                         "catalog_size": len(catalog)}

            if a.arm == "b1":
                rec["hyp"] = b1_unbiased(base, processor, u.audio_path,
                                         start=u.start, end=u.end,
                                         device=device, num_beams=a.num_beams,
                                         max_new_tokens=a.max_new_tokens)
            elif a.arm == "b2":
                rec["hyp"] = b2_prompt(base, processor, u.audio_path, catalog,
                                       start=u.start, end=u.end,
                                       device=device, num_beams=a.num_beams,
                                       max_new_tokens=a.max_new_tokens,
                                       max_prompt_entries=a.b2_max_entries)
            elif a.arm == "b4":
                plain = b1_unbiased(base, processor, u.audio_path,
                                    start=u.start, end=u.end, device=device,
                                    num_beams=a.num_beams,
                                    max_new_tokens=a.max_new_tokens)
                hyp, subs = b4_fuzzy_postcorrect(plain, catalog,
                                                 threshold=a.b4_threshold)
                rec["hyp"] = hyp
                rec["b1_hyp"] = plain
                rec["substitutions"] = subs
            else:
                audio = load_segment(u.audio_path, u.start, u.end)
                feats = processor.feature_extractor(
                    audio, sampling_rate=SR,
                    return_tensors="pt").input_features.to(device)
                ids = model.generate(feats, catalogs=[catalog], language="en",
                                     task="transcribe", num_beams=a.num_beams,
                                     max_new_tokens=a.max_new_tokens)
                rec["hyp"] = processor.batch_decode(
                    ids, skip_special_tokens=True)[0].strip()
                if model.last_attn is not None:
                    n = min(int(len(audio) / SR * 50) + 1, model.last_attn.shape[1])
                    rec["sentinel_mean"] = round(
                        float(model.last_attn[0, :n, 0].mean()), 4)

            fh.write(json.dumps(rec) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(utts)}", flush=True)

    part.replace(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
