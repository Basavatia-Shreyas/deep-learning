"""Inference with a real patient record. This is the product path.

    record (FHIR or flat JSON)
        -> PatientRecord                     catalog.fhir
        -> catalog: list[str]                record.to_catalog(as_of=visit_date)
        -> embeddings + sentinel             models.bias_encoder
        -> added to encoder hidden states     models.cross_attention
        -> transcript                         whisper.generate

The one thing to get right in production
----------------------------------------
Pass `as_of=<the visit's date>`. Not today. A record fetched during a visit
already contains the prescriptions written AT that visit, so a catalog built
without `as_of` contains the answer to the question you are asking. In an
experiment that is leakage and the result is void; in production it is a
subtler problem -- the system looks superb on retrospective data and worse the
day it goes live, which is the hardest kind of regression to diagnose.

PHI
---
Nothing here logs catalog contents. `--debug-catalog` prints them and exists
for development on synthetic records only; it writes a patient's medication
list to stdout, which on real data is a disclosure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Sequence

import torch

from ..catalog.fhir import PatientRecord, load_record
from ..data.dataset import SR, load_segment
from ..models.biased_whisper import BiasedWhisper


def build_model(stage1: str, adapter: str | None, base_model: str,
                device: torch.device):
    from transformers import WhisperProcessor

    from ..train.stage2_adapter import load_stage1

    processor = WhisperProcessor.from_pretrained(base_model)
    base = load_stage1(stage1, base_model)

    if adapter is None:
        model = BiasedWhisper(base)            # zero-init: an exact no-op
        print("no adapter supplied: this is the UNBIASED baseline")
    else:
        sd = torch.load(adapter, map_location="cpu")
        cfg = sd.get("config", {})
        model = BiasedWhisper(base, d_bias=cfg.get("d_bias", 256),
                              n_heads=cfg.get("n_heads", 4),
                              use_phonemes=cfg.get("use_phonemes", True),
                              inject_layer=cfg.get("inject_layer"))
        model.load_adapter_state_dict(sd)
        print(f"loaded adapter from {adapter}")

    model.freeze_base().eval().to(device)
    return model, processor


def catalog_from_record(record: PatientRecord, *, visit_date: dt.date | None,
                        max_entries: int = 100,
                        include_conditions: bool = False) -> list[str]:
    return record.to_catalog(active_only=True, include_allergies=True,
                             include_conditions=include_conditions,
                             as_of=visit_date, max_entries=max_entries)


@torch.no_grad()
def transcribe(model: BiasedWhisper, processor, audio_paths: Sequence[str],
               catalog: Sequence[str], *, device: torch.device,
               language: str = "en", num_beams: int = 1,
               max_new_tokens: int = 200,
               return_attention: bool = False) -> list[dict]:
    out = []
    for path in audio_paths:
        audio = load_segment(path, 0.0, -1.0)
        feats = processor.feature_extractor(
            audio, sampling_rate=SR, return_tensors="pt").input_features.to(device)

        ids = model.generate(feats, catalogs=[list(catalog)],
                             language=language, task="transcribe",
                             num_beams=num_beams, max_new_tokens=max_new_tokens)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

        rec: dict = {"audio": str(path), "text": text,
                     "catalog_size": len(catalog)}
        if model.last_attn is not None:
            attn = model.last_attn[0]                     # (T, K)
            n_frames = min(int(audio.shape[0] / SR * 50) + 1, attn.shape[0])
            live = attn[:n_frames]
            rec["sentinel_mean"] = round(float(live[:, 0].mean()), 4)
            # Per-entry peak attention: a readable "which catalog entry did the
            # model think it heard, and where". This is the figure for the paper
            # and the debugging tool for everything else.
            peaks = live[:, 1:].max(dim=0).values if live.shape[1] > 1 else None
            if peaks is not None and len(catalog):
                top = torch.topk(peaks, k=min(5, peaks.numel()))
                rec["top_matches"] = [
                    {"entry": catalog[i], "peak_attention": round(float(v), 4)}
                    for v, i in zip(top.values.tolist(), top.indices.tolist())]
            if return_attention:
                rec["attention"] = live.cpu().tolist()
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", nargs="+", required=True)
    ap.add_argument("--record", type=Path, default=None,
                    help="FHIR Bundle or flat JSON patient record")
    ap.add_argument("--catalog", nargs="*", default=None,
                    help="explicit catalog, instead of --record")
    ap.add_argument("--visit-date", default=None,
                    help="YYYY-MM-DD. Meds authored after this are dropped. "
                         "ALWAYS set this for a retrospective evaluation.")
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-model", default="openai/whisper-small")
    ap.add_argument("--max-entries", type=int, default=100)
    ap.add_argument("--include-conditions", action="store_true")
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--debug-catalog", action="store_true",
                    help="print the catalog. Synthetic records only -- this is "
                         "PHI on a real record.")
    a = ap.parse_args()

    if (a.record is None) == (a.catalog is None):
        ap.error("supply exactly one of --record or --catalog")

    visit = dt.date.fromisoformat(a.visit_date) if a.visit_date else None
    if a.record is not None:
        record = load_record(a.record)
        catalog = catalog_from_record(record, visit_date=visit,
                                      max_entries=a.max_entries,
                                      include_conditions=a.include_conditions)
        print(f"patient {record.patient_id}: {len(record.medications)} meds on "
              f"record, {len(record.active_medications())} active, "
              f"{len(catalog)} entries in the catalog")
        if visit is None:
            print("WARNING: no --visit-date. Any medication prescribed at the "
                  "encounter you are transcribing is in the catalog, which "
                  "leaks the answer. Set it.")
    else:
        catalog = list(a.catalog)

    if a.debug_catalog:
        print("catalog:", catalog)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = build_model(a.stage1, a.adapter, a.base_model, device)
    results = transcribe(model, processor, a.audio, catalog,
                         device=device, num_beams=a.num_beams)

    for r in results:
        print(f"\n--- {r['audio']}")
        print(r["text"])
        if "sentinel_mean" in r:
            print(f"    sentinel={r['sentinel_mean']}  "
                  f"top={r.get('top_matches', [])[:3]}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
