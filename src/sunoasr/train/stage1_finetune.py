"""Stage 1: domain fine-tuning. No biasing here -- that is Stage 2.

Why two stages at all
---------------------
If you fine-tune the backbone and add the adapter at the same time, you cannot
say which one produced the improvement. Stage 1 adapts Whisper to clinical
speech; Stage 2 freezes that result and trains ONLY the adapter. Any change
Stage 2 produces is then attributable to patient conditioning, which is the
claim the paper makes. This separation is the experimental design, not a
convenience.

Three variants, which is also your rubric's "significant training" requirement
-----------------------------------------------------------------------------
    full          every parameter. Strongest fit, most overfitting risk, and
                  ~244M params of optimizer state (about 3 GB in fp32 Adam).
    lora          rank-16 adapters on the attention projections. ~1% of the
                  parameters trainable, fits comfortably on one V100, and the
                  low-rank constraint is itself a regularizer. Foldable into
                  the base weights at inference, so it costs nothing on device.
    decoder_only  freeze the audio encoder, train the text decoder. Tests
                  whether clinical gains are a LANGUAGE problem (drug names
                  and dosage phrasing the decoder has never seen) or an
                  ACOUSTIC one. Cheap and genuinely informative.

Report all three. The comparison is a result, not overhead: if decoder_only
matches full, the problem is lexical and that reframes the whole paper.

Usage
-----
    python -m sunoasr.train.stage1_finetune \\
        --manifest data/processed/manifest.jsonl \\
        --splits data/processed/splits.json \\
        --variant lora --epochs 5 --out checkpoints/stage1_lora
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..catalog.lexicon import DrugMatcher, default_lexicon
from ..data.dataset import ClinicalASRDataset, load_split
from .collate import Collator

VARIANTS = ("full", "lora", "decoder_only")


def build_model(name: str, variant: str, *, lora_r: int = 16,
                lora_alpha: int = 32, lora_dropout: float = 0.05):
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(name)
    # Whisper's generation config carries forced decoder ids that conflict with
    # training; clearing them avoids a mid-run warning storm and a subtly wrong
    # generate() later.
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    if variant == "full":
        pass
    elif variant == "decoder_only":
        for p in model.model.encoder.parameters():
            p.requires_grad = False
    elif variant == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            bias="none",
            # Whisper's attention projections. k_proj has no bias in Whisper,
            # which peft handles; including it matters because key projections
            # are where rare-word discrimination lives.
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"])
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    else:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return model


def count_params(model) -> dict[str, int]:
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return {"trainable": tr, "total": tot, "percent": round(100 * tr / max(tot, 1), 3)}


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            out = model(input_features=batch.input_features, labels=batch.labels)
        # Weight by the number of supervised tokens, not by batch count: a
        # batch of short utterances is not worth as much as a batch of long
        # ones and averaging per batch silently reweights the validation set.
        ntok = int((batch.labels != -100).sum())
        total += float(out.loss) * ntok
        n += ntok
    model.train()
    return total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--variant", choices=VARIANTS, default="lora")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 1e-5 full, 1e-3 lora, 1e-5 decoder_only")
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", help="V100 and older")
    ap.add_argument("--bf16", action="store_true", help="A100/H100; prefer this")
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--lora-alpha", type=int, default=None,
                    help="LoRA alpha (default 2 x rank)")
    ap.add_argument("--corpus-weight", nargs=2, action="append", default=[],
                    metavar=("CORPUS", "W"),
                    help="sample this corpus's TRAIN clips W times as often "
                         "(repeatable; default 1). E.g. --corpus-weight syn_med 0.5")
    ap.add_argument("--limit-train", type=int, default=None, help="smoke test")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    # LoRA needs a much larger LR than full fine-tuning: the adapters start at
    # zero and 1e-5 will barely move them, which looks like "LoRA doesn't work".
    lr = a.lr if a.lr is not None else {"full": 1e-5, "lora": 1e-3,
                                        "decoder_only": 1e-5}[a.variant]

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained(a.model)
    model = build_model(a.model, a.variant, lora_r=a.lora_r,
                        lora_alpha=a.lora_alpha or 2 * a.lora_r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    amp_dtype = torch.bfloat16 if a.bf16 else (torch.float16 if a.fp16 else None)

    phrases = DrugMatcher(default_lexicon()).phrases()
    train_utts = load_split(a.manifest, a.splits, "train")
    val_utts = load_split(a.manifest, a.splits, "val")
    if a.limit_train:
        train_utts = train_utts[:a.limit_train]

    ds_tr = ClinicalASRDataset(train_utts, processor, sampler=None,
                               drug_phrases=phrases)
    ds_va = ClinicalASRDataset(val_utts, processor, sampler=None,
                               drug_phrases=phrases)
    base = model.base_model.model if a.variant == "lora" else model
    collate = Collator(decoder_start_token_id=base.config.decoder_start_token_id)

    cw = {c: float(w) for c, w in a.corpus_weight}
    unknown = set(cw) - {u.corpus for u in train_utts}
    if unknown:
        raise SystemExit(f"--corpus-weight for corpora not in train: {sorted(unknown)}")
    wsampler = None
    if cw:
        weights = [cw.get(u.corpus, 1.0) for u in train_utts]
        wsampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                         replacement=True,
                                         generator=torch.Generator().manual_seed(a.seed))
    hours = {}
    for u in train_utts:
        hours[u.corpus] = hours.get(u.corpus, 0.0) + u.duration / 3600
    dl_tr = DataLoader(ds_tr, batch_size=a.batch_size,
                       shuffle=wsampler is None, sampler=wsampler,
                       num_workers=a.num_workers, collate_fn=collate,
                       pin_memory=device.type == "cuda", drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=a.batch_size, shuffle=False,
                       num_workers=a.num_workers, collate_fn=collate)

    steps_per_epoch = max(1, len(dl_tr) // a.grad_accum)
    total_steps = steps_per_epoch * a.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps,
        pct_start=a.warmup_frac, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=a.fp16)

    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "variant": a.variant, "lr": lr, "epochs": a.epochs,
            "batch_size": a.batch_size, "grad_accum": a.grad_accum,
            "seed": a.seed, "params": count_params(model),
            "n_train": len(ds_tr), "n_val": len(ds_va),
            "train_encounters": len({u.encounter_id for u in train_utts}),
            "train_hours_by_corpus": {k: round(v, 2) for k, v in sorted(hours.items())},
            "corpus_weights": cw, "lora_r": a.lora_r,
            "lora_alpha": a.lora_alpha or 2 * a.lora_r,
            "manifest": str(a.manifest), "splits": str(a.splits)}
    (a.out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    log_path = a.out / "train_log.jsonl"
    log_path.write_text("")          # a re-run into the same dir starts a fresh log
    best = math.inf
    step = 0
    model.train()
    for epoch in range(a.epochs):
        ds_tr.set_epoch(epoch)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl_tr):
            batch = batch.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                out = model(input_features=batch.input_features,
                            labels=batch.labels)
                loss = out.loss / a.grad_accum
            scaler.scale(loss).backward() if a.fp16 else loss.backward()

            if (i + 1) % a.grad_accum == 0:
                if a.fp16:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                if a.fp16:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                if step < total_steps - 1:
                    sched.step()
                step += 1
                if step % 25 == 0:
                    rec = {"epoch": epoch, "step": step,
                           "loss": round(float(out.loss), 4),
                           "lr": sched.get_last_lr()[0]}
                    print(rec, flush=True)
                    with open(log_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")

        val = evaluate(model, dl_va, device, amp_dtype)
        rec = {"epoch": epoch, "val_loss": round(val, 4),
               "minutes": round((time.time() - t0) / 60, 1)}
        print(rec, flush=True)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

        # Keep the best by VALIDATION loss, not the last epoch. On a few
        # hundred encounters Whisper-small starts overfitting within 2-3
        # epochs, and the last checkpoint is routinely worse than epoch 2.
        if val < best:
            best = val
            model.save_pretrained(a.out / "best")
            processor.save_pretrained(a.out / "best")
            (a.out / "best" / "metrics.json").write_text(
                json.dumps({"epoch": epoch, "val_loss": val}, indent=2))
            print(f"  saved new best (val_loss={val:.4f})", flush=True)

    print(f"\ndone. best val_loss={best:.4f} -> {a.out/'best'}")
    print("For LoRA, `best` holds adapter weights only; load the base model "
          "and apply them with peft.PeftModel.from_pretrained, or call "
          "merge_and_unload() to fold them in before Stage 2.")


if __name__ == "__main__":
    main()
