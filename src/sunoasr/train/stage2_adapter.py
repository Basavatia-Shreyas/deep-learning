"""Stage 2: train the patient-conditioning adapter on a FROZEN backbone.

What moves and what does not
----------------------------
Frozen: all of Whisper (Stage 1's output).
Trained: the bias encoder and the catalog cross-attention -- a few million
parameters.

That is what makes the result attributable. Whatever changes between the
Stage-1 baseline and this model is caused by patient conditioning, because
nothing else in the network moved. Assert it rather than trusting it:
`param_counts()["trainable"] == param_counts()["adapter_total"]`.

The two checks that catch almost every failure here
---------------------------------------------------
1. At step 0 the adapter is an exact no-op (zero-init output projection), so
   the validation ASR loss must EQUAL the Stage-1 baseline's. If it does not,
   the catalog is leaking through some other path, the backbone is not actually
   frozen, or the frame mask is wrong. Stop and find out which -- it will not
   fix itself.
2. Log `sentinel` every epoch. Stuck near 1.0 means the adapter has learned to
   ignore the catalog entirely (lambda too small, or the catalogs are so hard
   that abstaining is optimal). Stuck near 0.0 means it is forcing a match on
   every frame and the over-correction rate will be unusable.

The lambda sweep
----------------
`--lam` is the one hyperparameter that matters. Run the grid, and for each
value report BOTH the medication error rate and the over-correction rate. A
lambda that improves the former while wrecking the latter has not helped; it
has moved the failure somewhere the headline metric cannot see. Reporting the
pair is the honest version of this experiment and it is also the most
interesting figure in the paper.

Usage
-----
    for LAM in 0.1 0.3 1.0 3.0; do
      python -m sunoasr.train.stage2_adapter \\
        --manifest data/processed/manifest.jsonl \\
        --splits data/processed/splits.json \\
        --stage1 checkpoints/stage1_lora/best \\
        --lam $LAM --p-negative 0.3 \\
        --out checkpoints/stage2_lam$LAM
    done
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..catalog.build import ConfusableIndex
from ..catalog.lexicon import DrugMatcher, default_lexicon, oversample_weights
from ..catalog.sampler import CatalogSampler, SamplerConfig
from ..data.dataset import ClinicalASRDataset, load_split
from ..models.biased_whisper import BiasedWhisper
from ..models.losses import IGNORE, combined_loss, consistency_kl, weighted_token_ce
from .collate import Collator


def load_stage1(path: str, base_name: str):
    """Load a Stage-1 checkpoint, folding LoRA adapters if present."""
    from transformers import WhisperForConditionalGeneration

    p = Path(path)
    if (p / "adapter_config.json").exists():
        from peft import PeftModel
        base = WhisperForConditionalGeneration.from_pretrained(base_name)
        merged = PeftModel.from_pretrained(base, str(p)).merge_and_unload()
        print("loaded LoRA adapters and merged them into the base weights")
        model = merged
    else:
        model = WhisperForConditionalGeneration.from_pretrained(str(p))
        print(f"loaded full checkpoint from {p}")
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    return model


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, lam, supervise_sentinel, consistency=False):
    model.eval()
    tot_asr = tot_bias = tot_sent = 0.0
    ntok = nb = 0
    # Clip-level picks: a clip "picks" when, on some valid frame, less than
    # half the attention is on the sentinel (the same min-pool the loss uses).
    n_pos = n_neg = hit = correct = false_pick = 0
    term_ce = 0.0
    n_term = 0
    kl_sum = kl_w = kl_off = n_off = 0.0
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            if consistency and batch.kl_weights is not None:
                with torch.no_grad():
                    base_logits = model(batch.input_features, catalogs=None,
                                        labels=batch.labels).logits
            out = model(batch.input_features, catalogs=batch.catalogs,
                        labels=batch.labels)
            _, m = combined_loss(out.loss, model.last_attn, batch.targets,
                                 batch.catalog_mask, lam=lam,
                                 frame_mask=batch.frame_mask,
                                 supervise_sentinel=supervise_sentinel)
        if batch.token_weights is not None:
            # loss on the tokens of spoken terms that are on the list: does the
            # list make the model more confident in writing them?
            sel = (batch.token_weights > 1.0) & (batch.labels != IGNORE)
            if bool(sel.any()):
                ce = torch.nn.functional.cross_entropy(
                    out.logits.float().transpose(1, 2), batch.labels,
                    ignore_index=IGNORE, reduction="none")
                term_ce += float(ce[sel].sum())
                n_term += int(sel.sum())
        if consistency and batch.kl_weights is not None:
            # how far the adapter moves the output where the list does not support it
            valid = (batch.labels != IGNORE)
            lp = torch.log_softmax(out.logits.float(), -1)
            lq = torch.log_softmax(base_logits.float(), -1)
            kl = (lq.exp() * (lq - lp)).sum(-1)
            w = batch.kl_weights * valid
            kl_sum += float((kl * w).sum()); kl_w += float(w.sum())
            off = (batch.kl_weights > 1.0) & valid       # spoken terms NOT on the list
            kl_off += float(kl[off].sum()); n_off += int(off.sum())
        k = int((batch.labels != -100).sum())
        tot_asr += m["asr"] * k
        ntok += k
        tot_bias += m["bias"]
        tot_sent += m["sentinel"]
        nb += 1
        attn = model.last_attn.float()                                   # (B, T, K)
        fm = batch.frame_mask
        s_min = attn[:, :, 0].masked_fill(~fm, 1.0).min(dim=1).values    # (B,)
        picked = s_min < 0.5
        real = attn.masked_fill(~fm[:, :, None], 0.0).max(dim=1).values  # (B, K)
        real[:, 0] = -1.0
        real = real.masked_fill(~batch.catalog_mask, -1.0)
        top = real.argmax(dim=1)
        top_ok = batch.targets.gather(1, top[:, None]).squeeze(1) > 0.5
        pos = batch.targets[:, 0] < 0.5          # a spoken drug is on the list
        n_pos += int(pos.sum()); n_neg += int((~pos).sum())
        hit += int((picked & pos).sum())
        correct += int((picked & pos & top_ok).sum())
        false_pick += int((picked & ~pos).sum())
    model.train()
    return {"val_asr": tot_asr / max(ntok, 1),
            "val_bias": tot_bias / max(nb, 1),
            "val_sentinel": tot_sent / max(nb, 1),
            # of clips whose list holds a spoken drug: share where it picked, and picked right
            "val_hit": hit / max(n_pos, 1), "val_hit_correct": correct / max(n_pos, 1),
            # of clips whose list holds NO spoken drug: share where it picked anyway
            "val_false_pick": false_pick / max(n_neg, 1),
            "val_n_pos": n_pos, "val_n_neg": n_neg,
            # only with --term-weight: mean loss on list-term tokens (lower = better)
            **({"val_term_ce": term_ce / n_term, "val_n_term_tok": n_term} if n_term else {}),
            # only with --consistency: KL(Stage 1 || adapter) where the list gives no support,
            # and on the tokens of spoken terms that are NOT on the list (the shortcut)
            **({"val_kl": kl_sum / max(kl_w, 1.0)} if kl_w else {}),
            **({"val_kl_offlist": kl_off / n_off, "val_n_offlist_tok": int(n_off)} if n_off else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--stage1", required=True, help="Stage-1 checkpoint directory")
    ap.add_argument("--base-model", default="openai/whisper-small")
    ap.add_argument("--out", type=Path, required=True)
    # adapter
    ap.add_argument("--d-bias", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--no-phonemes", action="store_true",
                    help="ablation: grapheme channel only")
    ap.add_argument("--inject-layer", type=int, default=None,
                    help="encoder layer index; default = encoder output")
    # objective
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--no-sentinel-loss", action="store_true",
                    help="ablation: drop the explicit sentinel term")
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--term-weight", type=float, default=1.0,
                    help="ASR-loss weight on tokens of a term that is spoken AND on "
                         "the clip's list (1 = the original unweighted loss). See "
                         "sunoasr.data.term_weights.")
    ap.add_argument("--consistency", type=float, default=0.0,
                    help="weight of the consistency loss: KL(Stage 1 || adapter) on every "
                         "token the list does not support (0 = off). Tokens of spoken terms "
                         "missing from the list count --term-weight times. Blocks the "
                         "list-free shortcut; see sunoasr.data.term_weights.")
    # catalog sampling
    ap.add_argument("--p-negative", type=float, default=0.3)
    ap.add_argument("--lexicon", type=Path, default=None,
                    help="multi-category term lexicon (sunoasr.catalog.terms). "
                         "Unset = the drug-only RxNorm pipeline, unchanged.")
    ap.add_argument("--catalog-categories", default=None,
                    help="with --lexicon: comma-separated categories a list may "
                         "contain (default medication,condition,procedure,test)")
    ap.add_argument("--no-aliases", action="store_true",
                    help="with --lexicon: do not add alias names to the lists")
    ap.add_argument("--confusable-fraction", type=float, default=0.5)
    # optimization
    ap.add_argument("--drug-oversample", type=float, default=1.0,
                    help="sample training clips that mention a drug this many "
                         "times more often (1 = uniform). Val is never reweighted.")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--asr-budget", type=float, default=0.005,
                    help="model selection: among epochs whose val_asr is at most "
                         "this far above step 0, keep the one that finds the "
                         "spoken drug most often (val_hit_correct - "
                         "val_false_pick); ties go to the lower val_asr")
    ap.add_argument("--select-by", choices=("hit", "term_ce"), default="hit",
                    help="model selection inside the ASR budget: 'hit' = attention "
                         "finds the right entry (val_hit_correct - val_false_pick); "
                         "'term_ce' = lowest loss on list-term tokens (needs "
                         "--term-weight != 1), i.e. the list helps WRITE the term")
    ap.add_argument("--baseline-asr-loss", type=float, default=None,
                    help="Stage-1 val ASR loss. Supply it and the step-0 "
                         "no-op check becomes an assertion instead of a note.")
    a = ap.parse_args()
    if a.select_by == "term_ce" and a.term_weight == 1.0:
        ap.error("--select-by term_ce needs --term-weight != 1 (it is what marks the term tokens)")

    torch.manual_seed(a.seed)
    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained(a.base_model)

    base = load_stage1(a.stage1, a.base_model)
    model = BiasedWhisper(base, d_bias=a.d_bias, n_heads=a.n_heads,
                          use_phonemes=not a.no_phonemes,
                          inject_layer=a.inject_layer).freeze_base()

    counts = model.param_counts()
    assert counts["trainable"] == counts["adapter_total"], (
        f"backbone is not frozen: trainable={counts['trainable']} "
        f"adapter={counts['adapter_total']}")
    assert model.injector.is_identity(), "adapter must start as an exact no-op"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    amp_dtype = torch.bfloat16 if a.bf16 else (torch.float16 if a.fp16 else None)

    if a.lexicon is None:
        matcher = DrugMatcher(default_lexicon())
        index = ConfusableIndex(matcher.entries)
        sampler = CatalogSampler(
            SamplerConfig(p_negative=a.p_negative,
                          confusable_fraction=a.confusable_fraction,
                          seed=a.seed), matcher, index)
        list_categories = ("medication",)
    else:
        from ..catalog.lexicon import load_lexicon
        from ..catalog.term_catalog import (TermCatalogSampler, TermIndex,
                                            TermSamplerConfig, parse_categories)
        list_categories = parse_categories(a.catalog_categories)
        index = TermIndex(load_lexicon(a.lexicon), list_categories)
        matcher = index.matcher()        # list-able terms only: what targets are made of
        sampler = TermCatalogSampler(
            TermSamplerConfig(p_negative=a.p_negative,
                              confusable_fraction=a.confusable_fraction,
                              aliases=not a.no_aliases, seed=a.seed), matcher, index)
        print(f"term lists: {len(index.entries)} entries in {list_categories}, "
              f"aliases={'off' if a.no_aliases else 'on'}")

    train_utts = load_split(a.manifest, a.splits, "train")
    val_utts = load_split(a.manifest, a.splits, "val")
    if a.limit_train:
        train_utts = train_utts[:a.limit_train]

    # Atomized reference text is metadata only (not used by the loss); with a
    # term lexicon its thousands of phrases would just slow the data loader.
    phrases = matcher.phrases() if a.lexicon is None else []
    ds_tr = ClinicalASRDataset(train_utts, processor, sampler=sampler,
                               drug_phrases=phrases, term_weight=a.term_weight,
                               consistency=a.consistency > 0)
    # Val carries the same weights only to report val_term_ce; val_asr stays
    # the plain unweighted loss so the ASR budget means the same in every run.
    ds_va = ClinicalASRDataset(val_utts, processor, sampler=sampler,
                               drug_phrases=phrases, term_weight=a.term_weight,
                               consistency=a.consistency > 0)
    collate = Collator(decoder_start_token_id=base.config.decoder_start_token_id)
    weights = oversample_weights((u.text for u in train_utts), matcher,
                                 a.drug_oversample)
    n_drug = sum(w > 1 for w in weights)
    if a.drug_oversample > 1:
        print(f"drug oversampling x{a.drug_oversample:g}: {n_drug}/{len(weights)} "
              f"train clips name a drug -> ~"
              f"{100 * n_drug * a.drug_oversample / sum(weights):.1f}% of draws")
        wsampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True,
            generator=torch.Generator().manual_seed(a.seed))
    else:
        wsampler = None
    dl_tr = DataLoader(ds_tr, batch_size=a.batch_size,
                       shuffle=wsampler is None, sampler=wsampler,
                       num_workers=a.num_workers, collate_fn=collate,
                       pin_memory=device.type == "cuda", drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=a.batch_size, shuffle=False,
                       num_workers=a.num_workers, collate_fn=collate)

    a.out.mkdir(parents=True, exist_ok=True)
    # A re-run into the same folder starts clean: no stale epoch adapters,
    # best metrics or log lines from an earlier (possibly interrupted) run.
    for old in [*a.out.glob("adapter_epoch*.pt"), a.out / "adapter_best.pt",
                a.out / "best_metrics.json", a.out / "train_log.jsonl"]:
        old.unlink(missing_ok=True)
    meta = {"stage1": str(a.stage1), "base_model": a.base_model,
            "lam": a.lam, "p_negative": a.p_negative,
            "d_bias": a.d_bias, "n_heads": a.n_heads,
            "use_phonemes": not a.no_phonemes,
            "supervise_sentinel": not a.no_sentinel_loss,
            "inject_layer": a.inject_layer, "lr": a.lr, "epochs": a.epochs,
            "seed": a.seed, "params": counts, "asr_budget": a.asr_budget,
            "g2p_available": model.bias_encoder.g2p.available,
            "n_train": len(ds_tr), "n_val": len(ds_va),
            "drug_oversample": a.drug_oversample, "n_train_drug_clips": n_drug,
            "lexicon": str(a.lexicon) if a.lexicon else None,
            "catalog_categories": list(list_categories),
            "aliases": a.lexicon is not None and not a.no_aliases,
            "term_weight": a.term_weight, "select_by": a.select_by,
            "consistency": a.consistency}
    (a.out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if not model.bias_encoder.g2p.available:
        print("WARNING: g2p_en unavailable, phoneme channel is running on the "
              "crude letter-to-sound fallback. Do not report a phoneme "
              "ablation from this run.")

    # ---- Check 1: at step 0 the adapter must change nothing.
    sup = not a.no_sentinel_loss
    zero = evaluate(model, dl_va, device, amp_dtype, a.lam, sup, a.consistency > 0)
    print(f"step-0 val_asr (adapter is a no-op): {zero['val_asr']:.5f}")
    if "val_term_ce" in zero:
        print(f"step-0 val_term_ce (list-term tokens, {zero['val_n_term_tok']} of them): "
              f"{zero['val_term_ce']:.4f}")
    if a.consistency > 0:
        print(f"step-0 val_kl (must be ~0: no-op adapter): {zero.get('val_kl', float('nan')):.2e}"
              f" | spoken-but-unlisted term tokens in val: {zero.get('val_n_offlist_tok', 0)}")
    if a.baseline_asr_loss is not None:
        drift = abs(zero["val_asr"] - a.baseline_asr_loss)
        assert drift < 1e-3, (
            f"step-0 ASR loss {zero['val_asr']:.5f} != Stage-1 baseline "
            f"{a.baseline_asr_loss:.5f} (drift {drift:.5f}). The zero-init "
            "adapter cannot change the output, so something else differs: "
            "backbone not frozen, wrong checkpoint, or a different split.")
        print("  matches the Stage-1 baseline -- injection path is clean")

    params = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, len(dl_tr) // a.grad_accum)
    total_steps = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=total_steps, pct_start=a.warmup_frac)
    scaler = torch.amp.GradScaler(enabled=a.fp16)

    log_path = a.out / "train_log.jsonl"
    with open(log_path, "a") as fh:
        fh.write(json.dumps({"epoch": -1, **zero}) + "\n")

    best_key = None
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
                if a.consistency > 0:
                    # Stage 1's own output: the same model with no list (exact no-op).
                    # Run first so model.last_attn below belongs to the biased pass.
                    with torch.no_grad():
                        base_logits = model(batch.input_features, catalogs=None,
                                            labels=batch.labels).logits
                out = model(batch.input_features, catalogs=batch.catalogs,
                            labels=batch.labels)
                asr = (out.loss if batch.token_weights is None else
                       weighted_token_ce(out.logits, batch.labels, batch.token_weights))
                total, m = combined_loss(
                    asr, model.last_attn, batch.targets,
                    batch.catalog_mask, lam=a.lam,
                    frame_mask=batch.frame_mask,
                    supervise_sentinel=sup, pos_weight=a.pos_weight)
                if batch.token_weights is not None:
                    m["asr_unweighted"] = float(out.loss.detach())
                if a.consistency > 0:
                    kl = consistency_kl(out.logits, base_logits, batch.labels, batch.kl_weights)
                    total = total + a.consistency * kl
                    m["kl"] = float(kl.detach())
                loss = total / a.grad_accum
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
                           **{k: round(v, 4) for k, v in m.items()}}
                    print(rec, flush=True)
                    with open(log_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")

        val = evaluate(model, dl_va, device, amp_dtype, a.lam, sup, a.consistency > 0)
        rec = {"epoch": epoch, **{k: round(v, 4) for k, v in val.items()},
               "minutes": round((time.time() - t0) / 60, 1)}
        print(rec, flush=True)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

        # ---- Check 2: diagnose the sentinel before trusting the numbers.
        s = val["val_sentinel"]
        # The mean sentinel is ~1 on a drug-sparse val set even when the adapter
        # works, so judge "ignoring the catalog" by the hit rate instead.
        if epoch >= 1 and val["val_hit"] < 0.05:
            print("  WARNING the adapter almost never picks a list entry, even when the "
                  "spoken drug is on the list (val_hit < 5%). Raise --lam.")
        elif s < 0.02:
            print("  WARNING sentinel ~0.0: the adapter is forcing a match on "
                  "every frame. Lower --lam or raise --p-negative; expect a "
                  "bad over-correction rate.")

        # ---- Check 3: the adapter must not make transcription worse overall.
        rise = val["val_asr"] - zero["val_asr"]
        if rise > 0.005:
            print(f"  WARNING val_asr rose {rise:.4f} above step 0 ({zero['val_asr']:.4f}): the "
                  "adapter is hurting transcription. Lower --lr or --lam.")

        # Every epoch's adapter is kept (~5 MB each) so a different epoch can
        # be decoded later without retraining.
        sd = model.adapter_state_dict()
        torch.save(sd, a.out / f"adapter_epoch{epoch}.pt")

        # Selection. The combined loss is a poor criterion here: val_asr is
        # averaged over ~3.8k clips of which ~1% contain a findable drug, so
        # any small ASR drift outweighs large gains in finding the drug, and
        # it always picks the first epoch. Instead: stay within an ASR budget
        # of step 0, and inside it prefer the epoch that picks the right
        # entry most often without picking on drug-free clips.
        score = val["val_asr"] + a.lam * val["val_bias"]
        within = rise <= a.asr_budget
        if a.select_by == "term_ce" and "val_term_ce" in val:
            # with --consistency: the validation version of the training objective
            inner = -val["val_term_ce"] - a.consistency * val.get("val_kl", 0.0)
        else:
            inner = val["val_hit_correct"] - val["val_false_pick"]
        key = (1, inner, -val["val_asr"]) if within else (0, -val["val_asr"], 0.0)
        if best_key is None or key > best_key:
            best_key = key
            torch.save(sd, a.out / "adapter_best.pt")
            (a.out / "best_metrics.json").write_text(json.dumps(
                {"epoch": epoch, "score": score, "within_asr_budget": within,
                 "asr_rise": rise, **val}, indent=2))
            print(f"  saved adapter_best (epoch {epoch}: hit_correct="
                  f"{val['val_hit_correct']:.3f}, false_pick={val['val_false_pick']:.4f}, "
                  f"asr rise={rise:+.4f}{'' if within else ', OVER BUDGET'})", flush=True)

    print(f"\ndone. best -> {a.out/'adapter_best.pt'} "
          f"(per-epoch adapters: adapter_epoch*.pt)")
    print("Adapter only (~5 MB). Reload with BiasedWhisper(...)"
          ".load_adapter_state_dict(torch.load(path)) on the same Stage-1 base.")


if __name__ == "__main__":
    main()
