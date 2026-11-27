# Run `make help`. Every target is idempotent; re-running a finished stage is a
# no-op, so you can always `make all` after a crash.
PY ?= python
export PYTHONPATH := $(PWD)/src:$(PYTHONPATH)

# Split scheme. Pick one per run; outputs are kept apart by TAG so a later run
# with the other scheme never overwrites this one.
#   make stage1                                  # mixed (default)
#   make stage1 SCHEME=holdout                   # PriMock57 never trained on
#   make stage1 SCHEME=holdout HOLDOUT=fareez    # the other direction
SCHEME   ?= mixed
HOLDOUT  ?= primock57
TAG      := $(if $(filter holdout,$(SCHEME)),holdout_$(HOLDOUT),mixed)

# Backbone the adapter sits on (and that the b1/b2/b4 arms decode with):
#   BACKBONE=stage1  the domain fine-tuned model (default)
#   BACKBONE=base    stock openai/whisper-small, no Stage 1 at all
# Adapter checkpoints and results are kept apart per backbone.
BACKBONE ?= stage1
BB_SFX   := $(if $(filter base,$(BACKBONE)),_base,)

# Training-data version. base = Fareez + PriMock57 only. Any other name uses
# the extended manifest built by `python -m sunoasr.data.extend --name <DATA>`
# (external corpora added to TRAIN only; val/test identical to base).
#   make stage1 SCHEME=holdout DATA=ext
DATA     ?= base
DSFX     := $(if $(filter base,$(DATA)),,_$(DATA))
# Stage-1 variant: lora (default) | decoder_only | full
VARIANT  ?= lora

BASE_MANIFEST := data/processed/manifest.jsonl
BASE_SPLITS   := data/processed/splits_$(TAG).json
MANIFEST := data/processed/manifest$(DSFX).jsonl
SPLITS   := data/processed/splits_$(TAG)$(DSFX).json
CKPT     := checkpoints/$(TAG)$(DSFX)
RESULTS  := results/$(TAG)$(DSFX)$(BB_SFX)
STAGE1   := $(if $(filter base,$(BACKBONE)),openai/whisper-small,$(CKPT)/stage1_$(VARIANT)/best)
LAM      ?= 0.3
S2DIR    := $(CKPT)/stage2$(BB_SFX)_lam$(LAM)
ADAPTER  := $(S2DIR)/adapter_best.pt

# GPU settings, auto-detected so the same targets work in an interactive
# session. bf16 on Ampere+ (A100/H100/L40/A40); fp16 elsewhere (V100 has no bf16).
GPU_NAME    := $(shell nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
PREC        ?= $(if $(filter A100 H100 H200 L40 L40S A40,$(subst -, ,$(GPU_NAME))),--bf16,--fp16)
NUM_WORKERS ?= $(shell n=$$(nproc 2>/dev/null || echo 4); echo $$(( n > 8 ? 8 : n )))
EPOCHS1     ?= 5
EPOCHS2     ?= 8
# Stage-1 best val_loss; when set, stage2 asserts the zero-init no-op at step 0.
DRUG_OVERSAMPLE ?= 10
BASELINE_ASR_LOSS ?=
HYPS     := $(RESULTS)/b1.jsonl $(RESULTS)/b2.jsonl $(RESULTS)/b4.jsonl $(RESULTS)/adapter.jsonl

.PHONY: help check test data manifest splits align audit stage1 stage2 zeroshot decode score figures clean
help:
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  sed 's/:.*##/:/' | awk -F: '{printf "  \033[36m%-14s\033[0m%s\n", $$1, $$2}'

check:       ## GPU, Hugging Face cache location + free space, MP3 decoding
	$(PY) -m sunoasr.check

test:        ## run the test suite (no GPU, no torch needed for most of it)
	$(PY) -m pytest tests/ -q

data:        ## download PriMock57 (git-lfs) and Fareez (1 GB)
	$(PY) -m sunoasr.data.download --dest data/raw

# Rebuild when the code that produces them changes, not only when missing.
SEGMENT_SRC := src/sunoasr/data/segment.py src/sunoasr/data/textgrid.py
SPLITS_SRC  := src/sunoasr/data/splits.py

$(BASE_MANIFEST): $(SEGMENT_SRC)
	$(PY) -m sunoasr.data.segment --out $(BASE_MANIFEST)
manifest: $(BASE_MANIFEST)  ## build the utterance manifest

align:       ## forced-align Fareez (GPU; resumable) -> data/interim/fareez_align
	$(PY) -m sunoasr.data.align --check-clips 1

audit:       ## corpus statistics, no files written
	$(PY) -m sunoasr.data.segment --audit

$(BASE_SPLITS): $(BASE_MANIFEST) $(SPLITS_SRC)
	$(PY) -m sunoasr.data.splits --manifest $(BASE_MANIFEST) --scheme $(SCHEME) \
	  --holdout $(HOLDOUT) --out $(BASE_SPLITS)

ifneq ($(DATA),base)
EXT_FRAGMENTS := $(wildcard data/interim/external/*.jsonl)
# extend.py writes both files; the manifest rule only re-runs it if missing.
$(SPLITS): $(BASE_SPLITS) $(EXT_FRAGMENTS) src/sunoasr/data/extend.py
	$(PY) -m sunoasr.data.extend --tag $(TAG) --name $(DATA)
$(MANIFEST): $(SPLITS)
	@test -f $@ || $(PY) -m sunoasr.data.extend --tag $(TAG) --name $(DATA)
endif
splits: $(SPLITS)      ## encounter-level splits for SCHEME (mixed|holdout) and DATA

stage1: $(SPLITS) $(MANIFEST)      ## domain fine-tune (LoRA) -> checkpoints/<tag>/stage1_lora
	@echo "GPU=$(GPU_NAME) precision=$(PREC) workers=$(NUM_WORKERS)"
	$(PY) -m sunoasr.train.stage1_finetune --manifest $(MANIFEST) \
	  --splits $(SPLITS) --variant $(VARIANT) --out $(CKPT)/stage1_$(VARIANT) \
	  --epochs $(EPOCHS1) --batch-size 8 --grad-accum 2 \
	  --num-workers $(NUM_WORKERS) $(PREC)

stage2: $(SPLITS) $(MANIFEST)      ## train the adapter at LAM on BACKBONE (stage1|base)
	@echo "GPU=$(GPU_NAME) precision=$(PREC) workers=$(NUM_WORKERS) lam=$(LAM) backbone=$(STAGE1)"
	$(PY) -m sunoasr.train.stage2_adapter --manifest $(MANIFEST) \
	  --splits $(SPLITS) --stage1 $(STAGE1) --lam $(LAM) --p-negative 0.3 \
	  --drug-oversample $(DRUG_OVERSAMPLE) \
	  --out $(S2DIR) --epochs $(EPOCHS2) \
	  --batch-size 8 --grad-accum 2 --num-workers $(NUM_WORKERS) $(PREC) \
	  $(if $(BASELINE_ASR_LOSS),--baseline-asr-loss $(BASELINE_ASR_LOSS))

zeroshot: $(SPLITS) $(MANIFEST)    ## off-the-shelf whisper-small on the test split, scored per corpus
	@mkdir -p $(RESULTS)
	$(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	  --arm b1 --stage1 openai/whisper-small --out $(RESULTS)/b0_zeroshot.jsonl
	for C in fareez primock57; do \
	  $(PY) -m sunoasr.eval.score --manifest $(MANIFEST) --corpus $$C \
	    --hyps $(RESULTS)/b0_zeroshot.jsonl --drop-fillers \
	    --out $(RESULTS)/b0_$$C.md ; done

decode:      ## decode all four arms on the test split of SCHEME
	@mkdir -p $(RESULTS)
	for ARM in b1 b2 b4; do \
	  $(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	    --arm $$ARM --stage1 $(STAGE1) --out $(RESULTS)/$$ARM.jsonl ; done
	$(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	  --arm adapter --stage1 $(STAGE1) --adapter $(ADAPTER) \
	  --out $(RESULTS)/adapter.jsonl

score:       ## score every decoded arm (pooled + per-corpus tables)
	$(PY) -m sunoasr.eval.score --manifest $(MANIFEST) --hyps $(HYPS) \
	  --baseline $(RESULTS)/b1.jsonl --drop-fillers \
	  --out $(RESULTS)/table.md --json-out $(RESULTS)/table.json
	for C in fareez primock57; do \
	  $(PY) -m sunoasr.eval.score --manifest $(MANIFEST) --corpus $$C \
	    --hyps $(HYPS) --baseline $(RESULTS)/b1.jsonl --drop-fillers \
	    --out $(RESULTS)/table_$$C.md --json-out $(RESULTS)/table_$$C.json ; done

figures:     ## render the six figures from results/<tag>/table.json
	$(PY) -m sunoasr.eval.figures --results $(RESULTS)/table.json \
	  --train-log $(S2DIR)/train_log.jsonl --out figures/$(TAG)$(BB_SFX)/

figures-demo: ## render the six figures with placeholder numbers
	$(PY) -m sunoasr.eval.figures --demo --out figures/

clean:       ## remove derived data; keeps raw data, checkpoints, splits files
	rm -rf data/processed/manifest*.jsonl results figures
