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

MANIFEST := data/processed/manifest.jsonl
SPLITS   := data/processed/splits_$(TAG).json
CKPT     := checkpoints/$(TAG)
RESULTS  := results/$(TAG)
STAGE1   := $(CKPT)/stage1_lora/best
ADAPTER  := $(CKPT)/stage2_lam0.3/adapter_best.pt
HYPS     := $(RESULTS)/b1.jsonl $(RESULTS)/b2.jsonl $(RESULTS)/b4.jsonl $(RESULTS)/adapter.jsonl

.PHONY: help test data manifest splits align audit stage1 stage2 decode score figures clean
help:
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  sed 's/:.*##/:/' | awk -F: '{printf "  \033[36m%-14s\033[0m%s\n", $$1, $$2}'

test:        ## run the test suite (no GPU, no torch needed for most of it)
	$(PY) -m pytest tests/ -q

data:        ## download PriMock57 (git-lfs) and Fareez (1 GB)
	$(PY) -m sunoasr.data.download --dest data/raw

# Rebuild when the code that produces them changes, not only when missing.
SEGMENT_SRC := src/sunoasr/data/segment.py src/sunoasr/data/textgrid.py
SPLITS_SRC  := src/sunoasr/data/splits.py

$(MANIFEST): $(SEGMENT_SRC)
	$(PY) -m sunoasr.data.segment --out $(MANIFEST)
manifest: $(MANIFEST)  ## build the utterance manifest

align:       ## forced-align Fareez (GPU; resumable) -> data/interim/fareez_align
	$(PY) -m sunoasr.data.align --check-clips 1

audit:       ## corpus statistics, no files written
	$(PY) -m sunoasr.data.segment --audit

$(SPLITS): $(MANIFEST) $(SPLITS_SRC)
	$(PY) -m sunoasr.data.splits --manifest $(MANIFEST) --scheme $(SCHEME) \
	  --holdout $(HOLDOUT) --out $(SPLITS)
splits: $(SPLITS)      ## encounter-level splits for SCHEME (mixed|holdout)

stage1: $(SPLITS)      ## domain fine-tune (LoRA)
	$(PY) -m sunoasr.train.stage1_finetune --manifest $(MANIFEST) \
	  --splits $(SPLITS) --variant lora --out $(CKPT)/stage1_lora --epochs 5

stage2: $(SPLITS)      ## train the adapter at lambda=0.3
	$(PY) -m sunoasr.train.stage2_adapter --manifest $(MANIFEST) \
	  --splits $(SPLITS) --stage1 $(STAGE1) --lam 0.3 \
	  --out $(CKPT)/stage2_lam0.3 --epochs 8

decode:      ## decode all four arms on the test split of SCHEME
	@mkdir -p $(RESULTS)
	for ARM in b1 b2 b4; do \
	  $(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	    --arm $$ARM --stage1 $(STAGE1) --out $(RESULTS)/$$ARM.jsonl ; done
	$(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	  --arm adapter --stage1 $(STAGE1) --adapter $(ADAPTER) \
	  --out $(RESULTS)/adapter.jsonl

score:       ## score every decoded arm: pooled + per-corpus tables
	$(PY) -m sunoasr.eval.score --manifest $(MANIFEST) --hyps $(HYPS) \
	  --baseline $(RESULTS)/b1.jsonl --drop-fillers \
	  --out $(RESULTS)/table.md --json-out $(RESULTS)/table.json
	for C in fareez primock57; do \
	  $(PY) -m sunoasr.eval.score --manifest $(MANIFEST) --corpus $$C \
	    --hyps $(HYPS) --baseline $(RESULTS)/b1.jsonl --drop-fillers \
	    --out $(RESULTS)/table_$$C.md --json-out $(RESULTS)/table_$$C.json ; done

figures:     ## render the six figures from results/<tag>/table.json
	$(PY) -m sunoasr.eval.figures --results $(RESULTS)/table.json \
	  --train-log $(CKPT)/stage2_lam0.3/train_log.jsonl --out figures/$(TAG)/

figures-demo: ## render the six figures with placeholder numbers
	$(PY) -m sunoasr.eval.figures --demo --out figures/

clean:       ## remove derived data; keeps raw data, checkpoints, splits files
	rm -rf data/processed/manifest.jsonl results figures
