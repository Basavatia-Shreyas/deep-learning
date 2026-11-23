# Run `make help`. Every target is idempotent; re-running a finished stage is a
# no-op, so you can always `make all` after a crash.
PY ?= python
export PYTHONPATH := $(PWD)/src:$(PYTHONPATH)

MANIFEST := data/processed/manifest.jsonl
SPLITS   := data/processed/splits.json
STAGE1   := checkpoints/stage1_lora/best
ADAPTER  := checkpoints/stage2_lam0.3/adapter_best.pt

.PHONY: help test data manifest splits align audit stage1 stage2 decode score figures clean
help:
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  sed 's/:.*##/:/' | awk -F: '{printf "  \033[36m%-14s\033[0m%s\n", $$1, $$2}'

test:        ## run the test suite (no GPU, no torch needed for most of it)
	$(PY) -m pytest tests/ -q

data:        ## download PriMock57 (git-lfs) and Fareez (1 GB)
	$(PY) -m sunoasr.data.download --dest data/raw

$(MANIFEST): ## build the utterance manifest
	$(PY) -m sunoasr.data.segment --out $(MANIFEST)
manifest: $(MANIFEST)  ## alias

align:       ## forced-align Fareez (GPU; resumable) -> data/interim/fareez_align
	$(PY) -m sunoasr.data.align --check-clips 1

audit:       ## corpus statistics, no files written
	$(PY) -m sunoasr.data.segment --audit

$(SPLITS): $(MANIFEST)
	$(PY) -m sunoasr.data.splits --manifest $(MANIFEST) --out $(SPLITS)
splits: $(SPLITS)      ## encounter-level splits

stage1: $(SPLITS)      ## domain fine-tune (LoRA)
	$(PY) -m sunoasr.train.stage1_finetune --manifest $(MANIFEST) \
	  --splits $(SPLITS) --variant lora --out checkpoints/stage1_lora --epochs 5

stage2: $(SPLITS)      ## train the adapter at lambda=0.3
	$(PY) -m sunoasr.train.stage2_adapter --manifest $(MANIFEST) \
	  --splits $(SPLITS) --stage1 $(STAGE1) --lam 0.3 \
	  --out checkpoints/stage2_lam0.3 --epochs 8

decode:      ## decode all four arms on the held-out test set
	@mkdir -p results
	for ARM in b1 b2 b4; do \
	  $(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	    --arm $$ARM --stage1 $(STAGE1) --out results/$$ARM.jsonl ; done
	$(PY) -m sunoasr.eval.decode --manifest $(MANIFEST) --splits $(SPLITS) \
	  --arm adapter --stage1 $(STAGE1) --adapter $(ADAPTER) \
	  --out results/adapter.jsonl

score:       ## score every decoded arm and write the results table
	$(PY) -m sunoasr.eval.score --manifest $(MANIFEST) \
	  --hyps results/b1.jsonl results/b2.jsonl results/b4.jsonl results/adapter.jsonl \
	  --baseline results/b1.jsonl --drop-fillers \
	  --out results/table.md --json-out results/table.json

figures:     ## render the six figures from results/table.json
	$(PY) -m sunoasr.eval.figures --results results/table.json \
	  --train-log checkpoints/stage2_lam0.3/train_log.jsonl --out figures/

figures-demo: ## render the six figures with placeholder numbers
	$(PY) -m sunoasr.eval.figures --demo --out figures/

clean:       ## remove derived data, keep raw downloads and checkpoints
	rm -rf data/processed results figures
