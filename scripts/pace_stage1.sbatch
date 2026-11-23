#!/bin/bash
#SBATCH --job-name=stage1
#SBATCH --account=gts-YOUR_PI            # <-- REQUIRED. `pace-quota` shows yours.
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:V100:1                # or gpu:A100:1, or gpu:1 for any
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/stage1_%j.out
#SBATCH --error=logs/stage1_%j.err
#SBATCH --mail-type=END,FAIL

# PACE ICE moved from PBS to Slurm in 2023. Anything you find online using
# qsub/PBS directives is out of date.
#
#   sbatch scripts/pace_stage1.sbatch lora
#   squeue -u $USER          # watch it
#   scancel <jobid>          # kill it
#   sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqTRES
#
# Ask for the time you need. A job that asks for 8h sits in the queue behind
# shorter ones; a job that asks for 2h and needs 3 is killed at 2h with no
# checkpoint if you did not save one. Save every epoch (stage1 does).

set -euo pipefail
VARIANT="${1:-lora}"
# Split scheme: TAG=mixed (default) or TAG=holdout_primock57, matching the
# splits file from `make splits [SCHEME=holdout]`. Outputs go under
# checkpoints/$TAG/ so runs with different schemes never collide:
#   sbatch --export=ALL,TAG=holdout_primock57 scripts/pace_stage1.sbatch
TAG="${TAG:-mixed}"
SPLITS="data/processed/splits_${TAG}.json"
[[ -f "$SPLITS" ]] || { echo "missing $SPLITS -- run make splits first"; exit 1; }

module load anaconda3
conda activate asr-hf

# Scratch, not home. Home has a hard quota and a 1 GB model checkpoint x 4
# variants x 5 epochs will blow through it mid-run.
export HF_HOME="$HOME/scratch/hf_cache"
export TRANSFORMERS_CACHE="$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs "$HF_HOME"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# V100 has no bf16. A100 does and it is strictly better -- fp16 on a V100 can
# produce inf in the attention and silently NaN the run; the GradScaler in
# stage1_finetune.py handles it, but check the loss log for NaN anyway.
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ "$GPU" == *A100* || "$GPU" == *H100* ]]; then PREC="--bf16"; else PREC="--fp16"; fi
echo "GPU=$GPU precision=$PREC variant=$VARIANT"

srun python -m sunoasr.train.stage1_finetune \
    --manifest data/processed/manifest.jsonl \
    --splits   "$SPLITS" \
    --model    openai/whisper-small \
    --variant  "$VARIANT" \
    --out      "checkpoints/${TAG}/stage1_${VARIANT}" \
    --epochs 5 --batch-size 8 --grad-accum 2 \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    $PREC
