#!/bin/bash
#SBATCH --job-name=stage2
#SBATCH --account=gts-YOUR_PI
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:V100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage2_%A_%a.out
#SBATCH --error=logs/stage2_%A_%a.err
#SBATCH --array=0-3                      # the lambda sweep, one job per value

# A job ARRAY, not a bash loop. Four lambdas run in parallel on four GPUs
# instead of serially on one, and a crash at lambda=1.0 does not cost you the
# other three.
#
#   sbatch scripts/pace_stage2.sbatch
#   sacct -j <arrayjobid> --format=JobID,State,Elapsed

set -euo pipefail
LAMS=(0.1 0.3 1.0 3.0)
LAM="${LAMS[${SLURM_ARRAY_TASK_ID:-1}]}"
# Split scheme: TAG=mixed (default) or TAG=holdout_primock57, matching the
# splits file from `make splits [SCHEME=holdout]`. Outputs go under
# checkpoints/$TAG/ so runs with different schemes never collide:
#   sbatch --export=ALL,TAG=holdout_primock57 scripts/pace_stage2.sbatch
TAG="${TAG:-mixed}"
SPLITS="data/processed/splits_${TAG}.json"
[[ -f "$SPLITS" ]] || { echo "missing $SPLITS -- run make splits first"; exit 1; }

module load anaconda3
conda activate asr-hf
export HF_HOME="$HOME/scratch/huggingface_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ "$GPU" == *A100* || "$GPU" == *H100* ]]; then PREC="--bf16"; else PREC="--fp16"; fi

# --baseline-asr-loss turns the step-0 no-op check into an assertion. Read the
# value out of checkpoints/$TAG/stage1_lora/best/metrics.json and paste it here; the
# run then fails loudly on a broken injection path instead of training for six
# hours and producing a quiet null result.
srun python -m sunoasr.train.stage2_adapter \
    --manifest data/processed/manifest.jsonl \
    --splits   "$SPLITS" \
    --stage1   "checkpoints/${TAG}/stage1_lora/best" \
    --out      "checkpoints/${TAG}/stage2_lam${LAM}" \
    --lam "$LAM" --p-negative 0.3 \
    --epochs 8 --batch-size 8 --grad-accum 2 \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    $PREC
