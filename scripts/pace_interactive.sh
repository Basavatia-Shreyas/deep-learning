#!/bin/bash
# Grab an interactive GPU for debugging. DO THIS FIRST, before any sbatch.
#
# Every bug you will hit in the first week -- a shape mismatch, a missing
# package, an OOM at batch size 8 -- costs one queue wait each if you find it
# by submitting a batch job. On an interactive node you find all of them in
# twenty minutes.
salloc --account=gts-YOUR_PI --partition=ice-gpu --gres=gpu:1 \
       --cpus-per-task=8 --mem=32G --time=01:00:00
