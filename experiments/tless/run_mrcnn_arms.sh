#!/usr/bin/env bash
# Train + score Mask R-CNN for backbone $1 on each following arm, one after another.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate synth-train
cd "$(dirname "$0")"
bb=$1; shift
for arm in "$@"; do
  python train_maskrcnn.py --backbone "$bb" --arm "$arm" --sets ~/exp_tless/sets --runs ~/exp_tless/runs \
    > ~/exp_tless/logs/mrcnn_${bb}_$arm.log 2>&1 && tail -1 ~/exp_tless/logs/mrcnn_${bb}_$arm.log || echo "FAILED $bb $arm"
done
