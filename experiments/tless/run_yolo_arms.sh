#!/usr/bin/env bash
# Train + score YOLO11s-seg on each arm given as an argument, one after another.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate synth-train
cd "$(dirname "$0")"
for arm in "$@"; do
  python train_yolo.py --arm "$arm" --yolo ~/exp_tless/yolo --sets ~/exp_tless/sets --runs ~/exp_tless/runs \
    > ~/exp_tless/logs/yolo_$arm.log 2>&1 && tail -1 ~/exp_tless/logs/yolo_$arm.log || echo "FAILED $arm"
done
