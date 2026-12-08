#!/usr/bin/env bash
# Wait for `synth generate <spec>` to finish, then build its COCO/YOLO sets and train every model on it.
# Usage: after_gen.sh <spec.yaml> <output dir> <set name: ours|ourstex>
spec=$1; dir=$2; name=$3
cd "$(dirname "$0")"
while pgrep -f "bin/synth generate $spec" >/dev/null; do sleep 60; done
test -f "$dir/annotations/coco.json" || { echo "no coco.json in $dir"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate synth-train
python build_sets.py --tless ~/datasets/tless/tless --ours "$dir" --ours-name "$name" --out ~/exp_tless/sets --only ours
python to_yolo.py --sets ~/exp_tless/sets --out ~/exp_tless/yolo | tail -4
./run_yolo_arms.sh "$name" "$name+real200"
./run_mrcnn_arms.sh vits "$name" "$name+real200"
./run_mrcnn_arms.sh r50 "$name" "$name+real200"
echo "ALL_DONE $name"
