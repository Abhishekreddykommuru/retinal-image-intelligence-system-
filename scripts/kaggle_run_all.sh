#!/usr/bin/env bash
# Full retina run on a Kaggle GPU notebook with the IDRiD dataset attached. ~1.5-2 h on a T4/P100.
# Usage:  bash scripts/kaggle_run_all.sh [DATA_ROOT]
set -euo pipefail
ROOT=${1:-/kaggle/input}

# Grading: standard vs ordinal head, effect of CLAHE, two backbones
python scripts/train_grading.py --data-root $ROOT --backbone efficientnet_b0 --head ce              --tta
python scripts/train_grading.py --data-root $ROOT --backbone efficientnet_b0 --head ordinal         --tta
python scripts/train_grading.py --data-root $ROOT --backbone efficientnet_b0 --head ordinal --clahe --tta
python scripts/train_grading.py --data-root $ROOT --backbone resnet50        --head ordinal --clahe --tta

# Lesion segmentation at full resolution, with and without CLAHE
python scripts/train_segmentation.py --data-root $ROOT --epochs 40 --tta
python scripts/train_segmentation.py --data-root $ROOT --epochs 40 --tta --clahe

python scripts/make_report.py
