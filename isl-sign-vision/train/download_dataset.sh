#!/usr/bin/env bash
# Download the open-source Indian Sign Language dataset (42,745 images, 35 classes:
# 1-9 + A-Z, ~1,200 images/class) from Hugging Face and the MediaPipe hand model.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data train

echo "== ISL dataset (279 MB parquet) =="
curl -L -o data/isl-train.parquet \
  "https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset/resolve/main/data/train-00000-of-00001-a1731e778755d263.parquet"

echo "== MediaPipe HandLandmarker model (7.5 MB, used by BOTH browser and training) =="
curl -L -o hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

echo "Done. Next:  python3 train/extract.py && python3 train/train.py"
