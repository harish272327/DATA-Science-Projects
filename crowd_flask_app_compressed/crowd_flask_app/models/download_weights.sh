#!/bin/bash
# Downloads the YOLOv4-tiny weights file required by crowd_model.py
# (excluded from the repo to keep it lightweight)
set -e
URL="https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights"
OUT="$(dirname "$0")/yolov4-tiny.weights"
echo "Downloading yolov4-tiny.weights to $OUT ..."
curl -L "$URL" -o "$OUT"
echo "Done."
