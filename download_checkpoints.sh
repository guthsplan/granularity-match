#!/bin/bash

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CHECKPOINT_DIR="$SCRIPT_DIR/checkpoints"

echo "=========================================="
echo "granularity-match checkpoint download"
echo "=========================================="
echo ""

mkdir -p "$CHECKPOINT_DIR/ultralytics"

download_if_missing() {
    local url="$1"
    local output="$2"
    local label="$3"

    if [ -s "$output" ]; then
        echo "Already exists: $output"
        return
    fi

    if [ -f "$output" ]; then
        echo "Found empty or incomplete file, re-downloading: $output"
    fi

    local tmp_output="${output}.tmp"
    wget -q --show-progress "$url" -O "$tmp_output"
    if [ ! -s "$tmp_output" ]; then
        echo "Download failed or produced an empty file: $label"
        exit 1
    fi
    mv "$tmp_output" "$output"
}

echo "[1/2] SegMASt3R checkpoint"
download_if_missing \
    "https://huggingface.co/rjayanti/segmast3r/resolve/main/segmast3r_spp.ckpt" \
    "$CHECKPOINT_DIR/segmast3r_spp.ckpt" \
    "SegMASt3R"

echo ""
echo "[2/2] FastSAM checkpoint"
download_if_missing \
    "https://huggingface.co/scenario-labs/FastSam/resolve/main/FastSAM-x.pt" \
    "$CHECKPOINT_DIR/ultralytics/FastSAM-x.pt" \
    "FastSAM"

echo ""
echo "Downloaded checkpoints:"
find "$CHECKPOINT_DIR" -maxdepth 3 -type f -exec ls -lh {} \;
