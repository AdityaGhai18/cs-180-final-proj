#!/bin/bash
# One process at a time, same methods and offline pass as the earlier comparisons.
set -u
cd /Users/adityaghai/Desktop/cs-180-final-proj || exit 1
root=realtime_tracking/outputs/validation_ten_20261126
if ! mkdir "$root"; then
    echo "Output root already exists or cannot be created; refusing to overwrite."
    exit 1
fi
if ! .venv/bin/python -c 'import torch, sys; print("MPS available:", torch.backends.mps.is_available(), flush=True); sys.exit(0 if torch.backends.mps.is_available() else 1)'; then
    echo "MPS is unavailable; stopping before running benchmarks."
    exit 1
fi
run_case() {
    local video="$1" object="$2" prompt="$3" dest="$root/$1"
    echo "$(date) START $video object $object prompt: $prompt"
    if [ -e "$dest" ]; then
        echo "$(date) SKIP $video: destination exists"
        return
    fi
    if .venv/bin/python -u realtime_tracking/tracking/evaluate.py \
        --video "$video" --object "$object" --prompt "$prompt" \
        --methods A B C-async2 D E-DIS@5 E-DIS@10 E-DIS@20 \
        F-KLT@5 F-KLT@10 F-KLT@20 G-DIS-RANSAC@5 G-DIS-RANSAC@10 G-DIS-RANSAC@20 \
        --offline --out "$dest"; then
        echo "$(date) COMPLETE $video"
    else
        echo "$(date) FAILED $video; continuing with next clip"
    fi
}
run_case dance-twirl 1 'a woman in a blue dress dancing'
run_case bmx-trees 2 'a boy in a white shirt riding a bicycle'
run_case dog 1 'a light colored dog walking'
run_case horsejump-high 1 'a brown horse'
run_case drift-chicane 1 'a drifting race car'
run_case soapbox 1 'a blue soapbox cart'
run_case blackswan 1 'a black swan'
run_case parkour 1 'a man in a blue shirt doing parkour'
run_case camel 1 'a camel'
run_case kite-surf 3 'a person wearing a black helmet surfing'
echo "$(date) Queue finished."
