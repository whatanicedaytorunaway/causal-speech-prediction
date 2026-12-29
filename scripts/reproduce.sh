#!/usr/bin/env bash
# Run the data, training, and scoring steps of the 200 ms comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

python_exe="${SPEECHPRED_PYTHON:-.venv/bin/python}"
device="${SPEECHPRED_DEVICE:-auto}"
codec_device="${SPEECHPRED_CODEC_DEVICE:-$device}"
model_device="${SPEECHPRED_MODEL_DEVICE:-$device}"
archive=data/raw/final_proj_wsj0.zip
manifest=data/manifests/wsjcam0.json
cache=data/tokens/formal
config=configs/formal.toml
root=runs/formal

case "${1:-}" in
    --help|-h)
        printf '%s\n' 'Usage: scripts/reproduce.sh {prepare|train|block|all}'
        exit 0 ;;
    prepare|train|block|all) action="$1" ;;
    *) printf '%s\n' 'Choose prepare, train, block, or all. Use --help for syntax.' >&2; exit 2 ;;
esac

if [[ "$action" == prepare || "$action" == all ]]; then
    "$python_exe" -m speechpred preprocess --archive "$archive" --manifest "$manifest"
    for codec in encodec facodec; do
        "$python_exe" -m speechpred cache "$codec" --archive "$archive" \
            --manifest "$manifest" --cache "$cache" --device "$codec_device"
    done
fi
if [[ "$action" == train || "$action" == all ]]; then
    for codec in encodec facodec; do
        "$python_exe" -m speechpred train "$codec" --cache "$cache" --config "$config" \
            --output "$root/$codec" --device "$model_device"
    done
    "$python_exe" -m speechpred.report "$root" --protocol train
fi
if [[ "$action" == block || "$action" == all ]]; then
    for codec in encodec facodec; do
        "$python_exe" -m speechpred evaluate "$codec" --archive "$archive" --manifest "$manifest" \
            --checkpoint "$root/$codec/best.pt" --config "$config" --output "$root/$codec/block" \
            --protocol block --device "$codec_device" --model-device "$model_device"
    done
    "$python_exe" -m speechpred.report "$root" --protocol block
fi
