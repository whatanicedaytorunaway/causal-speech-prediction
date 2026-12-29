#!/usr/bin/env bash
# Fetch codec and scoring assets. The course archive is supplied separately.
set -euo pipefail
cd "$(dirname "$0")/.."

weights=artifacts/weights
source=artifacts/sources/amphion

mkdir -p "$weights/DNSMOS" "$source"

digest() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

fetch() {
    local url="$1" file="$2" expected="${3:-}" trial_hash
    if [[ -s "$file" ]]; then
        if [[ -z "$expected" || "$(digest "$file")" == "$expected"* ]]; then
            return
        fi
        echo "Checksum mismatch for $file" >&2
        return 1
    fi
    mkdir -p "$(dirname "$file")"
    curl -fL -C - --retry 3 --connect-timeout 15 --max-time 1800 "$url" -o "$file.part"
    if [[ -n "$expected" ]]; then
        trial_hash="$(digest "$file.part")"
        if [[ "$trial_hash" != "$expected"* ]]; then
            echo "Checksum mismatch for $file.part" >&2
            return 1
        fi
    fi
    mv "$file.part" "$file"
}

amphion_revision=26f6883110181f1dbfe95c70a7c7dbaf4de5f42a
amphion_base="https://raw.githubusercontent.com/open-mmlab/Amphion/$amphion_revision"
subdir=models/codec/ns3_codec
fetch "$amphion_base/LICENSE" "$source/LICENSE"
for name in __init__.py facodec.py gradient_reversal.py melspec.py transformer.py \
    alias_free_torch/__init__.py alias_free_torch/act.py alias_free_torch/filter.py \
    alias_free_torch/resample.py quantize/__init__.py quantize/fvq.py quantize/rvq.py; do
    fetch "$amphion_base/$subdir/$name" "$source/$subdir/$name"
done

fa_url=https://huggingface.co/amphion/naturalspeech3_facodec/resolve/314afc3ea1455ba881a0e484ef9408b6cb996736
fetch "$fa_url/ns3_facodec_encoder.bin" "$weights/ns3_facodec_encoder.bin" c8fa7b8d79ccd915e6c3b19cd3c9d5f4cba3fbeb794a2e598d7e31db8efee47e
fetch "$fa_url/ns3_facodec_decoder.bin" "$weights/ns3_facodec_decoder.bin" 4b8f2c9a691385c1a61542585116f52263a029758dcb4a3a955ff2c190afd536
fetch 'https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th' "$weights/encodec_24khz-d7cc33bc.th" d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf
dns_url=https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS
fetch "$dns_url/sig_bak_ovr.onnx" "$weights/DNSMOS/sig_bak_ovr.onnx" 269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd
fetch "$dns_url/model_v8.onnx" "$weights/DNSMOS/model_v8.onnx" 9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91
