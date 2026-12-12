#!/usr/bin/env bash
set -euo pipefail

# bash download_model_from_hf.sh

output_dir="${1:-./exported}"

if ! command -v hf >/dev/null 2>&1; then
    printf '%s\n' 'hf command not found. Install it with: python -m pip install -U huggingface_hub' >&2
    exit 127
fi

exec hf download HojoAI/Hojo-TTS-Light-v2 --local-dir "$output_dir"
