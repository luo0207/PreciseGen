#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/setup/runtime.sh
precisegen_python "${1:-inference}"
case "${1:-inference}" in
    train)
        "$python_bin" -m huggingface_hub.cli.hf download sensenova/SenseNova-U1-8B-MoT \
            --include '*.json' '*.safetensors' 'merges.txt' '*.jinja' \
            --local-dir ckpts/SenseNova-U1-8B-MoT ;;
    inference) "$python_bin" -m huggingface_hub.cli.hf download yawenluo/PreciseGen --local-dir ckpts/PreciseGen ;;
    *) echo 'Usage: bash tools/setup/download_ckpt.sh [inference|train]' >&2; exit 2 ;;
esac
