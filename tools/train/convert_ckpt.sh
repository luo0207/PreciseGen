#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/setup/runtime.sh
precisegen_python train
exec "$python_bin" trainer/tools/revert2hf.py "$@"
