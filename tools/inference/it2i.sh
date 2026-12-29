#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/setup/runtime.sh
precisegen_python inference
exec "$python_bin" inference.py --task it2i "$@"
