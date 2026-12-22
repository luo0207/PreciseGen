#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-inference}
case "$mode" in
    inference) env_dir=.venv; requirements=requirements.txt ;;
    train) env_dir=.venv-train; requirements=trainer/requirements.txt ;;
    *) echo 'Usage: bash tools/setup/env.sh [inference|train]' >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo 'Install uv first: python3 -m pip install --user uv (then put ~/.local/bin on PATH)' >&2; exit 1; }
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.venv-python}"
if ! base=$(uv python find --managed-python --no-project --system 3.11 2>/dev/null); then
    uv python install 3.11 --no-bin
    base=$(uv python find --managed-python --no-project --system 3.11)
fi
# Preserve unrelated directories and back up environments tied to an old host.
if [[ -e "$env_dir" || -L "$env_dir" ]]; then
    if [[ -L "$env_dir" || ! -f "$env_dir/pyvenv.cfg" ]]; then
        echo "Refusing to replace $env_dir. Move it aside or use a custom Python." >&2
        exit 1
    fi
    if [[ ! -f "$env_dir/.precisegen-copy" ]] ||
       ! "$env_dir/bin/python" -c 'import os,sys; sys.exit(not os.path.samefile(sys._base_executable, sys.argv[1]))' "$base"; then
        backup=$(mktemp -d "$env_dir.backup.XXXXXX")
        mv "$env_dir" "$backup/env"
        echo "Previous environment saved in $backup/env"
    fi
fi
if [[ ! -d "$env_dir" ]]; then
    uv venv --python "$base" "$env_dir"
    touch "$env_dir/.precisegen-copy"
fi
packages=(-r "$requirements")
if [[ "$mode" == train ]]; then
    packages+=('https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl')
fi
uv pip install --link-mode copy --python "$env_dir/bin/python" --torch-backend cu128 "${packages[@]}"
"$env_dir/bin/python" -c 'import torch, torchvision, transformers, huggingface_hub; print("PyTorch", torch.__version__, "Transformers", transformers.__version__)'
if [[ "$mode" == train ]]; then
    "$env_dir/bin/python" -c 'import torch, flash_attn, yaml'
fi
