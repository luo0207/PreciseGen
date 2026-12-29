# Sourced from the repository root by the inference and training launchers.
precisegen_python() {
    local mode=$1 override
    case "$mode" in
        inference) override=PRECISEGEN_INFER_PYTHON; python_bin="$PWD/.venv/bin/python" ;;
        train) override=PRECISEGEN_TRAIN_PYTHON; python_bin="$PWD/.venv-train/bin/python" ;;
        *) echo "Expected inference or train" >&2; return 2 ;;
    esac
    if [[ -n ${!override:-} ]]; then
        python_bin=${!override}
    fi
    if ! command -v "$python_bin" >/dev/null || ! "$python_bin" -V >/dev/null 2>&1; then
        echo "Cannot run $python_bin. Run bash tools/setup/env.sh $mode or set $override to a working Python executable with the required packages." >&2
        return 1
    fi
}
