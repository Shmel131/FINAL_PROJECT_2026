#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
if [[ ! -x .venv/bin/python ]]; then
    echo "Сначала выполни bash setup.sh"
    exit 1
fi
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
{
    date -Is
    .venv/bin/python -u run.py train "$@"
} 2>&1 | tee -a work/queue.log
