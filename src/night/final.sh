#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
out=work/final_eval
case "${1:-start}" in
  start)
    if [[ ! -x .venv/bin/python || ! -f work/confirm/plan.json || ! -f work/night/plan.json ]]; then
      echo 'Нужна исходная папка проекта с .venv, work/night и work/confirm'
      exit 1
    fi
    if tmux has-session -t '=bionne-final' 2>/dev/null || ! flock -n work/queue.lock true; then
      echo 'Уже запущена другая очередь'
      exit 1
    fi
    .venv/bin/python -c 'from night.main import gpu,check_gpu; check_gpu(gpu(),starting=True)'
    mkdir -p "$out"
    date -Is >> "$out/queue.log"
    tmux new-session -d -s bionne-final -c "$PWD" "bash night/final.sh foreground"
    echo 'Проверка в tmux. Журнал в work/final_eval/queue.log' ;;
  foreground)
    .venv/bin/python -u -m night.final 2>&1 | tee -a "$out/queue.log" ;;
  status)
    if [[ -f "$out/status.json" ]]; then cat "$out/status.json"; echo; fi
    tail -n 12 "$out/queue.log" ;;
  *) echo 'bash night/final.sh [start|status]'; exit 2 ;;
esac
