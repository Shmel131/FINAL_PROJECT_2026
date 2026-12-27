#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
if [[ ! -x "$py" || ! -f work/runs/joint_42/best.pt ]]; then
  echo 'Нужна прежняя папка проекта с .venv и work/runs. Проверь pwd и ls work/runs.'
  exit 1
fi
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
out=work/night
session=bionne-night
flags=()
prefix=""
budget=12
mode=auto
if [[ ${1:-} == confirm ]]; then
  shift
  out=work/confirm
  session=bionne-confirm
  flags=(--confirm)
  prefix="confirm "
  budget=4
  mode=2
fi
mkdir -p "$out"
case "${1:-start}" in
  status)
    cat "$out/status.json"
    echo
    tail -n 12 "$out/queue.log" ;;
  pack) "$py" -m night.main pack "${flags[@]}" ;;
  stop) touch "$out/STOP"; echo 'Запрошена остановка после текущей эпохи.' ;;
  smoke) "$py" -m night.main run "${flags[@]}" --smoke --workers 2 --hours 1 ;;
  start)
    hours="${2:-$budget}"
    workers="${3:-$mode}"
    [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ && "$workers" =~ ^(1|2|auto)$ ]] || exit 2
    if tmux has-session -t "=$session" 2>/dev/null; then echo "$session уже запущена"; exit 1; fi
    if ! flock -n work/queue.lock true; then echo 'Другая очередь уже работает'; exit 1; fi
    "$py" -c 'from night.main import gpu,check_gpu; check_gpu(gpu(),starting=True)'
    date -Is >>"$out/queue.log"
    tmux new-session -d -s "$session" -c "$PWD" "bash night/start.sh ${prefix}foreground $hours $workers"
    echo "Сессия $session создана. Проверь tail -f $out/queue.log" ;;
  foreground)
    "$py" -m night.main run "${flags[@]}" --hours "$2" --workers "$3" 2>&1 | tee -a "$out/queue.log" ;;
  *) echo 'bash night/start.sh [confirm] [start ЧАСЫ auto|status|stop|pack|smoke]'; exit 2 ;;
esac
