#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
out=work/cv
session=bionne-cv
if [[ ! -x "$py" || ! -f work/data/train/.complete || ! -f night/worker.py ]]; then
    echo "Нужен прежний каталог проекта вместе с окружением, кодом night и данными."
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
case "${1:-start}" in
  start)
    hours="${2:-48}"
    workers="${3:-2}"
    [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ && "$workers" =~ ^(1|2)$ ]] || exit 2
    if tmux has-session -t "=$session" 2>/dev/null || ! flock -n work/queue.lock true; then
        echo "Очередь уже работает. Проверь bash crossval/start.sh status"
        exit 1
    fi
    if [[ -f "$out/results.zip" && -f "$out/status.json" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open("work/cv/status.json"))["state"] != "complete")'; then
        echo "Всё уже посчитано. Файл work/cv/results.zip"
        exit 0
    fi
    "$py" -m crossval.main check --hours "$hours" --workers "$workers"
    mkdir -p "$out"
    date -Is >>"$out/queue.log"
    tmux new-session -d -s "$session" -c "$PWD" "bash crossval/start.sh foreground $hours $workers"
    echo "Сессия bionne-cv запущена. См. tail -f work/cv/queue.log" ;;
  foreground)
    "$py" -m crossval.main run --hours "$2" --workers "$3" 2>&1 | tee -a "$out/queue.log" ;;
  status)
    if [[ -f "$out/status.json" ]]; then cat "$out/status.json"; echo; fi
    if [[ -f "$out/queue.log" ]]; then tail -n 12 "$out/queue.log"; fi
    if ! tmux has-session -t "=$session" 2>/dev/null; then echo 'Активной сессии bionne-cv нет'; fi ;;
  stop)
    if tmux has-session -t "=$session" 2>/dev/null; then
        touch "$out/STOP"
        echo 'Запрошена пауза после текущих эпох.'
    else
        echo 'Очередь CV не запущена.'
    fi ;;
  smoke) "$py" -m crossval.main run --smoke --hours 1 ;;
  plan|pack) "$py" -m crossval.main "$1" ;;
  *) echo "bash crossval/start.sh [start ЧАСЫ ПРОЦЕССЫ|status|stop|pack|plan|smoke]"; exit 2 ;;
esac
