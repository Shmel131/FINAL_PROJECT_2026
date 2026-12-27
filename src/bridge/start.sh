#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
session=bionne-bridge
root=work/bridge
mode=${1:-status}
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
die() { echo "$*" >&2; exit 1; }
live() { command -v tmux >/dev/null && tmux has-session -t "=$session" 2>/dev/null; }
show_status() {
    if live; then echo "Сессия $session работает"; else echo "Сессия $session не запущена"; fi
    python3 - "$root" <<'PY'
import json, sys, zipfile
from pathlib import Path
p = Path(sys.argv[1])
if (p/'status.json').exists():
    s = json.loads((p/'status.json').read_text())
    print('%s | %s/%s | %s | %s' % (s['state'], s['completed'], s['total'], s.get('job') or '—', s['utc']))
    if s.get('rough_hours_left') is not None and s['state']=='running':
        print('Примерно осталось',s['rough_hours_left'],'ч')
    if s.get('error'): print(s['error'])
if (p/'results.zip').is_file():
    with zipfile.ZipFile(p/'results.zip') as z:
        d = json.loads(z.read('status.json'))
        print('Архив', (p/'results.zip').absolute(), '|', d['state'], d['completed'],'из',d['total'])
        if 'report.json' in z.namelist():
            r = json.loads(z.read('report.json'))
            print('Сводка по',len(r['complete_seeds']),'seed. Задач в сводке',r['n_jobs'])
PY
    if [[ -f "$root/queue.log" ]]; then tail -n 8 "$root/queue.log"; fi
}
case "$mode" in
    status) show_status; exit 0 ;;
    log) exec tail -n 25 -f "$root/queue.log" ;;
    stop)
        live || die 'Сессия сейчас не работает. Проверь status.'
        touch "$root/STOP"
        echo 'Запрошена пауза. Дождись paused в status и завершения сессии.'
        exit 0 ;;
    start|smoke|check|foreground|cpu|pack|plan|test) ;;
    *) die 'Команды: smoke, start, status, log, stop, pack, check, plan, test, cpu' ;;
esac
if [[ "$mode" == start ]]; then
    command -v tmux >/dev/null || die 'Установи tmux: sudo apt install -y tmux'
    if live; then show_status; exit 0; fi
fi
if [[ "$mode" == pack ]] && live; then
    echo 'Архив обновляется автоматически. Его можно копировать без остановки очереди.'
    show_status
    exit 0
fi
mkdir -p work
available() {
    [[ -x "$1/.venv/bin/python" && -f "$1/work/data/annotation.conf" &&
       -f "$1/work/models/rubert-base-cased/pytorch_model.bin" &&
       -f "$1/work/models/rubert-tiny2/model.safetensors" ]]
}
if ! available "$PWD"; then
    # Reuse cached inputs only when the caller explicitly selects a directory.
    old=${BIONNE_BASE:-}
    if [[ -z "$old" ]] || ! available "$old"; then
        echo 'Нужны окружение и данные. В каталоге src выполни bash finish/install.sh.' >&2
        echo 'Для готового окружения задай BIONNE_BASE с полным путём к каталогу с .venv и work/.' >&2
        exit 1
    fi
    old=$(cd -- "$old" && pwd -P)
    echo "Использую окружение, корпус и модели из $old"
    for rel in .venv work/data work/models; do
        if [[ ! -e "$rel" && ! -L "$rel" ]]; then ln -s -- "$old/$rel" "$rel"; fi
    done
fi
available "$PWD" || die 'Проверь ссылки на старую папку: ls -ld .venv work/data work/models'
py="$PWD/.venv/bin/python"
case "$mode" in
    check|plan|pack) exec "$py" -u -m bridge.main "$mode" ;;
    cpu) exec "$py" -u -m bridge.main run --smoke --cpu ;;
    test) exec "$py" -u -m unittest -v bridge.test_bridge ;;
    smoke) exec "$py" -u -m bridge.main run --smoke ;;
    start)
        "$py" -u -m bridge.main check
        mkdir -p "$root"
        if [[ -e "$root/status.json" && -f "$root/results.zip" ]] && python3 - "$root" <<'PY'
import sys, zipfile, json
with zipfile.ZipFile(sys.argv[1]+'/results.zip') as z:
    sys.exit(0 if json.loads(z.read('status.json'))['state']=='complete' else 1)
PY
        then show_status; exit 0; fi
        rm -f -- "$root/STOP"
        tmux new-session -d -s "$session" -c "$PWD" 'bash bridge/start.sh foreground'
        echo "Очередь запущена в tmux. Проверка: bash $PWD/bridge/start.sh status"
        ;;
    foreground)
        mkdir -p "$root"
        export BRIDGE_LAUNCHED=1
        exec "$py" -u -m bridge.main run >>"$root/queue.log" 2>&1
        ;;
esac
