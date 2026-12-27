#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
session=bionne-finish
root=work/finish
mode=${1:-status}
if (( $# > 1 )); then echo 'Очередь фиксирована на 3 процесса. Второй аргумент не нужен.'; exit 2; fi
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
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
    print('%s | %s/%s | %s | %s' % (s['state'], s.get('completed',0), s.get('total',0), s.get('active') or '—', s['utc']))
    print('Этап',s.get('phase','—'),'| процессов', s.get('workers',0))
    if (p/'selection.json').exists():
        choice=json.loads((p/'selection.json').read_text())
        print('Выбор по CV',choice['selected'],'| полных повторов',len(choice['complete_seeds']))
    if (p/'final/evaluation.json').exists():
        result=json.loads((p/'final/evaluation.json').read_text())
        for row in result['models']:
            print('test',row['family'],'Macro-F1 %.5f | Micro-F1 %.5f' % (row['macro_f1'],row['micro_f1']))
    if s.get('rough_hours_left') is not None and s['state']=='running':
        print('Примерно до конца текущего этапа',s['rough_hours_left'],'ч')
    if s.get('error'): print(s['error'])
if (p/'results.zip').is_file():
    with zipfile.ZipFile(p/'results.zip') as z:
        d = json.loads(z.read('status.json'))
        print('Архив', (p/'results.zip').absolute(), '|', d['state'], d.get('completed',0),'из',d.get('total',0))
        if 'report.json' in z.namelist():
            r = json.loads(z.read('report.json'))
            print('Сводка по',len(r['complete_seeds']),'seed. Задач в сводке',r['n_jobs'])
PY
    if [[ -f "$root/queue.log" ]]; then tail -n 8 "$root/queue.log"; fi
}
case "$mode" in
    status) show_status; exit 0 ;;
    log) exec tail -n 25 -f "$root/queue.log" ;;
    finalize)
        live || die 'Сначала запусти очередь.'
        [[ -e "$root/report.json" && ! -e "$root/selection.json" ]] || die 'Нужен полный блок CV до фиксации выбора.'
        touch "$root/FINALIZE"
        echo 'После текущих задач будет использован последний полный блок CV.'
        exit 0 ;;
    stop)
        live || die 'Сессия сейчас не работает. Проверь status.'
        touch "$root/STOP"
        echo 'Запрошена пауза. Дождись paused в status и завершения сессии.'
        exit 0 ;;
    start|smoke|check|foreground|cpu|pack|plan|selftest) ;;
    *) die 'Команды: smoke, start, status, log, stop, finalize, pack, check, plan, selftest, cpu' ;;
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
        if [[ ! -e "$rel" && ! -L "$rel" ]]; then ln -s -- "$(realpath -- "$old/$rel")" "$rel"; fi
    done
fi
available "$PWD" || die 'Проверь ссылки на старую папку: ls -ld .venv work/data work/models'
py="$PWD/.venv/bin/python"
case "$mode" in
    check|plan|pack) exec "$py" -u -m finish.main "$mode" ;;
    cpu) exec "$py" -u -m finish.main run --smoke --cpu ;;
    selftest) exec "$py" -u -m unittest -v finish.tests ;;
    smoke)
        "$py" -u -m finish.main run --smoke
        "$py" -c 'import json,sys;sys.exit(json.load(open("work/finish_smoke/status.json"))["state"]!="complete")' ;;
    start)
        "$py" -u -m finish.main check
        mkdir -p "$root"
        if [[ -e "$root/status.json" && -f "$root/results.zip" ]] && python3 - "$root" <<'PY'
import sys, zipfile, json
with zipfile.ZipFile(sys.argv[1]+'/results.zip') as z:
    sys.exit(0 if json.loads(z.read('status.json'))['state']=='complete' else 1)
PY
        then show_status; exit 0; fi
        rm -f -- "$root/STOP"
        tmux new-session -d -s "$session" -c "$PWD" "bash finish/start.sh foreground"
        echo "Очередь запущена в tmux. Проверка: bash $PWD/finish/start.sh status"
        ;;
    foreground)
        mkdir -p "$root"
        export FINISH_TMUX=1
        exec "$py" -u -m finish.main run >>"$root/queue.log" 2>&1
        ;;
esac
