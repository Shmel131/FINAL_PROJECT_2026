#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then echo "Сначала выполни bash setup.sh"; exit 1; fi
if tmux has-session -t '=bionne' 2>/dev/null; then echo 'Сессия bionne уже работает'; exit 1; fi
mkdir -p work
case "${1:-5}" in
    1|2|3|4|5) stage="${1:-5}" ;;
    *) echo "bash start.sh [1-5]"; exit 1 ;;
esac
tmux new-session -d -s bionne -c "$PWD" "bash queue.sh --through $stage"
echo "Очередь отправлена в tmux. Проверь tail -f work/queue.log"
