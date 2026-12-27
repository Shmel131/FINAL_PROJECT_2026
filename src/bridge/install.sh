#!/usr/bin/env bash
# Optional recovery for a fresh directory only. No writes to the earlier project.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p work
for item in work .venv work/models work/data; do
    if [[ -L "$item" ]]; then echo "Остановлено. $item — ссылка на старый проект."; exit 1; fi
done
if [[ -d work/bridge || -d work/bridge_smoke ]]; then
    echo 'В этом каталоге уже есть эксперимент. Для продолжения используй start.'
    exit 1
fi
if [[ ! -e work/.bridge_install ]]; then
    for item in .venv work/models work/data; do
        if [[ -e "$item" ]]; then echo "Остановлено. Путь уже занят: $item"; exit 1; fi
    done
fi
python3 - <<'PY'
import shutil,sys
if sys.version_info[:2] not in ((3,11),(3,12)):
    sys.exit('Нужен Python 3.11 или 3.12.')
if shutil.disk_usage('work').free < 20*2**30:
    sys.exit('Для установки с нуля оставь 20 ГиБ. Если сохранилась прежняя папка, используй обычный запуск.')
PY
touch work/.bridge_install
python3 -m venv .venv
export PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=5 TMPDIR="$PWD/work"
py=.venv/bin/python
"$py" -m pip install 'torch==2.7.1+cu118' --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" -u - <<'PY'
import core, train
from bridge.protocol import spec_for
core.download_dataset(train.DATA,('train','dev'))
for tiny in (False,True):
    train.fetch_models(tiny)
print('Проверено, запланировано обучений',len(spec_for()['jobs']))
PY
echo 'Готово. Теперь проверь лимит 200 Вт и запусти smoke и start.'
