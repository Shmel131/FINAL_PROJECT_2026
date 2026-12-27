#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
python3 - <<'PY'
import shutil, sys
if sys.version_info[:2] not in [(3,11),(3,12)]:
    sys.exit("Используй Python 3.11 или 3.12. На Ubuntu 24.04 по умолчанию 3.12.")
free = shutil.disk_usage("work").free / 2**30
print(f"Свободно {free:.1f} GiB")
if free < (15 if __import__('pathlib').Path('.venv/bin/python').is_file() else 30):
    sys.exit("Мало места для установки и очереди. Проверь df -h .")
PY
nvidia-smi
python3 -m venv .venv
export PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=5
export TMPDIR="$PWD/work"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'torch==2.7.1+cu118' --index-url https://download.pytorch.org/whl/cu118
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -u run.py check
