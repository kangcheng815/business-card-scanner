#!/bin/sh
# for linux/NAS, using python without Docker. python>3.11
# using RapidOCR
set -e
cd "$(dirname "$0")"

VENV=.venv-linux                 # 和 Windows 的 .venv 分開，整個資料夾在兩邊複製來複製去都不會互相弄壞
MARK="$VENV/installed-2.ok"      # 數字和 start.bat 一樣：requirements.txt 改了就加一

if [ ! -f "$MARK" ]; then
  echo "First-time setup: installing python packages, which may take 3-10 minutes..."
  PY=""
  for c in python3.11 python3.12 python3.13 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
      PY="$c"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "cannot find Python 3.11 or higher. It is recommended to use Docker on NAS (see README 'Deploy to NAS')."
    exit 1
  fi
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -r requirements.txt -c constraints.txt
  echo ok > "$MARK"
fi

exec "$VENV/bin/python" -m app
