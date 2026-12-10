#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

has_python_deps() {
  python3 - <<'PY'
from pathlib import Path
import tomllib

req = Path("requirements.txt")
if req.is_file():
    for raw in req.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            raise SystemExit(0)

pp = Path("pyproject.toml")
if pp.is_file():
    try:
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
    except Exception:
        raise SystemExit(0)
    deps = (data.get("project") or {}).get("dependencies") or []
    if any(str(item).strip() for item in deps):
        raise SystemExit(0)
    poetry_deps = ((data.get("tool") or {}).get("poetry") or {}).get("dependencies") or {}
    if any(str(k).lower() != "python" for k in poetry_deps):
        raise SystemExit(0)

raise SystemExit(1)
PY
}

if [ -f requirements.txt ] || [ -f pyproject.toml ]; then
  if ! has_python_deps; then
    printf '纯标准库 Python 工程（零第三方依赖），无需创建 .venv 或安装依赖，可直接使用 python3（PYTHONPATH=src）运行\n'
  elif [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 .venv 2>/dev/null || uv venv .venv
    elif command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv .venv
    else
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
      uv venv --python 3.12 .venv 2>/dev/null || uv venv .venv
    fi
    if command -v uv >/dev/null 2>&1; then
      if [ -f requirements.txt ]; then
        uv pip install --python .venv/bin/python -r requirements.txt
      elif [ -f pyproject.toml ] && grep -q '^\[build-system\]' pyproject.toml; then
        uv pip install --python .venv/bin/python -e .
      fi
    else
      .venv/bin/python -m pip install --upgrade pip
      if [ -f requirements.txt ]; then
        .venv/bin/python -m pip install -r requirements.txt
      elif [ -f pyproject.toml ] && grep -q '^\[build-system\]' pyproject.toml; then
        .venv/bin/python -m pip install -e .
      fi
    fi
    printf '本地 Python 环境已就绪：%s\n' "$ROOT/.venv"
  else
    printf '本地 Python 环境已就绪：%s\n' "$ROOT/.venv"
  fi
fi

if [ -f package.json ] && [ ! -d node_modules ]; then
  if [ -f package-lock.json ]; then
    npm ci
  else
    npm install
  fi
fi
