#!/usr/bin/env bash
set -euo pipefail

# Ensure Homebrew binaries (ffmpeg, ffprobe, python3) are on PATH even from Finder.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
# Enable CPU fallback for PyTorch ops not yet implemented on Apple Silicon MPS.
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CONFIG_PATH=""
DATA_PATH=""
PORT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --data)
      DATA_PATH="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: $0 [--config PATH] [--data PATH] [--port PORT]" >&2
      exit 2
      ;;
  esac
done

LOCAL_JSON="$SCRIPT_DIR/launch.local.json"
SYS_PYTHON="$(command -v python3 || true)"

if [[ -f "$LOCAL_JSON" && -n "$SYS_PYTHON" ]]; then
  read_local() {
    "$SYS_PYTHON" - "$LOCAL_JSON" "$REPO_ROOT" "$1" <<'PY'
import json, os, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
val = data.get(sys.argv[3])
if val is None or val == "":
    sys.exit(0)
if sys.argv[3] in ("config", "data"):
    print(os.path.join(sys.argv[2], str(val)))
else:
    print(val)
PY
  }
  if [[ -z "$CONFIG_PATH" ]]; then CONFIG_PATH="$(read_local config)"; fi
  if [[ -z "$DATA_PATH" ]]; then DATA_PATH="$(read_local data)"; fi
  if [[ -z "$PORT" ]]; then PORT="$(read_local port)"; fi
fi

PORT="${PORT:-8767}"
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "Invalid Studio launcher port: $PORT" >&2
  exit 1
fi

CONFIG_PATH="${CONFIG_PATH:-$SCRIPT_DIR/config.local.json}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/studio_data}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  if [[ "$(uname -s)" == "Darwin" && -f "$SCRIPT_DIR/config.macos.example.json" ]]; then
    cp "$SCRIPT_DIR/config.macos.example.json" "$CONFIG_PATH"
  else
    cp "$SCRIPT_DIR/config.example.json" "$CONFIG_PATH"
  fi
fi

PYTHON_PATH="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_PATH" && -n "$SYS_PYTHON" && -f "$CONFIG_PATH" ]]; then
  CONFIG_PY="$("$SYS_PYTHON" - "$CONFIG_PATH" <<'PY'
import json, sys
try:
    print(json.loads(open(sys.argv[1], encoding="utf-8").read()).get("llm_python", ""))
except Exception:
    pass
PY
)"
  if [[ -n "$CONFIG_PY" && -x "$CONFIG_PY" ]]; then
    PYTHON_PATH="$CONFIG_PY"
  fi
fi
if [[ ! -x "$PYTHON_PATH" ]]; then
  PYTHON_PATH="$SYS_PYTHON"
fi
if [[ -z "$PYTHON_PATH" || ! -x "$PYTHON_PATH" ]]; then
  echo "No Python 3 executable found. Create .venv or install Python 3.10+ first." >&2
  exit 1
fi

cd "$REPO_ROOT"
if ! "$PYTHON_PATH" -B -m studio.startup --config "$CONFIG_PATH" --data "$DATA_PATH" --port "$PORT" --start-comfy --open; then
  echo "Studio could not start. Check $DATA_PATH/logs/studio.log." >&2
  exit 1
fi
