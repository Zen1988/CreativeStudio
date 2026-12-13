"""Shared startup for the desktop shortcut and the isolated ComfyUI add-on."""
import argparse
import sys
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser


def data_id(path):
    return hashlib.sha256(os.path.normcase(str(Path(path).resolve())).encode()).hexdigest()[:20]


def health(url):
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def comfy_available(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/queue", timeout=2) as response:
            result = json.load(response)
            return "queue_running" in result and "queue_pending" in result
    except (OSError, ValueError):
        return False


def ensure_studio(repo, config_path, data_path, port=8767):
    repo, config_path, data_path = Path(repo).resolve(), Path(config_path).resolve(), Path(data_path).resolve()
    url = f"http://127.0.0.1:{port}"
    existing = health(url)
    if existing:
        if existing.get("service") != "creative-studio" or existing.get("data_id") != data_id(data_path):
            raise RuntimeError("This Studio port belongs to another data directory. No second worker was started.")
        return url
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    python = Path(sys.executable)
    if not python.is_file():
        raise ValueError("Configured Studio Python executable does not exist.")
    log_dir = data_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "studio.log").open("ab") as log:
        process = subprocess.Popen([str(python), "-B", "-m", "studio", "--config", str(config_path),
                                    "--data", str(data_path), "--port", str(port)], cwd=repo,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    pid_path = data_path / "server.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        existing = health(url)
        if existing and existing.get("service") == "creative-studio" and existing.get("data_id") == data_id(data_path):
            if process.poll() is None:
                pid_path.write_text(str(process.pid), encoding="ascii")
            return url
        if process.poll() is not None:
            # A simultaneous launcher may have won the data-directory lock.
            time.sleep(.2)
            existing = health(url)
            if existing and existing.get("data_id") == data_id(data_path):
                return url
            raise RuntimeError(f"Studio did not start. Read {log_dir / 'studio.log'}")
        time.sleep(.2)
    raise RuntimeError(f"Studio is still starting. Read {log_dir / 'studio.log'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--start-comfy", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if args.start_comfy and not comfy_available(config.get("comfy_url", "http://127.0.0.1:8188")):
        executable = Path(config.get("comfy_desktop", r"C:\Program Files\Comfy Desktop\Comfy Desktop.exe"))
        if not executable.is_file():
            print("Start ComfyUI separately. Studio will wait for the API.")
        else:
            subprocess.Popen([str(executable)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    url = ensure_studio(Path(__file__).resolve().parents[1], config_path, args.data, args.port)
    print("Creative Studio:", url, flush=True)
    if args.open:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
