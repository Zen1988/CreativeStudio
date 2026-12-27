"""Loopback-only control panel; rendering runs outside HTTP request lifetimes."""

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import re
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qs, urlparse

from . import bible
from .engine import LiveEngine
from .instance import InstanceLock
from .media import run
from .service import Studio
from .store import Conflict, Store
from .startup import DEFAULT_PORT, data_id, comfy_available


def make_handler(studio: Studio, token: str):
    static = Path(__file__).parent / "web"

    class Handler(BaseHTTPRequestHandler):
        def valid_host(self):
            try:
                parsed = urlparse("//" + self.headers.get("Host", ""))
                return parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port == self.server.server_port
            except ValueError:
                return False

        def log_message(self, format, *args):
            # Avoid leaking capability tokens from media URLs into logs.
            pass

        def send_json(self, value, code=200):
            data = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            query = parse_qs(urlparse(self.path).query)
            supplied = self.headers.get("X-Studio-Token", "") or query.get("token", [""])[0]
            return hmac.compare_digest(supplied, token)

        def send_media(self, path):
            size = path.stat().st_size
            start, end, partial = 0, size-1, False
            requested = self.headers.get('Range')
            if requested:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested.strip())
                if match and any(match.groups()):
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size-1) if last else size-1
                    else:
                        start = max(0, size-int(last))
                    partial = True
                if not partial or start > end or start >= size:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(max(0, end-start+1)))
            self.send_header('Cache-Control', 'private, no-store')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            with path.open('rb') as source:
                source.seek(start)
                remaining = end-start+1
                while remaining > 0:
                    data = source.read(min(1024*1024, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

        def do_GET(self):
            try:
                if not self.valid_host():
                    return self.send_json({"error": "Invalid local host"}, 403)
                parsed = urlparse(self.path)
                if parsed.path == "/api/health":
                    return self.send_json({"service": "creative-studio", "data_id": data_id(studio.store.root)})
                if parsed.path == "/film-bible.docx":
                    return self.send_media(static/"film-bible.docx")
                if parsed.path == "/mirror-ending-18s.rtf":
                    return self.send_media(static.parents[1]/"examples"/"mirror-ending-18s.rtf")
                if parsed.path in {"/", "/app.js", "/style.css", "/ChatGPT-Project-Instructions.md"}:
                    name = "index.html" if parsed.path == "/" else parsed.path[1:]
                    data = (static / name).read_bytes().replace(b"TOKEN_PLACEHOLDER", token.encode())
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "text/plain")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if not self.authorized():
                    return self.send_json({"error": "Unauthorized"}, 403)
                if parsed.path == "/api/connection":
                    connected = comfy_available(studio.engine.config.get("comfy_url", "http://127.0.0.1:8188"))
                    return self.send_json({"connected": connected})
                if parsed.path == "/api/setup":
                    from .preflight import check
                    return self.send_json(check(studio.engine.config))
                query = parse_qs(parsed.query)
                if parsed.path == "/api/projects":
                    return self.send_json(studio.store.list())
                if parsed.path == "/api/project":
                    return self.send_json(studio.status(query["id"][0]))
                if parsed.path == "/api/voices":
                    from . import platform_utils
                    if platform_utils.is_macos():
                        return self.send_json({"voices": platform_utils.list_macos_voices()})
                    if platform_utils.is_windows():
                        result = run(["powershell.exe", "-NoProfile", "-File", str(Path(__file__).parent / "speech.ps1"), "-Voice", "__list__"])
                        return self.send_json({"voices": [line.strip() for line in result.splitlines() if line.strip()]})
                    return self.send_json({"voices": []})
                if parsed.path == "/api/director-models":
                    from .director import models
                    return self.send_json({key:list(items) for key,items in models(studio.engine).items()})
                if parsed.path == "/api/media":
                    project = query["project"][0]
                    root = studio.project_root(project).resolve()
                    path = Path(query["path"][0]).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise ValueError("Media path is outside this project.")
                    if path.suffix.lower() not in {".png", ".jpg", ".wav", ".mp3", ".mp4", ".webm", ".json"}:
                        raise ValueError("Unsupported preview type.")
                    return self.send_media(path)
                self.send_json({"error": "Not found"}, 404)
            except (ValueError, KeyError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except (ConnectionResetError, BrokenPipeError):
                pass
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)

        def do_POST(self):
            if not self.valid_host():
                return self.send_json({"error": "Invalid local host"}, 403)
            if not self.authorized():
                return self.send_json({"error": "Unauthorized"}, 403)
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                return self.send_json({"error": "Cross-origin writes are disabled"}, 403)
            try:
                path = urlparse(self.path).path
                length = int(self.headers.get("Content-Length", "0"))
                if path in {"/api/bible-preview","/api/create-bible"}:
                    size = int(self.headers.get("X-Metadata-Length","0"))
                    if not 0<=size<=2_000_000 or not 0<length-size<=bible.LIMIT:
                        raise ValueError("Choose a bible file up to 32 MB.")
                    metadata = json.loads(self.rfile.read(size)) if size else {}
                    parsed = bible.parse(self.rfile.read(length-size))
                    if path == "/api/bible-preview":
                        return self.send_json(bible.preview(parsed))
                    if not isinstance(metadata,dict):
                        raise ValueError("Invalid production metadata.")
                    return self.send_json({"project":studio.create(metadata,parsed)},201)
                if length <= 0 or length > 2_000_000:
                    raise ValueError("JSON request size is invalid.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Request must be a JSON object.")
                if path == "/api/create":
                    return self.send_json({"project": studio.create(data)}, 201)
                if path == "/api/director-chat":
                    from . import director_chat
                    project = studio.store.get(data["project_id"])
                    reply = director_chat.route(studio.engine.config, project, data.get("instruction"))
                    return self.send_json(reply)
                if path == "/api/command":
                    return self.send_json(studio.command(data["project_id"], data))
                if path == "/api/resolve":
                    job = studio.store.job(data["job_id"])
                    if job["status"] != "uncertain" or data.get("confirmed_not_running") is not True:
                        raise ValueError("Check that the remote/subprocess work is no longer running, then explicitly confirm.")
                    studio.store.finish(job["id"], "cancelled", error="User reconciled the uncertain job; no automatic resubmission.")
                    return self.send_json({"ok": True})
                if path == "/api/reconcile":
                    studio.store.reconcile(data["job_id"])
                    return self.send_json({"ok": True})
                self.send_json({"error": "Not found"}, 404)
            except Conflict as exc:
                self.send_json({"error": str(exc)}, 409)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Creative Studio internal-test prototype")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", default="studio_data")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    with InstanceLock(args.data):
        serve(args)


class StudioHTTPServer(ThreadingHTTPServer):
    # The cast gallery can request several rows at once on the loopback socket.
    request_queue_size = 64


def serve(args):
    store = Store(args.data)
    engine = LiveEngine(store.root, json.loads(Path(args.config).read_text(encoding="utf-8")))
    studio = Studio(store, engine)
    token = secrets.token_urlsafe(32)
    server = StudioHTTPServer(("127.0.0.1", args.port), make_handler(studio, token))
    stopped = threading.Event()

    def worker():
        while not stopped.is_set():
            try:
                # Keep durable jobs waiting when ComfyUI closes or is starting.
                # Offline startup must not convert an entire queue to failures.
                if comfy_available(engine.client.url):
                    studio.tick()
            except Exception as exc:
                print(f"[Creative Studio] Worker error: {exc}", flush=True)
            stopped.wait(1)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    print(f"[Creative Studio] Open http://127.0.0.1:{args.port}. Data: {store.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopped.set()
        server.server_close()


if __name__ == "__main__":
    main()
