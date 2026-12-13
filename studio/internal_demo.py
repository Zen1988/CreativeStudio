"""Browser fixture only: simulated generators, separate data, no GPU or personal input."""

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path
import secrets
import sys
import threading

from PIL import Image

from .instance import InstanceLock
from .server import make_handler
from .service import Studio
from .store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_studio_production import FakeEngine, STORY
    with InstanceLock(args.data):
        store = Store(args.data)
        studio = Studio(store, FakeEngine(store.root))
        if not store.list():
            project = studio.create({"title": "INTERNAL DEMO — simulated generation", "story": STORY, "mode": "dialogue"})
            studio.command(project["id"], {"action": "analyze", "revision": project["revision"]})
            studio.tick()
        token = secrets.token_urlsafe(32)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(studio, token))
        stopped = threading.Event()

        def worker():
            while not stopped.wait(1):
                studio.tick()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        print(f"[Creative Studio] INTERNAL DEMO ONLY http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stopped.set()
            server.server_close()


if __name__ == "__main__":
    main()
