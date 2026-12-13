"""OS-held lock: only one production worker may own a data directory."""

import os
from pathlib import Path


class InstanceLock:
    def __init__(self, root):
        self.path = Path(root).resolve() / ".studio.lock"
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise ValueError("Another Studio process already owns this data directory.") from exc
        return self

    def __exit__(self, *args):
        if self.handle:
            self.handle.close()
