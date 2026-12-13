"""Durable Studio checkpoints. Keep staging and destination on the same volume."""
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write_text(path, content, encoding="utf-8"):
    dest = Path(path).absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = NamedTemporaryFile(mode="wb", dir=dest.parent, prefix=".studio-", delete=False)
    staging_path = Path(pending.name)
    try:
        with pending:
            pending.write(content.encode(encoding))
            pending.flush()
            os.fsync(pending.fileno())
        for delay in (0.05, 0.15, 0.4, 0.8, None):
            try:
                staging_path.replace(dest)
                break
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        staging_path.unlink(missing_ok=True)


def atomic_write_json(path, value):
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")
