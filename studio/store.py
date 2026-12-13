"""Transactional project documents and persistent, single-worker jobs."""

import json
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict
from collections.abc import Iterator
import uuid


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, root: str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "studio.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, revision INTEGER, document TEXT);
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, project_id TEXT, kind TEXT, status TEXT,
                    payload TEXT, remote_id TEXT, result TEXT, error TEXT, created REAL);
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, title: str, story: str, mode: str = "dialogue", music: dict = None, initialize=None) -> Dict[str, Any]:
        if not title.strip() or not story.strip() or len(story) > 12000:
            raise ValueError("Provide a title and story of 1–12,000 characters for this prototype.")
        if mode not in {"dialogue", "silent", "music"}:
            raise ValueError("Mode must be dialogue, silent, or music.")
        project_id = uuid.uuid4().hex
        document = {"id": project_id, "title": title.strip(), "story": story, "answers": {}, "questions": [],
                    "style": "", "assets": {}, "shots": [], "plan_approved": False,
                    "storyline": [], "storyline_approved": False, "plan_history": [],
                    "paused": False, "events": [], "export": None, "mode": mode,
                    "autobuild": False, "waiting": "", "auto_ack": "",
                    "analyzed": False, "analysis_answers_hash": "",
                    "music": music or {"source": "external", "lyrics": "", "lyrics_applicable": False,
                                       "input_path": "", "generation_prompt": "", "prepared": None}}
        if initialize:
            initialize(document)
        with self.connect() as db:
            db.execute("INSERT INTO projects VALUES(?,?,?)", (project_id, 1, json.dumps(document, ensure_ascii=False)))
        return self.get(project_id)

    def list(self) -> list:
        with self.connect() as db:
            return [dict(row) for row in db.execute("""
                SELECT id, json_extract(document,'$.title') title, revision,
                    (SELECT status FROM jobs WHERE project_id=projects.id AND kind='direct'
                     ORDER BY created DESC LIMIT 1) director_status
                FROM projects ORDER BY rowid DESC""")]

    def get(self, project_id: str) -> Dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise ValueError("Project not found.")
        return {**json.loads(row["document"]), "revision": row["revision"]}

    def update(self, project_id: str, revision: int, mutate) -> Dict[str, Any]:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
            if not row or row["revision"] != revision:
                raise Conflict("Project changed. Refresh before saving.")
            document = json.loads(row["document"])
            mutate(document)
            db.execute("UPDATE projects SET revision=?,document=? WHERE id=?",
                       (revision + 1, json.dumps(document, ensure_ascii=False), project_id))
        return self.get(project_id)

    def enqueue(self, project_id: str, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.get(project_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if kind == "direct":
                version = db.execute("SELECT revision FROM projects WHERE id=?", (project_id,)).fetchone()[0]
                if version != payload["snapshot"]["revision"]:
                    raise Conflict("Refresh before directing this revision.")
                if db.execute("SELECT 1 FROM jobs WHERE project_id=? AND status IN ('queued','running','uncertain')", (project_id,)).fetchone():
                    raise Conflict("Wait for current project jobs before directing the film.")
            elif db.execute("SELECT 1 FROM jobs WHERE project_id=? AND kind='direct' AND status IN ('running','queued')", (project_id,)).fetchone():
                raise Conflict("Finish the director run before queueing other work for this project.")
            existing = db.execute("SELECT id FROM jobs WHERE project_id=? AND status='uncertain'", (project_id,)).fetchone()
            if existing:
                raise Conflict("A project job needs reconciliation before more work can be queued.")
            job_id = str(uuid.uuid4())
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                       (job_id, project_id, kind, "queued", json.dumps(payload), None, None, "", time.time()))
        return self.job(job_id)

    def job(self, job_id: str) -> Dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise ValueError("Job not found.")
        return {**dict(row), "payload": json.loads(row["payload"]), "result": json.loads(row["result"]) if row["result"] else None}

    def queue_positions(self) -> dict:
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT jobs.id FROM jobs JOIN projects ON projects.id=jobs.project_id WHERE jobs.status='queued' AND json_extract(projects.document,'$.paused')=0 ORDER BY jobs.created, jobs.rowid")]
        return {job_id: index + 1 for index, job_id in enumerate(ids)}

    def cancel_queued(self, project_id: str, job_id: str) -> None:
        with self.connect() as db:
            result = db.execute("UPDATE jobs SET status='cancelled',error='Cancelled before starting.' WHERE id=? AND project_id=? AND status='queued'", (job_id, project_id))
            if result.rowcount != 1:
                raise Conflict("Only a waiting job in this production can be removed from the queue.")

    def summaries(self, project_id: str) -> list:
        with self.connect() as db:
            return [dict(row) for row in db.execute("""
                SELECT id, kind, status, error, created, json_extract(payload,'$.target') target
                FROM jobs WHERE project_id=? ORDER BY created DESC""", (project_id,))]

    def resume_director(self, project_id, job_id, revision):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            latest = db.execute("""SELECT id,status FROM jobs WHERE project_id=? AND kind='direct'
                ORDER BY created DESC LIMIT 1""", (project_id,)).fetchone()
            if not latest or latest["id"] != job_id or latest["status"] not in ("uncertain","failed"):
                raise Conflict("Only the latest interrupted cut can be resumed.")
            if not db.execute("SELECT 1 FROM projects WHERE id=? AND revision=?", (project_id,revision)).fetchone():
                raise Conflict("Refresh before resuming this cut.")
            if db.execute("""SELECT 1 FROM jobs WHERE project_id=? AND id<>?
                    AND status IN ('queued','running','uncertain')""", (project_id,job_id)).fetchone():
                raise Conflict("Wait for other production work before resuming.")
            db.execute("UPDATE jobs SET status='queued',error='',remote_id=? WHERE id=?",
                       (str(uuid.uuid4()), job_id))
        return self.job(job_id)

    def jobs(self, project_id: str) -> list:
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM jobs WHERE project_id=? ORDER BY created DESC", (project_id,))]
        return [self.job(job_id) for job_id in ids]

    def claim(self) -> Dict[str, Any] | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT id FROM jobs WHERE status='uncertain' LIMIT 1").fetchone():
                return None
            # One GPU job across this studio instance, including after restart.
            row = db.execute("SELECT id FROM jobs WHERE status='running' ORDER BY created LIMIT 1").fetchone()
            if not row:
                row = db.execute("SELECT jobs.id FROM jobs JOIN projects ON projects.id=jobs.project_id WHERE jobs.status='queued' AND json_extract(projects.document,'$.paused')=0 ORDER BY jobs.created LIMIT 1").fetchone()
                if not row:
                    return None
                db.execute("UPDATE jobs SET status='running' WHERE id=?", (row[0],))
        return self.job(row[0])

    def checkpoint(self, job_id: str, remote_id: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE jobs SET remote_id=? WHERE id=?", (remote_id, job_id))

    def reconcile(self, job_id: str) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not job or job[0] != "uncertain":
                raise ValueError("Only an uncertain job can be reconciled.")
            if db.execute("SELECT id FROM jobs WHERE status='running'").fetchone():
                raise ValueError("Wait for the running job before reconciliation.")
            db.execute("UPDATE jobs SET status='running',error='' WHERE id=?", (job_id,))

    def finish(self, job_id: str, status: str, result: Any = None, error: str = "") -> None:
        if status not in {"completed", "failed", "uncertain", "cancelled"}:
            raise ValueError("Invalid terminal job status.")
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,result=?,error=? WHERE id=?",
                       (status, json.dumps(result, ensure_ascii=False), error, job_id))
