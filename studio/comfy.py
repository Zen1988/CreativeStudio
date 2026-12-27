"""ComfyUI requests with explicit submission reconciliation and no silent retry."""

import json
import time
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from studio.atomic_write import atomic_write_json


class Pending(Exception):
    pass


class Uncertain(Exception):
    pass


class Client:
    director_run = False
    recovery_id = None
    def __init__(self, url: str = "http://127.0.0.1:8188") -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("This local prototype requires a loopback ComfyUI server.")
        self.url = url.rstrip("/")

    def request(self, path: str, data=None, timeout: int = 30):
        request = urllib.request.Request(self.url + path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            # ComfyUI /free and /history acknowledge success with an empty 200.
            if not body.strip() and path in {"/free", "/history"}:
                return {}
            try:
                return json.loads(body)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(
                    f"ComfyUI {path} returned invalid JSON (HTTP {response.status}, "
                    f"{response.headers.get('Content-Type', 'unknown content type')}). "
                    "Check the configured ComfyUI URL and server log."
                ) from exc

    def idle(self, job_id: str = "") -> bool:
        queue = self.request("/queue")
        return not any(item[1] != job_id for item in queue.get("queue_running", []) + queue.get("queue_pending", []))

    def graph(self, job_id: str, graph: dict, directory: Path, *, after_prompt=None) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "outputs.json"
        missing = directory / "missing.json"
        if self.director_run and receipt.exists():
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved["prompt_id"] != job_id or saved["graph"] != graph:
                raise Uncertain("Saved output belongs to a different workflow.")
            return saved["outputs"]
        history = self.request("/history/" + urllib.parse.quote(job_id))
        if job_id in history:
            item = history[job_id]
            status = item.get("status", {})
            if status.get("status_str") in {"error", "failed"}:
                messages = status.get('messages', [])
                errors = [value for event, value in messages if event == 'execution_error' and isinstance(value, dict)]
                if errors:
                    error = errors[-1]
                    detail = f"{error.get('node_type', 'Node')} ({error.get('node_id', '?')}): {error.get('exception_message', error.get('exception_type', 'Execution error'))}"
                else:
                    detail = json.dumps(messages, ensure_ascii=False)[-3000:]
                raise ValueError("ComfyUI execution failed: " + detail)
            if status.get("completed") or status.get("status_str") == "success":
                if self.director_run:
                    atomic_write_json(str(receipt), {"prompt_id":job_id, "graph":graph,
                                                       "outputs":item.get("outputs", {})})
                return item.get("outputs", {})
            raise Pending("ComfyUI is still executing this job.")
        queue = self.request("/queue")
        queued = queue.get("queue_running", []) + queue.get("queue_pending", [])
        if self.director_run and queued:
            missing.unlink(missing_ok=True)
        if any(item[1] == job_id for item in queued):
            raise Pending("Waiting for the already-submitted ComfyUI job.")
        marker = directory / "submission.json"
        submission = {"prompt_id": job_id, "graph": graph}
        if marker.exists() and not self.director_run:
            raise Uncertain("Submission has no queue/history record. Check ComfyUI before explicitly resolving this job; it will not be resubmitted automatically.")
        # A Director reference pass can wait directly behind its own in-flight video.
        # Never preempt it or enqueue behind an unrelated or additional job.
        same_parent=(self.director_run and after_prompt and len(queued)==1 and
                     queued[0][1]==after_prompt and not queue.get("queue_pending") and not marker.exists())
        if queued and not same_parent:
            raise Pending("Another ComfyUI job is active; GPU work is serialized.")
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved.get("prompt_id") != job_id or saved.get("graph") != graph:
                raise Uncertain("The submitted workflow differs from the saved take. Check the job files.")
            if saved.get("incompatible"):
                raise Uncertain("ComfyUI returned a different prompt ID. Check its queue before proceeding.")
            if saved.get("replayed") and saved.get("recovery_id") == self.recovery_id:
                raise Uncertain("The recovered render disappeared again. Verify ComfyUI before resuming.")
            # Require two clean observations separated in time. Never replay on
            # an unreachable server, malformed response, or an occupied queue.
            if history != {} or queue.get("queue_running") != [] or queue.get("queue_pending") != []:
                raise Uncertain("Could not verify that this render is absent from ComfyUI.")
            if not missing.exists():
                atomic_write_json(str(missing), {"observed":time.time()})
            if time.time() - json.loads(missing.read_text(encoding="utf-8"))["observed"] < 12:
                raise Pending("Rechecking the missing director render.")
            submission.update(replayed=True, recovery_id=self.recovery_id)
            missing.unlink()
        atomic_write_json(str(marker), submission)
        try:
            result = self.request("/prompt", {"prompt": graph, "prompt_id": job_id,
                                  "client_id": "creative_studio", "extra_data": {"studio_job_id": job_id}})
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                details = exc.read().decode("utf-8", errors="replace")
                marker.unlink()
                raise ValueError("ComfyUI rejected this workflow before rendering: " + details[-3000:]) from exc
            if self.director_run:
                raise Pending("Checking the director submission.") from exc
            raise Uncertain("Prompt submission response failed; reconciliation required.") from exc
        except (OSError, TimeoutError) as exc:
            if self.director_run:
                raise Pending("Checking the director submission.") from exc
            raise Uncertain("Prompt submission response was lost; reconciliation required.") from exc
        if result.get("node_errors") or result.get("error"):
            marker.unlink()
            raise ValueError("Workflow validation failed: " + json.dumps(result))
        if result.get("prompt_id") != job_id:
            if self.director_run:
                atomic_write_json(str(marker), {**submission, "incompatible":True})
            raise Uncertain("ComfyUI did not honor the persisted prompt ID. Use a compatible ComfyUI version.")
        raise Pending("Submitted to ComfyUI; polling by persisted prompt ID.")

    def download(self, output: dict, destination: Path) -> None:
        if not output.get("filename") or output.get("type", "output") not in {"output", "temp", "input"}:
            raise ValueError("Invalid ComfyUI media descriptor.")
        query = urllib.parse.urlencode({"filename": output["filename"], "subfolder": output.get("subfolder", ""), "type": output.get("type", "output")})
        with urllib.request.urlopen(self.url + "/view?" + query, timeout=60) as response:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            with temporary.open("wb") as target:
                while block := response.read(1024 * 1024):
                    target.write(block)
            temporary.replace(destination)


def outputs_of(outputs: dict, kinds: tuple) -> list:
    media = []
    for value in outputs.values():
        for kind in kinds:
            media.extend(item for item in value.get(kind, []) if isinstance(item, dict) and item.get("filename"))
    return media
