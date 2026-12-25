"""One isolated Gemma process per live engine. No listener or shared conversation."""
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json


def read_completed(path):
    """A newly published file can be briefly locked by Windows sync or scanning."""
    for delay in (.05, .15, .35, .75, 1.5, None):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


class Session:
    """The Director calls one task at a time. Copies of its engine share this owner."""
    def __init__(self):
        self.process = self.key = None

    def release(self):
        proc,self.process = self.process,None
        if proc is None:
            return
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)

    def run(self,engine,kind,request,result,marker,log,config):
        key = (engine.config["llm_python"],config["model"],config["mmproj"],config.get("gpu_layers","auto"))
        if self.process and (self.key!=key or self.process.poll() is not None):
            self.release()
        if not self.process:
            engine.client.request("/free",{"unload_models":True,"free_memory":True})
            with (log.parent/"shared_session.log").open("ab") as output:
                self.process = subprocess.Popen([key[0],"-B","-X","utf8",str(Path(__file__).resolve())],
                    stdin=subprocess.PIPE,stdout=output,stderr=output)
            self.key = key
        proc = self.process
        ack = result.with_suffix(".done.json")
        ack.unlink(missing_ok=True)
        atomic_write_json(marker,{"pid":proc.pid,"shared":True})
        task = dict(kind=kind,request=str(request),result=str(result),log=str(log),ack=str(ack),
                    model=key[1],mmproj=key[2],gpu_layers=key[3])
        try:
            proc.stdin.write((json.dumps(task)+"\n").encode())
            proc.stdin.flush()
            start = time.monotonic()
            deadline = 1200 if kind=="plan" else 1800
            windows = result.parent/"frame_windows.json"
            stamp = windows.stat().st_mtime_ns if windows.exists() else 0
            while not ack.exists():
                if proc.poll() is not None:
                    raise ValueError("Shared Gemma process exited before completing "+kind+". See shared_session.log.")
                if windows.exists() and windows.stat().st_mtime_ns>stamp:
                    start,stamp = time.monotonic(),windows.stat().st_mtime_ns
                if time.monotonic()-start>deadline:
                    raise ValueError("Shared Gemma timed out during "+kind)
                time.sleep(.12)
            report = read_completed(ack)
            if report.get("error") or not result.exists():
                raise ValueError(("Visual review" if kind=="review" else "Local planning")+" failed: "+report.get("error","missing result"))
            return read_completed(result)
        except BaseException:
            self.release()
            raise


class Weights:
    def __init__(self,loader,projector,config,layers):
        self.loader,self.projector,self.config,self.layers = loader,projector,config,layers
        self.model = self.handler = None
        self.context = 0
        self.loads = 0

    def acquire(self,context,vision=False):
        if self.model is None or context>self.context:
            if self.model:
                self.model.close()
                self.model = None
            self.context = max(16384,context)
            self.model = self.loader(model_path=self.config["model"],n_ctx=self.context,
                                     n_gpu_layers=self.layers,flash_attn=True,verbose=False)
            self.loads += 1
        if vision and self.handler is None:
            self.handler = self.projector(clip_model_path=self.config["mmproj"],verbose=False,use_gpu=self.layers!=0)
        self.model.reset()
        self.model.chat_handler = self.handler if vision else None
        return self.model


def wait_for_release(task):
    """ComfyUI acknowledges /free before its worker actually releases the previous model."""
    if task.get("gpu_layers","auto")!="auto":
        return
    from studio import review_runtime
    weights=Path(task["model"]).stat().st_size
    projector=Path(task["mmproj"]).stat().st_size
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        free=review_runtime.free_vram()
        if free is None or review_runtime.layer_budget(free,weights,projector,1)==-1:
            break
        time.sleep(.5)


def serve():
    import contextlib
    import traceback
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    from studio import image_review_worker, llm_worker, review_runtime
    weights = None
    # The parent owns the only write handle. EOF also releases the model if
    # the coordinator exits while the worker is waiting for another task.
    for line in sys.stdin.buffer:
        task = json.loads(line)
        with open(task["log"],"w",encoding="utf-8") as out,contextlib.redirect_stdout(out):
            try:
                request = json.loads(Path(task["request"]).read_text(encoding="utf-8"))
                if request["model"]!=task["model"]:
                    raise ValueError("Incompatible model in shared session.")
                if weights is None:
                    wait_for_release(task)
                    weights = Weights(Llama,Gemma4ChatHandler,task,review_runtime.gpu_layers(task,Llama))
                if task["kind"]=="review":
                    image_review_worker.review(weights.acquire(16384,True),request,task["result"])
                else:
                    def report(stage):
                        if request.get("progress"):
                            path = Path(request["progress"])
                            current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                            atomic_write_json(path,{**current,"stage":request.get("section","")+stage})
                    reply = llm_worker.plan(request,Llama,report,weights.acquire)
                    atomic_write_json(task["result"],reply)
                status = dict(loads=weights.loads,layers=weights.layers,kind=task["kind"])
                print("Shared Gemma",status,flush=True)
            except Exception as exc:
                traceback.print_exc(file=out)
                status = {"error":str(exc)[:1000]}
            atomic_write_json(task["ack"],status)


if __name__=="__main__":
    serve()
