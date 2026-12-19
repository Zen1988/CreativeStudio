"""Choose a local vision worker memory split and distinguish refusal from film evidence."""
import re
import subprocess
from pathlib import Path

GIB = 1024 ** 3


def free_vram():
    try:
        info = subprocess.run(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                              capture_output=True,timeout=5,check=True,text=True)
        return int(info.stdout.splitlines()[0]) * 1024 ** 2
    except (OSError,subprocess.SubprocessError,ValueError,IndexError):
        return None


def layer_budget(free, weights, projector, blocks):
    # Leave room for the context, image embeddings, scratch buffers and desktop.
    available = max(0,free-projector-5*GIB)
    if available>=weights:
        return -1
    return int(blocks * .9 * available / weights)


def gpu_layers(request, llama):
    override = request.get("gpu_layers","auto")
    if override!="auto":
        return int(override)
    free = free_vram()
    if free is None:
        return -1
    weights = Path(request["model"]).stat().st_size
    projector = Path(request["mmproj"]).stat().st_size
    if layer_budget(free,weights,projector,1)==-1:
        return -1
    probe = llama(model_path=request["model"],n_ctx=512,n_gpu_layers=0,vocab_only=True,verbose=False)
    try:
        arch = probe.metadata["general.architecture"]
        blocks = int(probe.metadata[arch+".block_count"])
    finally:
        probe.close()
    return layer_budget(free,weights,projector,blocks)


class ReviewDeclined(Exception):
    """No visual assessment was made. The candidate must remain intact."""


def declines(value):
    if isinstance(value,dict):
        return any(declines(v) for v in value.values())
    if isinstance(value,list):
        return any(declines(v) for v in value)
    return isinstance(value,str) and bool(re.search(
        r"\b(?:I (?:cannot|can't|can’t|am unable to|won't|must decline to)|unable to) "
        r"(?:assist|comply|fulfill|help with|process (?:this|the) (?:image|video|request|content)|"
        r"(?:review|analy[sz]e) (?:this|the) (?:content|request|image|video) (?:due to|because))|"
        r"(?:我无法|我不能|无法|無法)(?:协助|協助|处理此(?:图片|内容|请求)|處理此(?:圖片|內容|請求))",value,re.I))
