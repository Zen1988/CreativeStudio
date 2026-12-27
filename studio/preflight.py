"""Read-only setup diagnostics. No graph submission, model loads or downloads."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from . import workflows
from .comfy import Client


# Config path, UI label, node class, loader socket, ComfyUI model directory.
MODELS = (
    ("image.unet_name","Image model","UNETLoader","unet_name","diffusion_models"),
    ("image.clip_name","Image text encoder","CLIPLoader","clip_name","text_encoders"),
    ("image.vae_name","Image VAE","VAELoader","vae_name","vae"),
    ("video.diffusion_model_name","Video model","DiffusionModelLoaderKJ","model_name","diffusion_models"),
    ("video.clip_name1","Video text encoder","CLIPLoader","clip_name","text_encoders"),
    ("video.vae_name","Video VAE","VAELoaderKJ","vae_name","vae"),
    ("video.audio_vae_name","Audio VAE","VAELoaderKJ","vae_name","vae"),
    ("video.upscale_model_name","Latent upscaler","LatentUpscaleModelLoader","model_name","latent_upscale_models"),
)


def choices(slot):
    if isinstance(slot[0],list):
        return slot[0]
    return slot[1].get("options") if len(slot)>1 and isinstance(slot[1],dict) else None


def graph_errors(graph, schema):
    """Check required sockets, linked types, enums and bounds against /object_info."""
    errors = []
    for key,node in graph.items():
        name = node["class_type"]
        if name not in schema:
            errors.append("Missing "+name)
            continue
        inputs = schema[name]["input"]
        specs = {**inputs.get("required",{}), **inputs.get("optional",{})}
        for field in inputs.get("required",{}):
            if field not in node["inputs"]:
                errors.append(f"{name} requires {field}")
        for field,value in node["inputs"].items():
            if field not in specs:
                # Video Helper Suite expands format-specific controls dynamically.
                if name!="VHS_VideoCombine" or field not in {"crf","pix_fmt","save_metadata","trim_to_audio"}:
                    errors.append(f"Unknown {name}.{field}")
                continue
            slot = specs[field]
            limits = slot[1] if len(slot)>1 and isinstance(slot[1],dict) else {}
            if isinstance(value,list):
                src,index = value
                outputs = schema.get(graph.get(src,{}).get("class_type"),{}).get("output",[])
                if not 0 <= index < len(outputs) or outputs[index]!=slot[0]:
                    errors.append(f"Invalid link {src}[{index}] to {key}.{field}")
            elif choices(slot) is not None and value not in choices(slot):
                errors.append(f"{name}.{field} cannot select {value}")
            elif isinstance(value,(int,float)) and not limits.get("min",value) <= value <= limits.get("max",value):
                errors.append(f"{name}.{field} outside its valid range")
    return sorted(set(errors))


def samples(config):
    image = dict(config["image"],prompt="setup",width=workflows.SHOT_STILL_SIZE[0],height=workflows.SHOT_STILL_SIZE[1],seed=1,
                 image_ingredients=[{"path":"reference.png"}])
    video = dict(config["video"],i2v_prompt="setup",width=workflows.VIDEO_CANVAS[0],height=workflows.VIDEO_CANVAS[1],fps=24,seed=1,
                 output_prefix="creative_studio/test")
    return (workflows.image(image), workflows.video(video,"start.png","audio.wav",49),
            workflows.video(video,"start.png","audio.wav",57,"previous.mp4"))


def exists(path, folder=False):
    try:
        return bool(path and (Path(path).is_dir() if folder else Path(path).is_file()))
    except OSError:
        return False


def inspect_python(exe):
    if not exists(exe):
        return {}
    code = """import json,sys,importlib.util as u
names='PIL psutil llama_cpp stable_whisper whisper demucs torch torchaudio soundfile numpy safetensors voxcpm'.split()
info={n:bool(u.find_spec(n)) for n in names}
info['version']=list(sys.version_info[:2])
if info['llama_cpp']:
    try:
        from llama_cpp.llama_chat_format import Gemma4ChatHandler
        info['gemma']=True
    except Exception:
        info['gemma']=False
print(json.dumps(info))"""
    try:
        result = subprocess.run([exe,"-B","-c",code],capture_output=True,timeout=15,check=True)
        return json.loads(result.stdout.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def check(config, *, client=None):
    checks = []

    def add(name, ok, detail, hint="", setting="", optional=False, unknown=False):
        checks.append(dict(name=name,passed=bool(ok),detail=str(detail),hint=hint,
                           setting=setting,optional=optional,unknown=unknown))

    for name in ("ffmpeg","ffprobe"):
        value = config.get(name) or name
        found = shutil.which(value)
        add(name,found,found or value,"Install FFmpeg and put both executables on PATH or set their full paths.",name)
    python = config.get("llm_python") or sys.executable
    env = inspect_python(python)
    add("Worker Python",env.get("version",[]) >= [3,10],python,
        "Use a Python 3.10+ interpreter with the worker packages.","llm_python")
    for package,label in (("PIL","Pillow"),("psutil","psutil"),("llama_cpp","llama-cpp-python"),
                          ("gemma","Gemma4ChatHandler")):
        add(label,env.get(package),python,"Install a compatible build in the worker environment. See README.")
    quality = config.get("image_quality",{})
    add("Director review",quality.get("enabled"),"Local vision checks",
        "Enable image_quality and configure the matching model and projector.","image_quality.enabled")
    for label,key,value in (("Planner GGUF","llm_model",config.get("llm_model")),
                            ("Reviewer GGUF","image_quality.model",quality.get("model")),
                            ("Vision projector","image_quality.mmproj",quality.get("mmproj"))):
        add(label,exists(value),value or "No file configured",
            "Set a local GGUF file path. The vision projector must match the reviewer.",key)
    settings = config.get("music_analysis",{})
    cache = Path.home()/".cache"
    weights = settings.get("demucs_model") or next((cache/"huggingface/hub/models--adefossez--HTDemucs-ft/snapshots").glob("*/04573f0d.safetensors"),None)
    whisper = settings.get("whisper_model") or cache/"whisper/large-v3.pt"
    music_python = settings.get("python") or python
    music = env if music_python==python else inspect_python(music_python)
    missing = [k for k in ("demucs","torch","stable_whisper","whisper","safetensors","soundfile","numpy") if not music.get(k)]
    add("Lyric alignment",not missing,"Missing "+", ".join(missing) if missing else music_python,
        "Install the music extras in the analysis environment.","music_analysis.python",True)
    for label,key,path in (("Whisper","whisper_model",whisper),("HTDemucs","demucs_model",weights)):
        add(label,exists(path),path or "04573f0d.safetensors",
            "Point to local weights for lyric alignment.","music_analysis."+key,True)
    voice_python = config.get("voxcpm_python") or python
    voice = env if voice_python==python else inspect_python(voice_python)
    voice_path = config.get("voxcpm_model")
    add("VoxCPM2",exists(voice_path, folder=True) and all(voice.get(k) for k in ("voxcpm","torch","torchaudio")),
        voice_path or "No local voice model","Configure VoxCPM2, torch, torchaudio and CUDA for reference speech.","voxcpm_model",True)

    defaults = json.loads(Path(__file__).with_name("config.example.json").read_text(encoding="utf-8"))
    try:
        client = client or Client(config.get("comfy_url","http://127.0.0.1:8188"))
        schema = client.request("/object_info",timeout=15)
        if not isinstance(schema,dict) or not schema:
            raise ValueError("Empty ComfyUI node registry")
        add("ComfyUI",True,f"{len(schema)} registered nodes")
    except (OSError,ValueError) as exc:
        schema = {}
        add("ComfyUI",False,exc,"Start ComfyUI on this machine and check the local API address.","comfy_url")
    graphs = samples(defaults)
    required = {node["class_type"] for graph in graphs for node in graph.values()}
    required.update(("BasicScheduler","LoraLoaderModelOnly"))
    groups = {"Video Helper Suite": sorted(n for n in required if n.startswith("VHS_")),
              "KJNodes": sorted(n for n in required if n.endswith("KJ"))}
    groups["ComfyUI core"] = sorted(required.difference(*groups.values()))
    if schema:
        for pack, nodes in groups.items():
            absent = sorted(set(nodes)-set(schema))
            add(pack,not absent,"Missing "+", ".join(absent) if absent else f"{len(nodes)} nodes detected",
                f"Install or update {pack} and restart ComfyUI when idle.")
    for path,label,kind,field,folder in MODELS:
        section,key = path.split(".")
        name = config.get(section,{}).get(key)
        slot = schema.get(kind,{}).get("input",{}).get("required",{}).get(field)
        available = choices(slot) if slot else None
        correct = bool(name and available and name in available)
        expected = name or defaults[section][key]
        matches = [m for m in available or [] if Path(m).name.lower()==Path(expected).name.lower()]
        hint = f"Use models/{folder}/ and the exact registered filename."
        if matches:
            hint += " Detected "+matches[0]
        elif available and section=="image" and key=="unet_name":
            pairs = [m for m in available if Path(m).name.lower().startswith(("flux3-image-klein","flux-2-klein-4b"))]
            if pairs:
                hint += " Other installed image models (check the encoder): "+", ".join(pairs)
        add(label,correct,("Unverified · " if available is None else "")+str(expected),hint,path,unknown=available is None)
    if schema:
        try:
            selected = samples(config)
            problems = set()
            for graph in selected:
                problems.update(graph_errors(graph,schema))
            image = config["image"]
            encoder = "qwen3vl_4b_bf16.safetensors" if "flux3" in image["unet_name"].lower() else "qwen_3_4b.safetensors"
            if Path(image["clip_name"]).name != encoder:
                problems.add("Expected the tested image encoder "+encoder)
            add("Workflow compatibility",not problems," · ".join(sorted(problems)) or "Image, video and continuation graphs match registered sockets.",
                "Check the configured model set and installed node versions.")
        except (KeyError,ValueError,TypeError) as exc:
            add("Workflow compatibility",False,exc,"Compare the image and video settings with config.example.json.")
    return {"ready_for_live_visual_test":all(c["passed"] or c["optional"] for c in checks),"checks":checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="studio/config.local.json")
    args = parser.parse_args()
    report = check(json.loads(Path(args.config).read_text(encoding="utf-8-sig")))
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report["ready_for_live_visual_test"] else 1


if __name__=="__main__":
    sys.exit(main())
