"""Explicit live render test. Run only on an idle local ComfyUI."""
import argparse
import json
from pathlib import Path
import sqlite3
import time
import uuid

from . import media
from .atomic_write import atomic_write_json
from .comfy import Pending
from .engine import LiveEngine
from .preflight import check


def idle(engine, libraries):
    for library in libraries:
        db_path = library.resolve() / "studio.sqlite3"
        if not db_path.is_file():
            raise RuntimeError(f"Cannot verify production library {library}")
        db = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
        try:
            active = db.execute("SELECT 1 FROM jobs WHERE status IN ('running','queued','uncertain') LIMIT 1").fetchone()
            if active:
                raise RuntimeError("Studio production is active. No new test submitted.")
        finally:
            db.close()
    if not engine.client.idle():
        raise RuntimeError("ComfyUI is busy. No new test submitted.")


def run(config, folder, libraries):
    report = check(config)
    if not report["ready_for_live_visual_test"]:
        raise RuntimeError("Resolve setup issues before the live test. Run python -m studio.preflight")
    engine = LiveEngine(folder,config)
    folder.mkdir(parents=True,exist_ok=True)
    key = folder/"test_id.txt"
    if not key.exists():
        key.write_text(str(uuid.uuid4()))
    uid = uuid.UUID(key.read_text())
    root = folder/"projects"/uid.hex
    def step(label, action):
        job = {"project_id":uid.hex, "id":str(uuid.uuid5(uid,label)),
               "full_scene_caption":True, "image_size":(768,448)}
        directory = engine.directory(job)
        print(label, job["id"], flush=True)
        deadline = time.monotonic()+2400
        while True:
            if not (directory/"submission.json").exists():
                idle(engine, libraries)
            try:
                result = action(job)
                break
            except Pending:
                if time.monotonic()>deadline:
                    raise TimeoutError("Test stopped waiting. No running work was cancelled.")
                time.sleep(3)
        graph = json.loads((directory/"graph.json").read_text(encoding="utf8"))
        print(label,"OK",len(graph),"nodes",flush=True)
        return media.import_file(root,result["path"],"video" if "duration" in result else "image")
    prompt = "A simple red ceramic teapot on a pale stone windowsill, a rainy green hillside outside, soft daylight, static camera, still life."
    still = step("image", lambda j:engine.image(j,prompt,[],123))
    guide = step("reference", lambda j:engine.image(j,prompt,[still],124))
    audio = folder/"silence.wav"
    media.silence(str(audio),1)
    shot = {"motion_prompt":"Rain rolls down the window behind the red teapot. Locked camera, consistent daylight.",
            "duration":1, "relation":"cut", "seed":125}
    clip = step("video", lambda j:engine.video(j,shot,guide,str(audio)))
    continuation = step("continuation", lambda j:engine.video(j,{**shot,"relation":"continue","seed":126},
                                                             guide,str(audio),clip["path"]))
    atomic_write_json(folder/"verified.json",dict(image=still,reference=guide,video=clip,continuation=continuation))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="studio/config.local.json")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--guard-library",type=Path,action="append",default=[])
    args = parser.parse_args()
    if Path("studio_data/studio.sqlite3").exists():
        args.guard_library.append(Path("studio_data"))
    run(json.loads(Path(args.config).read_text(encoding="utf-8-sig")),args.output.resolve(),args.guard_library)
