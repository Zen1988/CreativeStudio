"""Optional CPU cross-check of anatomical wrist location, using cached TorchVision weights."""
import hashlib
import math
import os
from pathlib import Path


WEIGHTS = "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"


def cross_check(scan,raw,pose):
    """Two views of the identical frame. No interpolation across a possible switch."""
    from PIL import Image,ImageOps
    size = scan["width"],scan["height"]
    with Image.frombytes("RGB",size,raw) as image:
        flipped = pose(scan,ImageOps.mirror(image).tobytes())
        anatomical = {"left":"right","right":"left"}.get(flipped)
        if not anatomical:
            return ""
        border = max(1,round(scan["height"]/12))
        with ImageOps.expand(image,border=border,fill="black") as padded:
            adjusted = {**scan,"width":padded.width,"height":padded.height}
            return anatomical if pose(adjusted,padded.tobytes())==anatomical else ""


def verify_conflicts(scan,windows,decode):
    """Recheck only ambiguous face-side contradictions. Keep original evidence on disk."""
    from . import hand_continuity
    hands = scan["spec"].get("hands") or {}
    if len(hands.get("actors",{}))!=1:
        return {}
    key = next(iter(hands["actors"]))
    rule = hands["rules"][key]
    if rule["switch"] or rule["role"]!="face" or rule["side"] not in hand_continuity.SIDES:
        return {}
    disputed = {}
    for window in windows:
        for n,wrist in window.get("face_wrist",{}).items():
            if wrist or n not in window["hands"]["frames"]:
                continue
            pair = hand_continuity.decode(window["hands"]["frames"][n][key])
            if list(pair.values()).count("face")==1 and pair[rule["side"]] in ("hidden","idle","unclear"):
                disputed[int(n)] = window
    if not disputed:
        return {}
    try:
        pose = load()
    except ImportError:
        return {}
    if not pose:
        return {}
    observations = {}
    for n,raw in decode():
        if n in disputed:
            verified = cross_check(scan,raw,pose)
            observations[str(n)] = verified or "unresolved"
            if verified:
                disputed[n]["face_wrist"][str(n)] = verified
    return observations


def cached():
    home = Path(os.environ.get("TORCH_HOME") or Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"torch")
    path = home/"hub"/"checkpoints"/WEIGHTS
    return path if path.is_file() else None


def near_face(points, scores):
    """Use only reliable, unambiguous associations. A hidden wrist may be predicted twice."""
    width = math.dist(points[5],points[6])
    if width<40 or scores[0]<5 or min(scores[5:7])<2:
        return ""
    choices = []
    for side,index in (("left",9),("right",10)):
        distance = math.dist(points[index],points[0])/width
        if scores[index]>=4 and distance<=.62:
            choices.append((side,index))
    if len(choices)==2:
        if math.dist(points[9],points[10])>.18*width or abs(scores[9]-scores[10])<2:
            return ""
        return "left" if scores[9]>scores[10] else "right"
    return choices[0][0] if choices else ""


def load_people():
    path = cached()
    if not path:
        return None
    import torch
    from torchvision.models.detection import keypointrcnn_resnet50_fpn

    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda:source.read(1048576),b""):
            digest.update(block)
        if not digest.hexdigest().startswith("fc266e95"):
            raise ValueError("Wrist pose weights failed checksum verification.")
        source.seek(0)
        weights = torch.load(source,map_location="cpu",weights_only=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    net = keypointrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=512,max_size=1024,
                                   box_detections_per_img=5)
    net.load_state_dict(weights)
    net.eval()

    @torch.inference_mode()
    def detect(scan,raw):
        pixels = torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(scan["height"],scan["width"],3)
        data = net([pixels.permute(2,0,1).float().div_(255)])[0]
        return [{"box":data["boxes"][i].tolist(),"points":data["keypoints"][i,:,:2].tolist(),
                 "scores":data["keypoints_scores"][i].tolist()}
                for i in range(len(data["scores"])) if data["scores"][i]>=.85]
    return detect


def load():
    people=load_people()
    if not people:
        return None
    def detect(scan,raw):
        bodies=people(scan,raw)
        if len(bodies)!=1:
            return ""
        return near_face(bodies[0]["points"],bodies[0]["scores"])
    return detect
