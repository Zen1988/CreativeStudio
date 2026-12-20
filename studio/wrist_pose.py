"""Optional CPU cross-check of anatomical wrist location, using cached TorchVision weights."""
import hashlib
import math
import os
from pathlib import Path


WEIGHTS = "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"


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


def load():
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
        if int((data["scores"]>=.85).sum())!=1:
            return ""
        points = data["keypoints"][0,:,:2].tolist()
        scores = data["keypoints_scores"][0].tolist()
        return near_face(points,scores)
    return detect
