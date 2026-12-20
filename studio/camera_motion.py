"""Check for strong contradictions between a directed camera move and optical flow."""
import math
import re

from . import media


def expected(shot,plan):
    if (shot.get("single_take") or {}).get("mode"):
        return shot["single_take"]["mode"]
    script = shot.get("motion_prompt","").removeprefix(shot.get("image_prompt",""))
    text = script+" "+plan.get("camera_move","")
    if re.search(r"dolly zoom|vertigo|希区柯克|no zoom|without zoom|do not zoom|禁止变焦",text,re.I):
        return ""
    back = re.search(r"(?:pull|dolly|dollies|zoom)(?:s|ing)?[ -]+(?:back|out)|镜头.{0,5}(?:后退|拉远)|拉远",text,re.I)
    forward = re.search(r"(?:push|dolly|dollies|zoom)(?:es|s|ing)?[ -]+(?:in\b|forward)|推近|推进|拉近",text,re.I)
    if back or forward:
        return "" if back and forward else "back" if back else "forward"
    if re.search(r"锁机|鎖機|定机|定機|镜头不动|locked[- ]off|locked camera|fixed camera|static camera",text,re.I):
        return "locked"
    if re.search(r"rack focus|focus pull|移焦|转焦",text,re.I):
        return "focus"
    return ""


def step(cv,np,first,second):
    corners = cv.goodFeaturesToTrack(first,450,.01,12)
    if corners is None or len(corners)<25:
        return None
    tracked,valid,error = cv.calcOpticalFlowPyrLK(first,second,corners,None)
    if tracked is None:
        return None
    keep = (valid.ravel()==1) & (error.ravel()<15)
    if keep.sum()<25:
        return None
    transform,mask = cv.estimateAffinePartial2D(corners[keep],tracked[keep],ransacReprojThreshold=2.5)
    if transform is None:
        return None
    points = corners[keep][mask.ravel()==1].reshape(-1,2)
    # Reject local subject motion, poorly constrained fits and abrupt cuts.
    if len(points)<=max(20,keep.sum()*.5) or np.any(np.ptp(points,0)<np.array(first.shape[::-1])*.4):
        return None
    scale = float(np.linalg.norm(transform[0,:2]))
    return scale if .88<scale<1.14 else None


def measure(video):
    try:
        import cv2 as cv
        import numpy as np
    except ImportError:
        return None
    count = video.get("frame_review",{}).get("checked",0)
    if count<16 or not hasattr(cv,"VideoCapture"):
        return None
    capture = cv.VideoCapture(media.verify(video))
    try:
        last = None
        scales = []
        for n in range(count):
            ok,frame = capture.read()
            if not ok:
                return None
            if n%5 and n!=count-1:
                continue
            gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            if last is not None:
                scales.append(step(cv,np,last,gray))
            last = gray
    except (cv.error,AttributeError):
        return None
    finally:
        capture.release()
    known = [s for s in scales if s is not None]
    if len(known)<.8*len(scales):
        return None
    ratio = math.prod(known)
    if sum((s-1)*(ratio-1)>0 for s in known)<.7*len(known):
        return None
    return ratio


def mismatch(shot,plan,video):
    move = expected(shot,plan)
    if not move:
        return None
    ratio = measure(video)
    if ratio is None:
        return None
    wrong = {"back":ratio>1.10,"forward":ratio<.90,"locked":abs(ratio-1)>.12,"focus":abs(ratio-1)>.25}
    if not wrong[move]:
        return None
    fixes = {
        "back":"Dolly backward from frame one. Fixed landmarks shrink steadily as more space enters at both edges. Keep the scripted lighting continuous.",
        "forward":"Dolly forward from frame one. Fixed landmarks grow steadily and the field of view narrows.",
        "locked":"Lock the tripod and focal length. Keep background landmarks at the same size and position while the subject moves.",
        "focus":"Shift only the plane of focus. Hold subject scale and preserve foreground and background framing through the focus change."}
    return {"decision":"repair","checks":{"camera_motion":"fail"},
            "evidence":f"Tracked scene features changed scale by {ratio-1:+.1%} across the shot, contradicting the {move} direction.",
            "correction":fixes[move]}
