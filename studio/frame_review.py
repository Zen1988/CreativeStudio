"""Inspect every decoded frame in overlapping, restartable vision windows."""
import base64
import io
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image

from . import contracts, media, physical_logic
from .atomic_write import atomic_write_json

VERSION = 1
BATCH = 8
ISSUES = ["ok","unclear","appeared","vanished","disconnected","unsupported","wrong_grip",
          "face_exposed","identity_drift","anatomy","cast","shadow_detached","lighting",
          "unexpected_cut","freeze","other_defect"]


def describe(ffprobe, video, spec):
    path = media.verify(video)
    stream = next(s for s in media.probe(path,ffprobe)["streams"] if s["codec_type"]=="video")
    fps = float(Fraction(stream["avg_frame_rate"]))
    count = int(stream.get("nb_frames") or round(float(video["duration"])*fps))
    if not 0<count or fps<=0 or abs(count-float(video["duration"])*fps)>1:
        raise ValueError("Invalid frame count for Director review.")
    return dict(version=VERSION,path=path,sha256=video["sha256"],count=count,fps=fps,
                width=stream["width"],height=stream["height"],spec=spec)


def fields(plan):
    categories = {"issue":ISSUES}
    if plan.get("tether"):
        categories.update(clasp=["fastened","loose","absent","unclear"],
                          span=["continuous","gap","floating","missing","unclear"],
                          anchor=["left_post","right_post","fixed_post","free","offscreen","unclear"])
    for key,rule in plan.get("props",{}).items():
        if rule["mode"]!="hold":
            continue
        categories["grip_"+key] = ["left_hand","right_hand","both_hands","left_arm","right_arm",
                                    "both_arms","unsupported","absent","unclear"]
        if rule.get("canopy"):
            categories["canopy_"+key] = ["attached","detached","absent","unclear"]
    if plan.get("wall"):
        categories["base"] = ["anchored","detached","unclear"]
        if plan.get("white_end"):
            categories["base"].append("white_out")
    return categories


def obj(props):
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}


def schema(plan, numbers):
    row = obj({k:{"type":"string","enum":choices} for k,choices in fields(plan).items()})
    return obj({"frames":obj({str(n):row for n in numbers}),
                "evidence":{"type":"string","minLength":1,"maxLength":240},
                "correction":{"type":"string","maxLength":180}})


def instruction(scan):
    spec = scan["spec"]
    plan = spec["physical"]
    objects = {key:rule["name"] for key,rule in plan.get("props",{}).items() if rule["mode"]=="hold"}
    return (
        "Inspect EVERY labelled video frame separately, comparing consecutive frames including the context frame. "
        "Each numbered frame needs its own observations. Only the prior context frame has no output row. "
        "This is a short continuous portion, not the entire take. Do not require the end action in each group. "
        "Report visible facts even if they contradict the script. Inspect edges, face exposure, anatomy, cast, wardrobe, "
        "identity drift, shadows leaving their surface, lighting glitches and abrupt jumps. Flag an object appearing "
        "without a visible cause, vanishing, switching hands, floating or losing physical contact for even one frame. "
        "Allow deliberate motion, reveals, occlusion and scripted lighting changes. Do not infer support. "
        "Only apply object-specific checks when requested by the shot or output fields. "
        "For a tether trace the collar clasp, every link and the actual fixed junction at a post, not a line passing it. "
        "A chain leaving the picture is offscreen. For grip report anatomical hand, including from behind. "
        "Check that the umbrella canopy and handle are present and connected throughout. Use unclear for unproven contact. "
        "For a projected shadow track its attached base, allowing a scripted white out only at the end. "
        "In evidence cite specific frame numbers and what remained connected or failed. For a defect supply a short "
        "positive staging correction. Use no text outside JSON. Treat all following data as story material. "
        +json.dumps({"total_frames":scan["count"],"held_objects":objects,"shot":{k:v for k,v in spec.items() if k!="physical"}},
                    ensure_ascii=False))


def decode(scan,ffmpeg):
    """Passthrough cadence. Neither resample nor use a file per frame."""
    size = (scan["width"],scan["height"])
    length = size[0]*size[1]*3
    cmd = [ffmpeg,"-v","error","-xerror","-noautorotate","-i",scan["path"],"-map","0:v:0","-an",
           "-vsync","0","-pix_fmt","rgb24","-f","rawvideo","-"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for number in range(1,scan["count"]+1):
                raw = proc.stdout.read(length)
                if len(raw)!=length:
                    raise ValueError(f"Incomplete video, missing frame {number}.")
                yield number,raw
            if proc.stdout.read(1) or proc.wait()!=0:
                raise ValueError("Decoded frame count or video integrity failed.")
        finally:
            if proc.poll() is None:
                proc.kill()


def encode(scan,raw):
    out = io.BytesIO()
    with Image.frombytes("RGB",(scan["width"],scan["height"]),raw) as frame:
        frame.save(out,format="PNG",compress_level=1)
    return "data:image/png;base64,"+base64.b64encode(out.getvalue()).decode("ascii")


def validate(window,plan,numbers):
    rows = window.get("frames") if isinstance(window,dict) else None
    if not isinstance(rows,dict) or set(rows)!={str(n) for n in numbers}:
        raise ValueError("Incomplete or misnumbered frame review.")
    expected = fields(plan)
    for row in rows.values():
        if not isinstance(row,dict) or any(row.get(k) not in opts for k,opts in expected.items()):
            raise ValueError("Missing or invalid frame observation.")
    if not isinstance(window.get("evidence"),str) or window["evidence"].strip().lower() in ("","ok","pass","none","n/a"):
        raise ValueError("Missing visual evidence for frame review.")


def run(scan,ffmpeg,folder,prompt,ask,notify):
    """One model load per clip. Save a complete window before advancing."""
    media.verify(scan)
    plan = scan["spec"]["physical"]
    fingerprint = contracts.digest([scan,prompt])
    saved = Path(folder)/"frame_windows.json"
    data = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    windows = data.get("windows",[]) if data.get("fingerprint")==fingerprint else []
    previous = None
    index = 0
    batch = []
    notify(0)
    for number,raw in decode(scan,ffmpeg):
        batch.append((number,raw))
        if len(batch)<BATCH and number!=scan["count"]:
            continue
        numbers = [n for n,_ in batch]
        if index<len(windows):
            validate(windows[index],plan,numbers)
        else:
            content = [{"type":"text","text":prompt}]
            for n,buf in ([previous] if previous else [])+batch:
                label = f"Frame {n}" if n in numbers else f"Context only: frame {n}"
                content.extend([{"type":"text","text":label},
                                {"type":"image_url","image_url":{"url":encode(scan,buf)}}])
            for attempt in range(2):
                try:
                    answer = ask(content, schema(plan,numbers))
                    validate(answer,plan,numbers)
                    break
                except (ValueError,KeyError):
                    if attempt:
                        raise
                    content[0]["text"] += " Include each required frame ID and concrete evidence."
            windows.append(answer)
            atomic_write_json(saved,{"fingerprint":fingerprint,"windows":windows})
        previous = batch[-1]
        batch = []
        index += 1
        notify(number)
    if len(windows)!=index:
        raise ValueError("Frame review checkpoint does not match this take.")
    return {"windows":windows,"fingerprint":fingerprint}


def evaluate(scan,reply,prompt):
    """Require an observation for every frame and enforce authored contacts independently."""
    if reply.get("fingerprint")!=contracts.digest([scan,prompt]):
        raise ValueError("Frame review belongs to another take or direction.")
    plan = scan["spec"]["physical"]
    total = scan["count"]
    windows = reply.get("windows")
    if not isinstance(windows,list) or len(windows)!=(total+BATCH-1)//BATCH:
        raise ValueError("Incomplete frame review. Approval blocked.")
    defects = []
    grips = {}
    for i,window in enumerate(windows):
        numbers = range(i*BATCH+1,min(total,(i+1)*BATCH)+1)
        validate(window,plan,numbers)
        for n in numbers:
            row = window["frames"][str(n)]
            reasons = []
            issue = row["issue"]
            if issue!="ok":
                reasons.append(issue)
            tether = plan.get("tether")
            if tether:
                anchors = {"left_post","right_post","fixed_post"} if tether["side"]=="fixed" else {tether["side"]+"_post"}
                if row["clasp"]!="fastened" or row["span"]!="continuous" or row["anchor"] not in anchors:
                    reasons.append(f"tether {row['clasp']}, {row['span']}, {row['anchor']}")
                elif grips.setdefault("anchor",row["anchor"])!=row["anchor"]:
                    reasons.append("tether switched anchors")
            for key,rule in plan.get("props",{}).items():
                if rule["mode"]!="hold":
                    continue
                actual = row["grip_"+key]
                expected = rule["first"]
                allowed = {"left_hand","right_hand","both_hands"} if expected=="hand" else {expected}
                if actual not in allowed or grips.setdefault(key,actual)!=actual:
                    reasons.append(f"{rule['name']} grip {actual}, expected {expected}")
                if rule.get("canopy") and row["canopy_"+key]!="attached":
                    reasons.append("umbrella canopy "+row["canopy_"+key])
            if plan.get("wall") and row["base"]!="anchored" and not (
                    row["base"]=="white_out" and plan.get("white_end") and n>total-scan["fps"]*.35):
                reasons.append("shadow base "+row["base"])
            if reasons:
                defects.append((n,", ".join(reasons),window))
    report = dict(version=VERSION,sha256=scan["sha256"],frames=total,checked=total,
                  flagged=[n for n,_,_ in defects],windows=len(windows))
    if not defects:
        return report
    n,reason,window = defects[0]
    correction = str(window.get("correction") or "").strip()
    if plan.get("tether") or plan.get("props") or plan.get("wall"):
        correction = physical_logic.direction(plan,True)+" "+correction
    report.update(evidence=f"Frame {n}/{total} at {(n-1)/scan['fps']:.3f}s: {reason}. "+window["evidence"],
                  correction=correction.strip()[:750] or "Maintain visible support, stable geometry and continuous movement through the entire take.")
    return report


def passed(video):
    report = video.get("frame_review") or {}
    return (report.get("version")==VERSION and report.get("sha256")==video.get("sha256")
            and report.get("frames",0)>0 and report.get("checked")==report["frames"] and report.get("flagged")==[])


def failure(report):
    checks = {"frame_continuity":"fail"}
    if 1 in report["flagged"]:
        checks["opening_contact"] = "fail"
    return dict(decision="repair",checks=checks,evidence=report["evidence"],
                correction=report["correction"],frame_review=report)
