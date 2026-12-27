"""Inspect every decoded frame in overlapping, restartable vision windows."""
import base64
import copy
import io
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image

from . import contracts, media, physical_logic, hand_continuity
from .atomic_write import atomic_write_json

VERSION = 2
BATCH = 8
ISSUES = ["ok","unclear","appeared","vanished","disconnected","unsupported","wrong_grip",
          "face_exposed","identity_drift","anatomy","cast","shadow_detached","lighting",
          "unexpected_cut","freeze","surroundings","other_defect"]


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
    if plan.get("incidental_faces"):
        categories["other_faces"]=["none_readable","natural","distorted","check"]
    for actor in plan.get("face_tracks",{}):
        categories["face_"+actor] = ["visible","obscured","distorted","unclear"]
    if plan.get("tether",{}).get("reveal_by"):
        categories["tether_view"]=["before_reveal","in_view","unclear"]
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
        if plan.get("forming"):
            categories["base"].append("bare_wall")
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


def instruction(scan, legacy=False):
    spec = scan["spec"]
    plan = spec["physical"]
    objects = {key:rule["name"] for key,rule in plan.get("props",{}).items() if rule["mode"]=="hold"}
    guidance = "" if legacy else (
        "Start each row with issue=ok unless you can point to a visible defect in THAT frame. "
        "A correct frame needs no correction. Do not copy a verdict down a window. "
        "The first frame establishes the baseline. A still pose in a fraction of a second is normal. "
        "Never demand motion before its cue. For concealed faces compare contour and wardrobe only. "
        "An expected silhouette has no facial landmarks to drift. Check actual exposure separately. "
        "Use unclear only when a REQUIRED visible detail cannot be verified. ")
    if plan.get("tether",{}).get("reveal_by"):
        guidance+=("Use tether_view=before_reveal only while the gatepost still conceals the subject or "
                   "it is beyond the frame. Record absent clasp, missing span and offscreen anchor then. "
                   "Once the animal enters view, check the tether in every frame. ")
    if spec.get("face_tracks"):
        if spec.get("rear_only"):
            guidance+=("For rear_only actors, mark the back of the head or an unreadable contour obscured. "
                       "Flag a turn exposing facial features even if an unrelated object also fails. ")
        guidance += ("For each face_ field follow only that actor. Independently inspect eyes, cheek contour, "
                     "mouth and jaw in EVERY frame, especially on emergence from behind a foreground object. "
                     "Use visible for readable features including profile, obscured for hidden, back or absent, "
                     "distorted for sliding eyes, stretched jaw, melting or altered geometry, unclear for doubtful "
                     "visible features. Inspect both pupils for divergent gaze and edges for facial layers sliding "
                     "over the jaw, hairline or neck. A blink or a turn alone is normal. Cite the actor and frame of any distortion. ")
    if spec.get("relative_height"):
        guidance += ("Track relative standing height in every comparable frame. Use issue=anatomy for "
                     "visible scale jumps or a reversed standing-height gap at the same depth and stance. "
                     "Cite the ground and a stable landmark. A cropped or nearer head alone is insufficient. ")
    if spec.get("incidental_faces"):
        guidance += ("For other_faces inspect ALL remaining people, including customers, walk-ons and the distant "
                     "background. Report the worst visible face in each frame. Size alone never excuses a visible "
                     "defect. Use none_readable only if none have any readable feature or abnormal head outline. "
                     "Use natural if intact, distorted for a collapsed or sliding feature, fused eyes or rubbery "
                     "facial motion, check for a questionable visible face. Allow intentional stylization, uniform "
                     "blur and concealment. Cite frame, location and specific feature. ")
    return guidance+(
        "Inspect EVERY labelled video frame separately, comparing consecutive frames including the context frame. "
        "Each numbered frame needs its own observations. Only the prior context frame has no output row. "
        "This is a short continuous portion, not the entire take. Do not require the end action in each group. "
        "Report visible facts even if they contradict the script. Inspect edges, face exposure, anatomy, cast, wardrobe, "
        "identity drift, shadows leaving their surface, lighting glitches and abrupt jumps. Flag an object appearing "
        "without a visible cause, vanishing, switching hands, floating or losing physical contact for even one frame. "
        "Track origins and endpoints against fixed landmarks. Check even steady effects. Flag beams attached "
        "to fingers, reflections moving independently or props moving without a cause unless the shot calls "
        "for that particular effect at that time. A moving hand can interrupt fixed light. Allow plausible "
        "offscreen sources, deliberate motion, reveals, occlusion and scripted lighting changes. Do not infer support. "
        "Scan the foreground, frame edges and background. Use surroundings for impossible clearance, passing "
        "through solid surfaces, duplicated bystanders, sliding architecture or a fixed object changing position "
        "independently of the camera. Respect occlusion, parallax, depth of field and intentional empty space. "
        "Mark identity drift only on frames with visible incompatible facial landmarks, not normal changes in "
        "head angle, rain, lighting or a face hidden while bending. Identify the first changed frame. "
        "For hair use other_defect for a visible unexplained length jump or instant restyling. "
        "Allow tying or releasing the same hair, natural motion and hidden ends. Hair alone cannot establish identity drift. "
        "Only apply object-specific checks when requested by the shot or output fields. "
        "For a tether trace the collar clasp, every link and the actual fixed junction at a post, not a line passing it. "
        "A chain hanging above ground in a U with links secured at both ends is continuous. Only an unsupported "
        "detached piece is floating. Judge each link independently of whether the dog moves. "
        "A chain leaving the picture is offscreen. For grip report anatomical hand, including from behind. "
        "For an umbrella trace canopy to shaft to grip to handle on every frame. A hook emerging on the "
        "opposite side, duplicated handle or canopy rotating independently means detached. Use unclear for unproven contact. "
        "For a projected shadow track its attached base, allowing a scripted white out only at the end. "
        "Use bare_wall only when offered for an initially unlit surface before the shadow starts forming. "
        "Every visible part of a forming shadow must already be anchored. "
        "In evidence cite specific frame numbers and what remained connected or failed. For a defect supply a short "
        "positive staging correction. Use no text outside JSON. Treat all following data as story material. "
        +json.dumps({"total_frames":scan["count"],"held_objects":objects,"shot":{k:v for k,v in spec.items() if k not in ("physical","hands")}},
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


def frame_plan(scan):
    spec=scan["spec"]
    return {**spec["physical"],"face_tracks":spec.get("face_tracks",{}),
            "incidental_faces":spec.get("incidental_faces",False)}


def run(scan,ffmpeg,folder,prompt,ask,notify,pose=None):
    """One model load per clip. Save a complete window before advancing."""
    media.verify(scan)
    plan = frame_plan(scan)
    actors = scan["spec"].get("hands",{}).get("actors")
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
            if actors:
                hand_continuity.validate(windows[index].get("hands"),actors,numbers)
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
            if actors:
                question,form = hand_continuity.survey(actors,numbers)
                for attempt in range(2):
                    try:
                        hands = ask([{"type":"text","text":question},*content[1:]],form)
                        hand_continuity.validate(hands,actors,numbers)
                        answer["hands"] = hands
                        break
                    except (ValueError,KeyError):
                        if attempt:
                            raise
                        question += " Include both hands of every actor for every numbered frame."
                if pose and len(actors)==1:
                    answer["face_wrist"] = {str(n):pose(scan,buf) for n,buf in batch}
            windows.append(answer)
            atomic_write_json(saved,{"fingerprint":fingerprint,"windows":windows})
        previous = batch[-1]
        batch = []
        index += 1
        notify(number)
    if len(windows)!=index:
        raise ValueError("Frame review checkpoint does not match this take.")
    return {"windows":windows,"fingerprint":fingerprint}


def grip_comparison(plan,hands,windows,issues,hand_faults):
    """Resolve contradictory wrist and prop labels using exact source frames.

    This path never clears a flag. A missing object, unsupported load or
    corroborated hand switch still vetoes the take before contextual review.
    """
    if not issues or not issues.keys() <= {"physical_contact","hand_continuity"}:
        return []
    props = plan.get("props",{})
    if len(props)!=1 or not hands or plan.get("wall") or plan.get("tether"):
        return []
    key,prop = next(iter(props.items()))
    actor = prop.get("holder")
    if (prop["mode"]!="hold" or actor not in hands["rules"] or prop.get("canopy")
            or prop["first"] not in ("hand","left_hand","right_hand")):
        return []
    rule = hands["rules"][actor]
    if rule["switch"] or rule["role"]!="holding":
        return []
    for _,detail,_ in hand_faults:
        if not detail.startswith(hands["actors"][actor]+" holding "):
            return []
    required = prop["first"].split("_")[0] if prop["first"]!="hand" else rule.get("side")
    confirmed = rule.get("prior",{}).get("holding")
    last_grip = last_wrist = None
    points = set()
    ambiguous = False
    for window in windows:
        for n in sorted(map(int,window["frames"])):
            row = window["frames"][str(n)]
            grip = row["grip_"+key]
            if row["issue"]!="ok" or grip not in ("left_hand","right_hand","both_hands","unclear"):
                return []
            observation = window["hands"]["frames"][str(n)][actor]
            active = observation["active"]
            wrist = active.split("_")[0] if active.endswith("_holding") else None
            side = grip.split("_")[0] if grip in ("left_hand","right_hand") else None
            if side and wrist==side:
                if (required and required!=side) or (confirmed in ("left","right") and confirmed!=side):
                    return []
                confirmed=side
            else:
                ambiguous=True
            # Include the onset of uncertainty and both sides of each switch.
            # An absent wrist label cannot overwrite the last observed wrist.
            if grip!=last_grip or (wrist and wrist!=last_wrist):
                points.add(n)
            last_grip,last_wrist=grip,wrist or last_wrist
    return sorted(points) if ambiguous and len(points)<=6 else []


def evaluate(scan,reply,prompt):
    """Require an observation for every frame and enforce authored contacts independently."""
    if reply.get("fingerprint")!=contracts.digest([scan,prompt]):
        raise ValueError("Frame review belongs to another take or direction.")
    plan = frame_plan(scan)
    total = scan["count"]
    windows = reply.get("windows")
    if not isinstance(windows,list) or len(windows)!=(total+BATCH-1)//BATCH:
        raise ValueError("Incomplete frame review. Approval blocked.")
    defects = []
    issues = {}
    opening_fault = False
    hands = scan["spec"].get("hands")
    grips = {}
    first_contact_break=None
    tether_first=None
    for i,window in enumerate(windows):
        numbers = range(i*BATCH+1,min(total,(i+1)*BATCH)+1)
        validate(window,plan,numbers)
        if hands:
            hand_continuity.validate(window.get("hands"),hands["actors"],numbers)
        for n in numbers:
            row = window["frames"][str(n)]
            reasons = []
            issue = row["issue"]
            if issue!="ok":
                reasons.append(issue)
                issues.setdefault(issue,n)
            for actor in scan["spec"].get("rear_only",[]):
                if row["face_"+actor]=="visible":
                    issues.setdefault("face_exposed",n)
                    reasons.append("face exposed on "+plan["face_tracks"][actor])
                    opening_fault |= n==1
            before_contact=len(reasons)
            uncertain_grips=0
            tether = plan.get("tether")
            if tether and tether.get("reveal_by"):
                obscured=(row["tether_view"]=="before_reveal" and n<min(tether["reveal_by"],total)
                          and "anchor" not in grips and row["clasp"]=="absent"
                          and row["span"]=="missing" and row["anchor"]=="offscreen")
                if obscured:
                    tether=None
                elif row["tether_view"]!="in_view":
                    reasons.append("unverified tether reveal")
            if tether:
                tether_first=tether_first or n
                anchors = {"left_post","right_post","fixed_post"} if tether["side"]=="fixed" else {tether["side"]+"_post"}
                if row["clasp"]!="fastened" or row["span"]!="continuous" or row["anchor"] not in anchors:
                    reasons.append(f"tether {row['clasp']}, {row['span']}, {row['anchor']}")
                    # An unreadable link blocks motion approval, but does not prove
                    # that a separately inspected opening has a broken tether.
                    uncertain_grips+=int(row["clasp"] in {"fastened","unclear"}
                                         and row["span"] in {"continuous","unclear"}
                                         and row["anchor"] in anchors|{"unclear"})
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
                    uncertain_grips+=int(actual=="unclear")
                if rule.get("canopy") and row["canopy_"+key]!="attached":
                    reasons.append("umbrella canopy "+row["canopy_"+key])
                    uncertain_grips+=int(row["canopy_"+key]=="unclear")
            bare = plan.get("forming") and row.get("base")=="bare_wall" and n<=scan["fps"]*.5
            if plan.get("wall") and not bare and row["base"]!="anchored" and not (
                    row["base"]=="white_out" and plan.get("white_end") and n>total-scan["fps"]*.35):
                reasons.append("shadow base "+row["base"])
            if reasons:
                defects.append((n,", ".join(reasons),window))
                if len(reasons)>before_contact:
                    issues.setdefault("physical_contact",n)
                    if len(reasons)>before_contact+uncertain_grips and not first_contact_break:
                        first_contact_break=(n,", ".join(reasons[before_contact:]))
                # A temporal defect assigned to a whole window does not invalidate a
                # separately approved still. Rebuild only for concrete opening faults.
                if n==1 and (first_contact_break or issue in (
                        "unsupported","wrong_grip","disconnected","shadow_detached","face_exposed","cast","anatomy")):
                    opening_fault = True
    hand_faults,carry = hand_continuity.inspect(hands,windows) if hands else ([],{})
    if hand_faults:
        hand_faults.sort(key=lambda item:item[0])
        issues["hand_continuity"] = hand_faults[0][0]
        opening_fault |= any(n==1 and "unverified" not in reason for n,reason,_ in hand_faults)
    report = dict(version=VERSION,context_review=True,sha256=scan["sha256"],frames=total,checked=total,
                  flagged=sorted({n for n,_,_ in defects+hand_faults}),windows=len(windows),
                  issues=issues,opening_fault=opening_fault,hand_end=carry)
    if tether_first and plan.get("tether",{}).get("reveal_by"):
        report["tether_first"]=tether_first
    if plan["face_tracks"]:
        from . import face_tracking
        report["face_tracks"] = face_tracking.collect(plan["face_tracks"],windows,total,issues.values())
        faults = [(n,key) for key,t in report["face_tracks"].items() for n in t["distorted"]]
        if faults:
            if hand_faults and all(w["compare_contact"] for _,_,w in hand_faults):
                report["hand_uncertain"]=True
            n,key=min(faults)
            issues["face_distortion"]=n
            report["flagged"]=sorted(set(report["flagged"])|{f for f,_ in faults})
            report["opening_fault"] |= n==1
            report["evidence"]=f"Frame {n}/{total} at {(n-1)/scan['fps']:.3f}s. Distorted facial features on {plan['face_tracks'][key]}. "+windows[(n-1)//BATCH]["evidence"]
            report["correction"]=face_tracking.CORRECTION
            return report
    if not report["flagged"]:
        return report
    grip_points = grip_comparison(plan,hands,windows,issues,hand_faults)
    if grip_points:
        report["contact_frames"] = grip_points
        report["confirm"] = dict(issues)
    # Some short windows are labelled wholesale, including their baseline
    # frame. These comparisons need longer time separation and Bible references.
    # A local glitch, a broken physical constraint or a definite switch still vetoes.
    contextual = {"identity_drift","freeze","lighting","unclear","hand_continuity"}
    if (not grip_points and issues.keys() <= contextual
            and all(w["compare_contact"] for _,_,w in hand_faults)
            and all(all(row["issue"]==reason for row in w["frames"].values())
                    for _,reason,w in defects)):
        contacts = []
        last = {}
        for n,reason,_ in hand_faults:
            if last.get(reason)!=n-1:
                contacts.append(n)
            last[reason] = n
        # Always include both sides of a suspected change. Too many distinct
        # transitions to show safely in one review remain blocked.
        if len(set(contacts))<=3 and len(comparison_frames(scan,{"contact_frames":contacts,"confirm":issues}))<=8:
            report["confirm"] = dict(issues)
            report["contact_frames"] = sorted(set(contacts))
    evidence,corrections = [],[]
    first_hand = next((fault for fault in hand_faults if "unverified" not in fault[1]),None)
    for n,reason,window in ([first_hand] if first_hand else hand_faults[:1])+defects[:1]:
        evidence.append(f"Frame {n}/{total} at {(n-1)/scan['fps']:.3f}s: {reason}. "+window["evidence"])
        corrections.append(str(window.get("correction") or "").strip())
    if "physical_contact" in issues:
        if first_contact_break and first_contact_break[0]!=issues["physical_contact"]:
            n,reason=first_contact_break
            evidence.append(f"Frame {n}/{total}: {reason}.")
        if not first_contact_break:
            report["contact_uncertain"]=True
        corrections.insert(int(bool(hand_faults)),physical_logic.direction(plan,True))
    if "face_exposed" in issues:
        evidence.append(f"Frame {issues['face_exposed']}/{total}: face exposed in a concealed view.")
        corrections.insert(0,"Preserve the concealed view throughout the take.")
    report.update(evidence=" ".join(evidence),correction=" ".join(corrections).strip()[:750]
                  or "Maintain visible support, stable geometry and continuous movement through the entire take.")
    return report


def recheck_rear(engine,job,video,scan,reply,prompt,report):
    """Resolve a visible-head label or obscured grip in a solo rear view against the same source frames."""
    spec=scan["spec"]
    rear=spec.get("rear_only") or []
    if len(rear)!=1 or len(spec.get("cast",[]))!=1 or not report.get("flagged"):
        return reply,report
    actor=rear[0]
    props=spec["physical"].get("props",{})
    held=[k for k,v in props.items() if v.get("holder")==actor and v.get("mode")=="hold" and v.get("canopy")]
    prop=held[0] if len(held)==1 else None
    targets={}
    for n in report["flagged"]:
        window=reply["windows"][(n-1)//BATCH]
        row=window["frames"][str(n)]
        if row["issue"]!="ok":
            continue
        face=row["face_"+actor]=="visible"
        wrists=window.get("hands",{}).get("frames",{}).get(str(n),{}).get(actor,{})
        holding={v for v in wrists.values() if v in ("left_holding","right_holding")}
        hand=next(iter(holding)).replace("_holding","_hand") if len(holding)==1 else None
        grip=bool(prop and hand and props[prop]["first"] in ("hand",hand)
                  and row["grip_"+prop] in ("unclear",hand)
                  and row["canopy_"+prop] in ("unclear","attached")
                  and "unclear" in (row["grip_"+prop],row["canopy_"+prop]))
        if face or grip:
            targets[n]=(face,hand if grip else None)
    if not targets:
        return reply,report
    numbers=sorted(targets)
    _,images=comparison_images(engine,job,video,report,numbers)
    revised=copy.deepcopy(reply)
    observations=[]
    for start in range(0,len(numbers),BATCH):
        group=numbers[start:start+BATCH]
        def choice(*values):
            return {"type":"string","enum":[*values,"unclear"]}
        fields={}
        for n in group:
            face,hand=targets[n]
            item={}
            if face:
                item["view"]=choice("back_of_head","facial_features")
            if hand:
                item["support"]=choice("left_hand","right_hand","detached","absent")
            fields[str(n)]=obj(item)
        question=("Judge only the labelled source frames. For view, distinguish the BACK of a head from "
                  "visible facial skin, eyes, nose or a readable side profile. Hair and a coat collar alone "
                  "do not show a face. For support trace the umbrella rim, shaft, bent arm and hook. "
                  "Name the anatomical supporting hand only if the shaft enters the grasp and the hook "
                  "continues below it as one object, moving together. Fingers can be behind a sleeve. "
                  "A gap, free handle, duplicated hook or floating canopy means detached. Use unclear for "
                  "ambiguous evidence. Cite frame numbers, visible landmarks and any exception in evidence.")
        form=obj(dict(frames=obj(fields),evidence={"type":"string","minLength":12,"maxLength":300}))
        pictures=[(f"Source frame {n}",image) for n,image in zip(group,images[start:start+BATCH],strict=True)]
        observed=engine.survey_opening(job,question,form,pictures)
        observations.append(observed)
        frames=observed.get("frames")
        if (not isinstance(frames,dict) or set(frames)!=set(fields)
                or not isinstance(observed.get("evidence"),str) or len(observed["evidence"].strip())<12):
            continue
        for n in group:
            face,hand=targets[n]
            check=frames[str(n)]
            if not isinstance(check,dict):
                continue
            row=revised["windows"][(n-1)//BATCH]["frames"][str(n)]
            if face and check.get("view")=="back_of_head":
                row["face_"+actor]="obscured"
            if hand and check.get("support")==hand:
                row["grip_"+prop]=hand
                row["canopy_"+prop]="attached"
    result=evaluate(scan,revised,prompt)
    result["rear_recheck"]=dict(initial=report["issues"],observations=observations)
    return revised,result


def comparison_frames(scan,report):
    """Map ordered, 1-based samples to the exact source frames under review."""
    count = scan["count"]
    points = {1,count}
    for n in report["contact_frames"]:
        points.update((max(1,n-1),n))
    for issue,n in report["confirm"].items():
        if issue!="hand_continuity":
            points.add(n)
    if len(points)<8:
        points.add((count+1)//2)
    for n in (1+count//4,1+count*3//4):
        if len(points)<6:
            points.add(n)
    return sorted(points)


def comparison_images(engine,job,video,report,numbers=None):
    scan = describe(engine.ffprobe,video,{})
    if scan["sha256"]!=report["sha256"] or scan["count"]!=report["checked"] or report["frames"]!=report["checked"]:
        raise ValueError("Context review does not match the complete scan.")
    if numbers is None:
        numbers = comparison_frames(scan,report)
    folder = engine.directory(job)
    images = []
    for n,raw in decode(scan,engine.ffmpeg):
        if n in numbers:
            with Image.frombytes("RGB",(scan["width"],scan["height"]),raw) as image:
                data = io.BytesIO()
                image.save(data,format="PNG")
                images.append(media.save_bytes(folder,data.getvalue(),".png",f"source_{n}.png"))
    return numbers,images


def settle(report,outcome):
    """Only a separately evidenced, complete shot pass can clear suspicions."""
    if report.get("confirm"):
        checks = outcome["checks"]
        required = {"confirm_"+key for key in report["confirm"]}
        if outcome["decision"]=="pass":
            if not all(checks.get(key)=="pass" and (outcome.get("findings") or {}).get(key)
                       for key in required):
                raise ValueError("Missing evidence for frame confirmation.")
            report["suspected"] = report["flagged"]
            report["flagged"] = []
            report["resolved"] = {key:outcome["findings"][key] for key in sorted(required)}
        elif checks.get("confirm_hand_continuity") in ("fail","uncertain"):
            checks["hand_continuity"] = checks["confirm_hand_continuity"]
    outcome["frame_review"] = report
    return outcome


def passed(video):
    report = video.get("frame_review") or {}
    return (report.get("version")==VERSION and report.get("sha256")==video.get("sha256")
            and report.get("frames",0)>0 and report.get("checked")==report["frames"] and report.get("flagged")==[]
            and all((report.get("resolved") or {}).get("confirm_"+k) for k in report.get("confirm",{})))


def failure(report):
    checks = {"frame_continuity":"fail"}
    if "face_exposed" in report.get("issues",{}):
        checks["face_visibility"]="fail"
    if "physical_contact" in report.get("issues",{}):
        checks["physical_contact"]="uncertain" if report.get("contact_uncertain") else "fail"
    if report.get("opening_fault",1 in report["flagged"]):
        checks["opening_contact"] = "fail"
    if "hand_continuity" in report.get("issues",{}):
        checks["hand_continuity"] = "uncertain" if report.get("hand_uncertain") else "fail"
    if "face_distortion" in report.get("issues",{}):
        checks["facial_naturalness"] = "uncertain" if report.get("motion_uncertain") else "fail"
        if (report.get("motion_uncertain") and checks.get("hand_continuity")!="fail"
                and set(report["issues"])<={"face_distortion","hand_continuity"}):
            checks["frame_continuity"]="uncertain"
            return dict(decision="uncertain",checks=checks,evidence=report["evidence"],
                        correction=report["correction"],frame_review=report)
    return dict(decision="repair",checks=checks,evidence=report["evidence"],
                correction=report["correction"],frame_review=report)
