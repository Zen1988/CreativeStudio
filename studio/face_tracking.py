"""Compare each visible performer to their own portrait across interruptions in visibility."""
import copy
from itertools import groupby

from . import frame_review


CORRECTION = ("Anchor each actor to their own Bible portrait. Preserve eye spacing, eyelid shape, cheek "
              "volume, nose and jaw outline through turns. Stagger the walking lanes, ease the camera move "
              "and keep foreground objects clear of eyes where the script permits. After an obstruction "
              "resume the same face, angle, glasses and expression.")


def motion_windows(track, count, fps):
    """Check every suspect frame, bounded by context from BOTH sides of a short event."""
    for _,run in groupby(enumerate(track["distorted"]),lambda pair:pair[1]-pair[0]):
        event=[n for _,n in run]
        first,last=event[0],event[-1]
        # A damaged guide, lingering change or missing endpoint cannot be excused by motion.
        if first==1 or last==count or len(event)>max(1,round(fps*.4)):
            continue
        margin=max(2,round(fps*.25))
        context={max(1,first-margin),first-1,last+1,min(count,last+margin)}
        for start in range(0,len(event),5):
            group=event[start:start+5]
            yield group,sorted(context.union(group))


def motion_survey(name,targets,followup=False):
    prompt=(f"Inspect only {name}, identified by the portrait. Evaluate source frames {targets} individually. "
            "Compare with the earlier and later source views. Separate uniform directional smear shared with "
            "nearby moving edges from local displacement of an eye, cheek, mouth or jaw relative to the skull. "
            "A passing hand can cover a landmark. Occlusion needs a visible foreground boundary. "
            "Look for a split, stretched or sliding feature underneath or beside any blur. If present even "
            "once use warped, even if the next view recovers. Soft focus alone is insufficient. "
            "Cite frame numbers, the moving edges and the visible facial geometry. Use exit only if the "
            "same subject visibly leaves the image without returning. Never substitute a bystander. "
            "Use unclear if the source does not establish the cause.")
    def choice(*options):
        return {"type":"string","enum":list(options)}
    detail={"type":"string","minLength":1,"maxLength":280}
    labels={"before":choice("clear","warped","unclear"),
            "frames":frame_review.obj({str(n):choice("directional_blur","occlusion","warped","unclear")
                                       for n in targets}),
            "after":choice("same","exit","changed","unclear"),
            "local_deformation":choice("present","absent","unclear")}
    if followup:
        prompt=(f"Follow {name} from the reference photo. Classify each source image by its number. "
                f"Before {targets[0]}: clear if facial geometry is readable, warped if deformed. "
                f"For {targets}: occlusion = hand or another foreground edge covers features; "
                "directional_blur = nearby edges streak together; warped = a distorted landmark even "
                "when motion or a hand is present. A single local warp takes priority over blur. "
                f"After {targets[-1]}: same = original shape, exit = leaves view, changed = altered shape. "
                "Set local_deformation to present for any visible stretched, sliding or doubled feature, "
                "absent for intact geometry. Use unclear for insufficient visual evidence. "
                "Give two short observations under 25 words each for movement and facial landmarks.")
        return prompt,frame_review.obj({**labels,"motion_evidence":detail,"landmark_evidence":detail})
    return prompt,frame_review.obj({"motion_evidence":detail,"landmark_evidence":detail,**labels})


def landmark_survey(name,targets):
    prompt=(f"Locate any facial deformation on {name} in source frames {targets}. Compare to adjacent "
            "frames and the portrait. Specify the first source frame and landmark showing a local warp. "
            "Warp means a facial feature slides, splits, melts or stretches relative to the head. "
            "A covering hand, movement of the whole head and motion streaks are not warped landmarks. "
            "Use none for both fields if the only change is motion or a passing obstruction. "
            "Use unclear for insufficient evidence. State the observed change briefly.")
    def choice(*options):
        return {"type":"string","enum":list(options)}
    return prompt,frame_review.obj({
        "first_warp":choice("none",*(str(n) for n in targets),"unclear"),
        "landmark":choice("none","eye","nose","mouth","cheek","jaw","other","unclear"),
        "observation":{"type":"string","minLength":1,"maxLength":240}})


def conflicting_motion(result,targets):
    frames=result.get("frames") or {}
    return (bool(targets) and result.get("local_deformation")=="present"
            and result.get("before")=="clear" and result.get("after") in ("same","exit")
            and isinstance(frames,dict) and set(frames)=={str(n) for n in targets}
            and all(v in ("occlusion","directional_blur") for v in frames.values()))


def classify_motion(result,targets,localization=None):
    frames=result.get("frames") or {}
    if not isinstance(frames,dict):
        return "uncertain"
    if (result.get("before")=="warped" or result.get("after")=="changed" or "warped" in frames.values()):
        return "distortion"
    conflict=conflicting_motion(result,targets)
    if conflict:
        proof=localization or {}
        feature=proof.get("landmark")
        where=proof.get("first_warp")
        if len(str(proof.get("observation") or "").strip())<12:
            return "uncertain"
        if where in frames and feature in ("eye","nose","mouth","cheek","jaw","other"):
            return "distortion"
        if (where,feature)!=("none","none"):
            return "uncertain"
    if (set(frames)!={str(n) for n in targets}
            or not all(x in ("directional_blur","occlusion") for x in frames.values())
            or result.get("before")!="clear" or result.get("after") not in ("same","exit")
            or (not conflict and result.get("local_deformation")!="absent")):
        return "uncertain"
    for field in ("motion_evidence","landmark_evidence"):
        text=str(result.get(field) or "").strip().lower()
        if len(text)<12 or text in ("not applicable","not visible in frame"):
            return "uncertain"
    return "motion"


def resolve_motion(engine,job,video,scan,reply,prompt,report):
    """Reinterpret only confirmed transient readings. Keep original windows and all other vetoes."""
    tracks=report.get("face_tracks",{})
    portraits=job.get("face_portraits",{})
    groups=[(key,targets,context) for key,track in tracks.items() if portraits.get(key)
            for targets,context in motion_windows(track,scan["count"],scan["fps"])]
    if not groups:
        return report
    numbers=sorted({n for _,_,context in groups for n in context})
    _,images=frame_review.comparison_images(engine,job,video,report,numbers)
    frames=dict(zip(numbers,images,strict=True))
    adjusted=copy.deepcopy(reply)
    observations=[]
    for key,targets,context in groups:
        args=job,key,tracks[key]["name"],portraits[key],[(n,frames[n]) for n in context],targets
        result=engine.survey_face_motion(*args)
        verdict=classify_motion(result,targets)
        observation=dict(actor=key,targets=targets,context=context)
        if verdict=="uncertain" and all(result.get(k)=="unclear" for k in ("before","after","local_deformation")):
            # A constrained response can exhaust the prose fields and default
            # all labels to unclear. Request classifications first, once.
            observation["initial"]=result
            result=engine.survey_face_motion(*args,followup=True)
            verdict=classify_motion(result,targets)
        if conflicting_motion(result,targets):
            observation["localization"]=engine.locate_face_warp(*args)
            verdict=classify_motion(result,targets,observation["localization"])
        observation.update(verdict=verdict,result=result)
        observations.append(observation)
        if verdict=="motion":
            for n in targets:
                row=adjusted["windows"][(n-1)//frame_review.BATCH]["frames"][str(n)]
                row["face_"+key]="obscured"
    updated=frame_review.evaluate(scan,adjusted,prompt)
    updated["motion_review"]=observations
    if "face_distortion" in updated["issues"]:
        first=updated["issues"]["face_distortion"]
        disputed=[obs for obs in observations if first in obs["targets"] and obs["verdict"]!="motion"]
        if disputed:
            obs=disputed[0]
            detail=obs["result"]
            updated["evidence"]=(f"{tracks[obs['actor']]['name']} · frames {obs['targets']} · "
                                 f"{obs['verdict']}. {detail.get('motion_evidence','')} "
                                 f"{detail.get('landmark_evidence','')}")
            if obs.get("localization"):
                proof=obs["localization"]
                updated["evidence"]=(f"Landmark check ({proof.get('first_warp')}, {proof.get('landmark')}). "
                                     f"{proof.get('observation','')} "+updated["evidence"])
        unresolved={(obs["actor"],n) for obs in observations if obs["verdict"]=="uncertain" for n in obs["targets"]}
        if all((key,n) in unresolved for key,t in updated["face_tracks"].items() for n in t["distorted"]):
            updated["motion_uncertain"]=True
            updated["correction"]="Keep the face readable before and after the gesture. Ease the motion and keep the camera steady."
    if report.get("wrist_cross_check"):
        updated["wrist_cross_check"]=report["wrist_cross_check"]
    return updated


def collect(actors,windows,total):
    tracks={}
    for key,name in actors.items():
        visible,distorted,unclear,returns=[],[],[],[]
        for n in range(1,total+1):
            status=windows[(n-1)//frame_review.BATCH]["frames"][str(n)]["face_"+key]
            if status=="obscured":
                continue
            if status=="distorted":
                distorted.append(n)
            if status=="unclear":
                unclear.append(n)
            if visible and visible[-1]!=n-1:
                returns.append([visible[-1],n])
            visible.append(n)
        # Keep the first reappearance AND a slightly later view. Even a brief
        # deformation can settle before the next evenly spaced sample.
        points=set(unclear)
        if visible:
            points.update([visible[0],visible[len(visible)//2],visible[-1]])
        for before,after in returns:
            points.update([before,after])
            points.add(next((n for n in visible if n>=after+3),visible[-1]))
        tracks[key]=dict(name=name,distorted=distorted,returns=returns,frames=sorted(points))
    return tracks


def survey(name,numbers):
    prompt=(f"Inspect only {name}. Compare the labelled Bible portrait with the chronological source frames "
            f"{numbers}. Other people are separate identities. Track eye spacing, eyelids, nose bridge, "
            "cheekbones, mouth and jaw shape. Examine the first readable view after each obstruction. "
            "A different face in the same clothes is a mismatch. A stretched eye or melting cheek in a single "
            "frame is distorted even if it recovers. Allow perspective, expression, blinking and lighting. "
            "Cite frame numbers and actual visible geometry separately for the eyes and lower face. "
            "Gaze, action, hair and costume cannot establish facial consistency. "
            "Judge only views where this actor is readable. An exit or covered face is not a change of identity. "
            "Ignore absent views and other people. If no readable view exists use unclear.")
    detail={"type":"string","minLength":1,"maxLength":240}
    return prompt,frame_review.obj({"eyes":detail,"contour":detail,
           "identity":{"type":"string","enum":["same","different","unclear"]},
           "geometry":{"type":"string","enum":["stable","distorted","unclear"]}})


def compare(engine,job,video,report,assets):
    tracks=report["face_tracks"]
    numbers=sorted({n for t in tracks.values() for n in t["frames"]})
    if not numbers:
        return {}
    _,images=frame_review.comparison_images(engine,job,video,report,numbers)
    frames=dict(zip(numbers,images,strict=True))
    findings={}
    for key,t in tracks.items():
        points=t["frames"]
        if not points:
            continue
        pictures=assets[key].get("images") or []
        ref=next((r for role in ("identity_photo","face_closeup") for r in pictures
                  if r.get("role")==role),pictures[0] if pictures else None)
        if not ref:
            return {"decision":"uncertain","checks":{"face_continuity":"uncertain"},
                    "evidence":"Missing portrait for "+t["name"],"correction":CORRECTION}
        # Each bounded group keeps the same portrait and earliest visible sample.
        groups=[points[:7]]+[[points[0],*points[i-1:i+5]] for i in range(7,len(points),5)]
        for group in groups:
            result=engine.survey_face_track(job,key,t["name"],ref,[(n,frames[n]) for n in group])
            evidence=f"{t['name']} · frames {group}. "+str(result.get("eyes",""))+" "+str(result.get("contour",""))
            findings.setdefault(key,[]).append(evidence)
            failed=result.get("identity")=="different" or result.get("geometry")=="distorted"
            if (failed or result.get("identity")!="same" or result.get("geometry")!="stable"
                    or any(str(result.get(k) or "").strip().lower() in ("","unclear","none","n/a","pass")
                           for k in ("eyes","contour"))):
                return dict(decision="repair" if failed else "uncertain",
                            checks={"face_continuity":"fail" if failed else "uncertain"},
                            evidence=evidence,correction=CORRECTION,findings={"face_continuity":findings})
    return {"decision":"pass","checks":{"face_continuity":"pass"},"findings":{"face_continuity":findings}}
