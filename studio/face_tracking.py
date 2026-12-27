"""Compare each visible performer to their own portrait across interruptions in visibility."""
import copy
from itertools import groupby

from . import frame_review


CORRECTION = ("Anchor each actor to their own Bible portrait. Preserve eye spacing, eyelid shape, cheek "
              "volume, nose and jaw outline through turns. Stagger the walking lanes, ease the camera move "
              "and keep foreground objects clear of eyes where the script permits. After an obstruction "
              "resume the same face, angle, glasses and expression.")

EXTRA_FIX = ("Give background performers stable human facial proportions and subtle natural expressions. "
             "Separate their profiles from crossing edges and simplify incidental movement.")


def review_extras(engine,job,video,reply,report):
    """Check questionable incidental faces at source resolution against nearby frames."""
    suspects = {int(n):row["other_faces"] for w in reply["windows"] for n,row in w["frames"].items()
                if row.get("other_faces") in ("distorted","check")}
    if not suspects:
        return
    count=report["frames"]
    def context(n):
        return {max(1,n-1),n,min(count,n+1)}
    numbers=sorted(set().union(*(context(n) for n in suspects)))
    _,images=frame_review.comparison_images(engine,job,video,report,numbers)
    frames=dict(zip(numbers,images,strict=True))
    findings=[]
    bad=[]
    targets=sorted(suspects)
    for i in range(0,len(targets),3):
        group=targets[i:i+3]
        samples=sorted(set().union(*(context(n) for n in group)))
        schema=frame_review.obj({str(n):frame_review.obj({
            "appearance":{"type":"string","enum":["natural","unreadable","distorted","unclear"]},
            "location_and_feature":{"type":"string","minLength":1,"maxLength":160}}) for n in group})
        prompt=(f"Inspect every incidental human face at source frames {group} against adjacent views. "
                "Include people passing behind the main action, even small faces. Locate the least natural face "
                "and describe visible head contour, eye alignment, mouth and jaw. Distorted means visibly melted, "
                "nonhuman or sliding features inconsistent with the scene style. Uniform blur, a turn and "
                "occlusion are normal. Unreadable requires no discernible features AND no malformed outline. "
                "If a visible defect remains doubtful use unclear. Do not require a portrait.")
        observations=engine.survey_incidental(job,prompt,schema,[(f"Frame {n}",frames[n]) for n in samples])
        for n in group:
            obs=observations[str(n)]
            status=obs["appearance"]
            if not obs["location_and_feature"].strip() or (status=="unreadable" and suspects[n]=="distorted"):
                status="unclear"
            findings.append(dict(frame=n,initial=suspects[n],status=status,evidence=obs["location_and_feature"]))
            if status not in ("natural","unreadable"):
                bad.append(findings[-1])
    report["incidental_review"]=findings
    if not bad:
        return
    first=next((item for item in bad if item["status"]=="distorted"),bad[0])
    report["issues"]["incidental_face"]=first["frame"]
    report["flagged"]=sorted(set(report["flagged"])|{item["frame"] for item in bad})
    report["opening_fault"] |= any(item["frame"]==1 and item["status"]=="distorted" for item in bad)
    report["evidence"]=(report.get("evidence","")+f" Background face at frame {first['frame']}: "+first["evidence"]).strip()
    report["correction"]=(report.get("correction","")+" "+EXTRA_FIX).strip()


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


def collect(actors,windows,total,events=()):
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
        points=set(unclear+distorted)
        if visible:
            center=visible[len(visible)//2]
            points.update([visible[0],center,visible[-1]])
            # Compare movement across the midpoint and around independently
            # detected faults even when the broad scan labelled a face visible.
            for n in set(events) | ({center} if not returns else set()):
                points.update(p for p in (n-1,n,n+1) if p in visible)
        # Include clear views on both sides of a smear even if the tracker never marked
        # the actor absent. A sharp new face can persist after the movement settles.
        if distorted:
            clear=[n for n in visible if n not in distorted and n not in unclear]
            for _,run in groupby(enumerate(distorted),lambda pair:pair[1]-pair[0]):
                event=[n for _,n in run]
                points.update([n for n in clear if n<=event[0]-3][-1:])
                points.update([n for n in clear if n>=event[-1]+3][:1])
        for before,after in returns:
            points.update([before,after])
            points.add(next((n for n in visible if n>=after+3),visible[-1]))
        tracks[key]=dict(name=name,distorted=distorted,returns=returns,frames=sorted(points))
    return tracks


def remember(take,review):
    """Bind each individually cleared actor to this exact still and Bible revision."""
    if not take.get("image"):
        return
    # Motion-only retries copy the guide, but rebuild the take dictionary.
    # Do not mutate the source guide shared by earlier versions of the cut.
    image=take["image"]=dict(take["image"])
    image.pop("approved_faces",None)
    checks=review.get("checks",{})
    if (not take.get("image_pass") or not image.get("sha256") or review.get("decision")!="pass"
            or checks.get("face_match")!="pass" or any(x in ("fail","uncertain") for x in checks.values())):
        return
    slots=review.get("face_slots",{})
    for key,digest in review.get("reviewed_portraits",{}).items():
        slot=slots.get(key)
        if (digest and type(slot) is int and slot>0 and list(slots.values()).count(slot)==1
                and review.get("face_identities",{}).get(key)=="same" and checks.get("opening_face_"+key)=="pass"):
            image.setdefault("approved_faces",{})[key]=dict(sha256=image["sha256"],portrait=digest,slot=slot)


def appearances(take):
    image=take.get("image") or {}
    if (not take.get("image_pass") or not image.get("path") or not image.get("sha256")
            or image["sha256"] in take.get("rejected_portraits",[])):
        return {}
    return {k:dict(record,path=image["path"]) for k,record in image.get("approved_faces",{}).items()
            if record["sha256"]==image["sha256"]}


def restore(state,key):
    """Recover the approved face slots if a saved retry retained only a media reference."""
    take=state["takes"][key]
    digest=(take.get("image") or {}).get("sha256")
    if not digest or not take.get("image_pass") or appearances(take):
        return
    for review in reversed(state.get("reviews",[])):
        if review.get("id")!=key or review.get("stage")!="image" or review.get("sha256")!=digest:
            continue
        if not any(review.get(k) for k in ("withdrawn","superseded_by_direction","superseded_by_split")):
            remember(take,review)
        break


def earlier_faces(state,index,assets):
    """Retain the first cleared appearance, so gradual changes cannot move the reference."""
    cast=state["shots"][index].get("incoming",{}).get("cast",[])
    found={}
    for shot in state["shots"][:index]:
        take=state.get("takes",{}).get(shot["id"],{})
        if not take.get("video_pass") or take.get("hold"):
            continue
        for key,record in appearances(take).items():
            if key not in cast or key in found:
                continue
            pictures=(assets.get(key,{}).get("approved") or {}).get("images",[])
            if any(r.get("sha256")==record["portrait"] for r in pictures):
                found[key]=record
    return found


def appearance_check(name,anchor):
    label=f"Approved still · {name} is person {anchor['slot']} from screen left in this still only"
    prompt=(" Separately compare this actor with the labelled approved still. Locate the actor afresh in "
            "each new view. Screen position can change. In continuity_evidence cite visible landmarks and "
            "any unexplained age shift. Use continuity=same for matching facial structure and apparent age, "
            "different for a concrete unexplained change, unclear for insufficient evidence. Allow direction, "
            "lighting, expression, natural grooming and scripted aging. A match cannot override a Bible mismatch.")
    fields={"continuity_evidence":{"type":"string","minLength":1,"maxLength":220},
            "continuity":{"type":"string","enum":["same","different","unclear"]}}
    return label,prompt,fields


def continuity_result(obs):
    proof=str(obs.get("continuity_evidence") or "").strip()
    if len(proof)<12:
        return "unclear"
    return obs.get("continuity","unclear")


def survey(name,numbers,anchor=None):
    prompt=(f"Inspect only {name}. Compare the labelled Bible portrait with the chronological source frames "
            f"{numbers}. Other people are separate identities. Track eye spacing, eyelids, nose bridge, "
            "cheekbones, mouth and jaw shape. Examine the first readable view after each obstruction. "
            "A different face in the same clothes is a mismatch. A stretched eye or melting cheek in a single "
            "frame is distorted even if it recovers. Look for drifting pupils, melted teeth, pasted facial "
            "edges or a mouth sliding independently of the jaw. Check that both eyes track the same target. "
            "Allow perspective, expression, blinking and lighting. "
            "Cite frame numbers and actual visible geometry separately for the eyes and lower face. "
            "Gaze, action, hair and costume cannot establish facial consistency. "
            "Judge only views where this actor is readable. An exit or covered face is not a change of identity. "
            "Ignore absent views and other people. If no readable view exists use unclear.")
    detail={"type":"string","minLength":1,"maxLength":240}
    extra={}
    if anchor:
        _,instruction,extra=appearance_check(name,anchor)
        prompt+=instruction
    return prompt,frame_review.obj({"eyes":detail,"contour":detail,**extra,
           "identity":{"type":"string","enum":["same","different","unclear"]},
           "geometry":{"type":"string","enum":["stable","distorted","unclear"]}})


def compare(engine,job,video,report,assets,approved=None):
    tracks=report["face_tracks"]
    numbers=sorted({n for t in tracks.values() for n in t["frames"]})
    if not numbers:
        return {}
    _,images=frame_review.comparison_images(engine,job,video,report,numbers)
    frames=dict(zip(numbers,images,strict=True))
    findings,verdicts,errors={},{},[]
    identity_changes={}
    for key,t in tracks.items():
        points=t["frames"]
        if not points:
            continue
        pictures=assets[key].get("images") or []
        ref=next((r for role in ("identity_photo","face_closeup") for r in pictures
                  if r.get("role")==role),pictures[0] if pictures else None)
        if not ref:
            errors.append("Missing portrait for "+t["name"])
            findings[key]=[errors[-1]]
            verdicts[key]="uncertain"
            continue
        anchor=(approved or {}).get(key)
        if anchor and anchor["portrait"]!=ref.get("sha256"):
            anchor=None
        verdicts[key]="pass"
        # Each bounded group keeps the same portrait and earliest visible sample.
        groups=[points[:7]]+[[points[0],*points[i-1:i+5]] for i in range(7,len(points),5)]
        for group in groups:
            result=engine.survey_face_track(job,key,t["name"],ref,[(n,frames[n]) for n in group],
                                            **({"anchor":anchor} if anchor else {}))
            evidence=f"{t['name']} · frames {group}. "+str(result.get("eyes",""))+" "+str(result.get("contour",""))
            evidence+=f" Identity {result.get('identity')}, geometry {result.get('geometry')}."
            continuity=continuity_result(result) if anchor else "same"
            if anchor:
                evidence+=f" Approved still {continuity}. {result.get('continuity_evidence','')}"
            findings.setdefault(key,[]).append(evidence)
            changed=continuity=="different" or result.get("identity")=="different"
            if changed:
                identity_changes[key]=t["name"]
            failed=changed or result.get("geometry")=="distorted"
            if (failed or continuity!="same" or result.get("identity")!="same" or result.get("geometry")!="stable"
                    or any(str(result.get(k) or "").strip().lower() in ("","unclear","none","n/a","pass")
                           for k in ("eyes","contour"))):
                if verdicts[key]!="fail":
                    verdicts[key]="fail" if failed else "uncertain"
                errors.append(evidence)
    status="fail" if "fail" in verdicts.values() else "uncertain" if errors else "pass"
    return dict(decision={"fail":"repair","uncertain":"uncertain","pass":"pass"}[status],
                checks={"face_continuity":status},findings={"face_continuity":findings},
                face_verdicts=verdicts,identity_changes=identity_changes,evidence=" ".join(errors),correction=CORRECTION if errors else "")


def combine(outcome,comparison):
    """Keep both diagnoses. A clean portrait cannot clear a physical fault or vice versa."""
    if not comparison:
        return outcome
    outcome.setdefault("findings",{}).update(comparison["findings"])
    outcome["face_verdicts"]=comparison["face_verdicts"]
    outcome["checks"].update(comparison["checks"])
    if comparison["decision"]!="pass":
        if outcome["decision"]=="pass":
            outcome.update(decision=comparison["decision"],evidence=comparison["evidence"],correction=CORRECTION)
        else:
            if comparison["decision"]=="repair":
                outcome["decision"]="repair"
            outcome["evidence"]=(outcome.get("evidence","")+" "+comparison["evidence"]).strip()
            if CORRECTION not in outcome.get("correction",""):
                outcome["correction"]=(outcome.get("correction","")+" "+CORRECTION).strip()
    if comparison.get("identity_changes"):
        outcome["identity_changes"]=comparison["identity_changes"]
        names=", ".join(comparison["identity_changes"].values())
        outcome["evidence"]=f"Identity mismatch reported for {names}. "+outcome["evidence"]
    return outcome
