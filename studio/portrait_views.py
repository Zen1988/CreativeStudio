"""Source-bound alternate camera angles. Generated views never replace the master."""
import json
from pathlib import Path

from PIL import Image

from . import contracts, frame_review, media, opening_review, still_models
from .atomic_write import atomic_write_json
from .comfy import outputs_of

ANGLES = ("profile", "three_quarter")


def master(asset):
    item = opening_review._portrait(asset)
    if item and item.get("role") in ("identity_photo", "face_closeup") and item.get("sha256"):
        return item


def prompt(angle, side, variant=0):
    if angle not in ANGLES or side not in ("left", "right"):
        raise ValueError("Unknown portrait angle.")
    pose = (f"strict 90 degree side profile looking to the {side} edge of the picture. "
            f"The nose points exactly {side}. Only one eye is visible, the far eye is completely hidden"
            if angle == "profile" else
            f"three-quarter portrait turned 45 degrees towards the {side} edge of the picture. "
            "Both eyes visible, far cheek foreshortened. Gaze follows the head")
    if variant==2:
        return ("Single close portrait of the main subject in the foreground. "+pose+". "
                "Preserve natural eyes, facial proportions, original apparent age and expression. "
                "Bare face with no added objects. Frame closely from head to shoulders. "
                "Neutral background, daylight, natural exposure. Only the foreground subject.")
    if variant:
        return ("Rotate only the camera to produce a "+pose+". Close-up of exactly the same subject "
                "from this photograph, as if taken a second later. Preserve original age, lighting, "
                "mood, expression, natural dark irises, distinctive facial proportions, clothing, hair "
                "and background. Keep existing accessories only. One head only, centered in frame. "
                "Real skin texture. No skin smoothing or retouching.")
    return ("Change the camera viewpoint around the same subject from reference 1 to a "+pose+". "
            "One single close-up photograph, eye level, whole head, neck and top of shoulders only. "
            "Same exact individual, facial structure, apparent age, brows, eyelids, nose tip, cheekbones, "
            "lips, jaw, skin texture and hair as the reference. Keep existing accessories only. Preserve natural asymmetry, "
            "pores and age lines. Soft neutral daylight. Simple grey backdrop. No text, panels or other people.")


def graph(ref, angle, side, variant=0,focus=None):
    seed = int(contracts.digest([ref["sha256"],angle,side,variant])[:12],16)
    g = still_models.graph("flux2",dict(width=768,height=896,seed=seed,
                                     prompt=prompt(angle,side,variant),image_ingredients=[ref]))
    if focus:
        # Isolate the actual subject when the published image contains onlookers.
        x,y,w,h=focus
        g["subject"]=dict(class_type="ImageCrop",inputs=dict(image=["ref_0",0],x=x,y=y,width=w,height=h))
        g["scale_0"]["inputs"]["image"]=["subject",0]
    g["sampler"]["inputs"]["sampler_name"] = "euler"
    g["scale_0"]["inputs"].update(megapixels=.55,upscale_method="lanczos",resolution_steps=16)
    return g


def directory(root, ref):
    return Path(root)/"portrait_views"/contracts.digest([ref["sha256"],still_models.FLUX2,"v1"])


def generate(studio, job, actor, ref, angle, side, variant=0,focus=None,*,model=None):
    from .director import child
    media.verify(ref)
    from . import profile_casting
    if model and (angle!="profile" or focus):
        raise ValueError("Casting requires the complete original portrait.")
    workflow = profile_casting.graph(ref,side,model,variant) if model else graph(ref,angle,side,variant,focus)
    key = contracts.digest(workflow)
    root = directory(studio.project_root(job["project_id"]),ref)
    root.mkdir(parents=True,exist_ok=True)
    record = root/(key+".json")
    if record.exists():
        item = json.loads(record.read_bytes())
        if (item["source"],item["angle"],item["side"],item["workflow"]) != (ref["sha256"],angle,side,key):
            raise ValueError("Portrait reference changed.")
        media.verify(item)
        return item
    node = child(job,"portrait-view-"+key,"shot_image",actor)
    engine = studio.engine
    folder = engine.directory(node)
    atomic_write_json(folder/"graph.json",workflow)
    engine.session.release()
    outputs = engine.client.graph(node["id"],workflow,folder)
    files = outputs_of(outputs,("images",))
    if len(files)!=1:
        raise ValueError("Expected a single actor view.")
    target = folder/"portrait.png"
    engine.client.download(files[0],target)
    with Image.open(target) as image:
        expected=(1152,768) if model in ("flux2","flux3") and variant==2 else (768,896)
        if image.size!=expected:
            raise ValueError("Unexpected portrait dimensions.")
        image.verify()
    result = studio._managed(job["project_id"],dict(path=str(target)),"image")
    item = dict(result,source=ref["sha256"],angle=angle,side=side,workflow=key,
                variant=variant,model=profile_casting.NAMES[model] if model else still_models.FLUX2,status="candidate")
    atomic_write_json(record,item)
    return item

def acceptable(mark, side):
    return (mark.get("identity")=="same" and mark.get("anatomy")=="natural"
            and mark.get("angle")=="correct" and mark.get("facing")==side
            and len(str(mark.get("evidence") or "").strip())>=12)


def review(engine, job, ref, pair):
    """Grade both independently against the original, never against each other."""
    if set(pair)!=set(ANGLES):
        raise ValueError("Missing angle.")
    for angle,item in pair.items():
        if item.get("source")!=ref["sha256"] or item.get("angle")!=angle:
            raise ValueError("Mismatched portrait source or view.")
        media.verify(item)
    def enum(*values):
        return dict(type="string",enum=list(values))
    row=frame_review.obj(dict(evidence=dict(type="string",minLength=12,maxLength=210),
                              identity=enum("same","different","unclear"),
                              angle=enum("correct","wrong","unclear"),
                              facing=enum("right","left","unclear"),
                              anatomy=enum("natural","distorted","unclear")))
    question=("Review fictional casting references. The first picture alone defines identity. "
              "Evaluate each subsequent picture independently. For profile require a side view "
              "with only one visible eye. For three_quarter require a turned head with both eyes "
              "visible and a foreshortened far cheek. Facing is where the nose points on screen. "
              "Match age, brow, eyelids, nose, cheek, lips, chin and jaw accounting for perspective. "
              "For animals compare muzzle, ears, markings and eyes. Ignore outfit, hair styling, "
              "lighting and background. Require the same individual, not a similar casting. "
              "Report unnatural eyes or anatomy, duplicate faces and seams as distorted. "
              "First describe two visible matching or conflicting features per view. Do not infer hidden "
              "features. Allow changes in perspective and apparent width due to the camera rotation. "
              "An unsupported identity must remain unclear. Check for invented eyewear separately as a defect.")
    result=engine.survey_opening(job,question,frame_review.obj({a:row for a in ANGLES}),
                                 [("Approved portrait",ref)]+[(a,pair[a]) for a in ANGLES])
    return {a:dict(item,review=result.get(a,{}),
                   status="verified" if acceptable(result.get(a,{}),item["side"]) else "declined")
            for a,item in pair.items()}


def verified(item, ref, angle=None, side=None):
    if not (item and ref and item.get("source")==ref.get("sha256") and item.get("status")=="verified"
            and item.get("angle") in ANGLES and (not angle or angle==item["angle"])
            and (not side or side==item["side"]) and acceptable(item.get("review",{}),item["side"])):
        return False
    try:
        from . import profile_casting
        path=Path(media.verify(item))
        if path.parent.name=="media" and item["sha256"] in profile_casting.withdrawn(path.parent.parent,ref):
            return False
    except (ValueError,OSError,KeyError):
        return False
    return True


def targets(shot,assets,policy):
    """Only subjects who have an approved master and are visible in this opening."""
    from . import face_visibility
    return {key:ref for key in shot.get("incoming",{}).get("cast",[])
            if key in assets and assets[key].get("form")!="shadow"
            and face_visibility.stage(policy.get(key) or {"mode":"visible"},False)=="visible"
            and (ref:=master(assets[key]))}


def prepare(studio,job,shot,assets,policy,library,progress,comparisons=None):
    """Create missing views on first use, sharing source-bound renders across cuts."""
    engine=studio.engine
    settings=engine.config.get("image",{})
    if (not settings.get("auto_still_models",True) or not settings.get("local_repair",True)
            or not settings.get("portrait_views",True) or settings.get("use_custom_loras")
            or getattr(engine,"scans_every_frame",False) is not True or not hasattr(engine,"session")):
        return {}
    refs=targets(shot,assets,policy)
    ready={}
    missing={}
    from . import profile_casting,shot_conditioning
    root=studio.project_root(job["project_id"]) if refs and job.get("project_id") else None

    def recast(actor,pair):
        old=pair.get("profile",{})
        if old.get("status") not in ("withdrawn","declined") or shot_conditioning.nonhuman(assets[actor]):
            return pair
        side=old["side"]
        previous=(comparisons or {}).get(actor,{})
        same=previous.get("source")==refs[actor]["sha256"] and previous.get("side")==side
        round_id=previous.get("round_id",0) if same else 0
        trial=profile_casting.audition(studio,job,actor,refs[actor],side,progress,round_id=round_id)
        if comparisons is not None:
            updated=dict(trial,side=side)
            if previous.get("source")==trial["source"] and previous.get("side")==side and previous.get("opening"):
                updated["opening"]=previous["opening"]
            comparisons[actor]=updated
        if trial["selected"]:
            pair["profile"]=trial["selected"]
        return pair

    for actor,ref in refs.items():
        current={k:v for k,v in library.get(actor,{}).items() if v.get("source")==ref["sha256"]}
        blocked=profile_casting.withdrawn(root,ref) if root else {}
        if blocked or current.get("profile",{}).get("status")=="declined":
            current=profile_casting.reset_pair(current,blocked)
            library[actor]=ready[actor]=recast(actor,current)
            continue
        if all(current.get(a,{}).get("source")==ref["sha256"] and
               (current[a].get("status")=="declined" or verified(current[a],ref,a)) for a in ANGLES):
            ready[actor]=current
        else:
            missing[actor]=ref
    if missing and still_models.installed(engine.client,"flux2"):
        pairs={}
        for actor,ref in missing.items():
            side="left" if len(refs)>1 and actor==list(refs)[-1] else "right"
            pair={}
            for a in ANGLES:
                progress(assets[actor]["name"]+" · "+a.replace("_"," ")+" portrait")
                pair[a]=generate(studio,job,actor,ref,a,side,1)
            pairs[actor]=pair
        for actor,pair in pairs.items():
            progress(assets[actor]["name"]+" · checking alternate angles against the approved portrait")
            rated=review(engine,job,refs[actor],pair)
            pair={a:recheck(engine,job,refs[actor],v) for a,v in rated.items()}
            ready[actor]=library[actor]=recast(actor,pair)
    return ready


def references(pair,ref):
    return [("Supplementary "+a.replace("_"," ")+" facing "+pair[a]["side"],pair[a])
            for a in ANGLES if verified(pair.get(a),ref,a)]


def recheck(engine,job,ref,item):
    """Disambiguate uncertain pairs one view at a time without weakening the threshold."""
    if item.get("source")!=ref["sha256"]:
        raise ValueError("Portrait changed before recheck.")
    first=item["review"]
    if any(word in first.get("evidence","").lower() for word in ("invented eyewear","extra glasses","duplicate face")):
        return dict(item,status="declined")
    if (first.get("identity")!="unclear" or first.get("angle")!="correct"
            or first.get("anatomy")!="natural" or first.get("facing")!=item["side"]):
        return item
    enum=lambda *s:dict(type="string",enum=list(s))
    schema=frame_review.obj(dict(eyes=dict(type="string",minLength=10,maxLength=160),
        contour=dict(type="string",minLength=10,maxLength=160),
        identity=enum("same","different","unclear"),anatomy=enum("natural","distorted","unclear")))
    question=("Check this one alternate view of a fictional film character against the first approved photograph. "
              "Describe the visible eye and brow shape, then the nose, mouth, chin and apparent age in both. "
              "Compare only visible geometry and allow perspective. An invisible far eye is expected in profile. "
              "Same requires two matching landmarks and no conflicting landmarks. Different requires a visible "
              "casting change. Unclear means insufficient evidence. Check for artifacts, including a warped iris.")
    mark=engine.survey_opening(job,question,schema,[("Master",ref),("Alternate",item)])
    result=dict(first,identity=mark.get("identity"),anatomy=mark.get("anatomy"),
                evidence=" ".join(str(mark.get(k,"")) for k in ("eyes","contour")))
    from . import evidence_review
    ok=(acceptable(result,item["side"]) and not evidence_review.conflict("pass",result["evidence"])
        and all(len(str(mark.get(k,"")).strip())>=10 for k in ("eyes","contour")))
    return dict(item,initial_review=first,review=result,status="verified" if ok else "declined")


def revisit(take,shot,outcome):
    """An identity failure warrants one fresh review of the actual independent opening."""
    source=take.get("image") or {}
    if (not outcome.get("identity_changes") or outcome.get("decision")!="repair"
            or shot.get("relation")!="new_scene" or not source.get("sha256")
            or not take.get("image_pass") or not take.get("video") or take.get("video_pass")
            or any(take.get(k) for k in ("protected_source","authored_start_only","surface_parent"))
            or shot.get("filmed_entry") or source["sha256"] in take.get("identity_rechecks",[])):
        return False
    take.setdefault("identity_rechecks",[]).append(source["sha256"])
    take["image"]={k:v for k,v in source.items() if k!="approved_faces"}
    take.pop("image_pass")
    take["rejected"]=take.pop("video")
    take["fresh"]=True
    take["source_revision"]="-cast-review-"+take["rejected"]["sha256"][:16]
    take["motion_fix"]=outcome.get("correction","")
    take["motion_checks"]=outcome.get("checks",{})
    return True
