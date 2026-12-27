"""Portrait-only profile auditions for the Director."""
import json
import re
from . import contracts, flux3, qwen_edit, sdxl, still_models, workflows

MODELS=("flux3","flux2","qwen","v20","v10")
NAMES={"flux3":flux3.FILES["unet_name"],"flux2":still_models.FLUX2,
       "qwen":qwen_edit.MODEL,**sdxl.ASIAN_REALISM}


def available(client):
    return [m for m in MODELS if (sdxl.available(client,True,NAMES[m]) if m in sdxl.ASIAN_REALISM
                                  else still_models.installed(client,m))]


def graph(ref,side,model,variant=0):
    if side not in ("right","left") or ref.get("role") not in ("identity_photo","face_closeup"):
        raise ValueError("A published portrait and profile direction are required.")
    seed=int(contracts.digest(["casting-profile",ref["sha256"],side,variant])[:12],16)
    pose=(f"True side profile of the subject, facing screen {side}, nose pointing at the {side} edge. "
          "One eye visible. Eye-level camera, relaxed neutral expression, level head, "
          f"eyes looking straight ahead toward the {side}. Single head and shoulders portrait. ")
    text=(pose+"Rotate the camera around the exact individual from the source photograph. "
          "Retain the original skull and cheekbone structure, brow and upper eyelid contour, "
          "nose root and tip, lip projection, chin shape, mandibular angle, height of the lower face "
          "relative to the middle face, original apparent age, hair and grooming. "
          "Preserve skin detail and proportions. Soft even daylight, simple backdrop, no retouching.")
    if variant:
        text=("Change ONLY the camera position. A strict 90 degree profile facing "+side+
              ", orthogonal to the line of sight. The far eye is completely hidden. "
              "Pull back to show the entire head, neck and shoulders. Leave empty space "
              "beyond the nose and above the hair. Keep the same person, lighting, looking level, "
              "same cheek volume, eyelids, proportions, bone structure, and expression as the picture. "
              "One natural candid film still.")
    if model=="qwen":
        g=qwen_edit.build_graph([ref["path"]],text,seed,(768,896))
        g["sample"]["inputs"].update(steps=24)
        return g
    if model in sdxl.ASIAN_REALISM:
        g,add=workflows.graph_builder()
        base=add("base","CheckpointLoaderSimple",ckpt_name=NAMES[model])
        photo=workflows.load_image(add,"portrait",ref["path"])
        adapter=add("adapter","IPAdapterModelLoader",ipadapter_file=sdxl.ADAPTER)
        vision=add("vision","CLIPVisionLoader",clip_name=sdxl.VISION)
        conditioned=add("face","IPAdapterAdvanced",model=base,ipadapter=adapter,image=photo,
                        clip_vision=vision,weight=.83,weight_type="linear",combine_embeds="concat",
                        start_at=0.,end_at=.95,embeds_scaling="V only")
        pos=add("caption","CLIPTextEncode",clip=["base",1],
                text=pose.replace("Eye-level camera","Eye level")+"Solo portrait, realistic photograph, natural skin, adult, plain backdrop.")
        neg=add("negative","CLIPTextEncode",clip=["base",1],
                text="camera, monitor, mirror, second person, front view, three-quarter view, looking at viewer, distorted eyes, illustration, text, watermark")
        canvas=add("canvas","EmptyLatentImage",width=768,height=896,batch_size=1)
        samples=add("sample","KSampler",model=conditioned,positive=pos,negative=neg,
                    latent_image=canvas,seed=seed,steps=25,cfg=5.,sampler_name="dpmpp_2m",scheduler="karras",denoise=1.)
        add("result","PreviewImage",images=add("decode","VAEDecode",samples=samples,vae=["base",2]))
        return g
    if model not in ("flux2","flux3"):
        raise ValueError("Not a portrait-conditioned worker.")
    width,height=768,896
    if variant==2:
        width,height=1152,768
        text=(pose+"Strict lateral identification photo of this same individual. View from exactly beside "
              "the ear. Only the nearer eye can be seen. One ear, one eyebrow. Head level. "
              "Place the entire head in the middle of this landscape frame with generous blank grey background "
              "in front of the nose. Keep the distinctive facial proportions, visible jaw angle, cheeks, brow, "
              "eyelid, nose, lips and skin of the person from reference 1. Natural daylight, no retouching.")
    g=still_models.graph(model,dict(prompt=text,seed=seed,width=width,height=height,image_ingredients=[ref]))
    if model=="flux2":
        g["sampler"]["inputs"]["sampler_name"]="euler"
        g["scale_0"]["inputs"].update(megapixels=.65,upscale_method="lanczos",resolution_steps=16)
    return g


def withdrawn(root,ref):
    from .portrait_views import directory
    file=directory(root,ref)/"withdrawn.json"
    if not file.exists():
        return {}
    record=json.loads(file.read_bytes())
    if record["source"]!=ref["sha256"]:
        raise ValueError("Portrait withdrawal belongs to a different source.")
    return record["items"]


def inspect(engine,job,ref,item):
    from . import frame_review,media
    if item.get("source")!=ref["sha256"] or item["angle"]!="profile":
        raise ValueError("Profile source changed.")
    media.verify(ref)
    media.verify(item)
    enum=lambda *values:dict(type="string",enum=list(values))
    feature=frame_review.obj(dict(
        observation=dict(type="string",minLength=14,maxLength=180),
        shape=enum("consistent","conflict","unreadable")))
    fields=frame_review.obj(dict(
        direction=enum("right","left","other"),pose=enum("profile","turned","front","other"),
        outline=enum("complete","cropped","obscured"),
        lower_face=feature,midface=feature,brow=feature,
        anatomy=enum("natural","distorted","unclear"),
        likeness=enum("convincing","resemblance_only","different","unclear")))
    question=("Compare fictional casting photographs. The FIRST is the only approved portrait. "
              "The SECOND is a proposed side profile. In each observation state a concrete shape in "
              "the master and compare it with the candidate, allowing for camera rotation. "
              "Lower_face: compare the relative height from nose base to chin, jaw angle, chin outline "
              "and relationship of the lips to the chin. Midface: compare cheekbone and cheek fullness, "
              "nose root, bridge and tip. Brow: compare the brow ridge and visible upper eyelid. "
              "Do not infer invisible features, exact depth or eye spacing from one visible eye. "
              "Direction means the edge of the image the nose points toward. A profile has one visible eye. "
              "Mark the outline cropped if the nose tip, lips or chin touches a frame edge. "
              "Hair, stubble, styling, lighting, wrinkles and apparent age are not identity evidence. "
              "A similar-looking actor with a different facial outline cannot pass. Distinguish visible "
              "bone structure differences from foreshortening. Use unreadable for insufficient evidence. "
              "Convincing requires consistent shape in all three regions, natural anatomy and the same person.")
    return engine.survey_opening(job,question,fields,[("Master",ref),("Profile candidate",item)])


def supported(mark,side):
    from . import evidence_review
    if (mark.get("framing_issue") or mark.get("direction")!=side or mark.get("pose")!="profile" or mark.get("outline")!="complete"
            or mark.get("anatomy")!="natural" or mark.get("likeness")!="convincing"):
        return False
    terms={"lower_face":r"jaw|chin|mandib|lower face","midface":r"cheek|midface|malar|zygom",
           "brow":r"eyelid|upper lid|brow|orbital"}
    seen=set()
    for key,pattern in terms.items():
        feature=mark.get(key) or {}
        desc=str(feature.get("observation") or "").strip().lower()
        if (feature.get("shape")!="consistent" or len(desc)<22 or not re.search(pattern,desc)
                or desc in seen or evidence_review.conflict("pass",desc)
                or re.search(r"\b(?:different|mismatch|more angular|less prominent|narrower|wider|longer|shorter)\b",desc)
                or re.search(r"\b(?:unreadable|unclear|insufficient|cannot|differs?|inconsistent|conflicting)\b",desc)):
            return False
        seen.add(desc)
    return True


def reviewers(engine):
    import copy
    from pathlib import Path
    config=engine.config.get("image_quality",{})
    peer=config.get("peer") or {}
    if not peer.get("model") or peer["model"]==config.get("model"):
        yield engine
        return
    if not all(peer.get(k) and Path(peer[k]).is_file() for k in ("model","mmproj")):
        raise ValueError("The configured profile reviewer or projector is missing.")
    # Keep the two assessments independent even if one reviewer declines.
    for settings in ({},peer):
        alt=copy.copy(engine)
        alt.config=copy.deepcopy(engine.config)
        alt.config["image_quality"].update(settings)
        alt.config["image_quality"].pop("fallback",None)
        if alt.config.get("share_director_model"):
            alt.config["llm_model"]=alt.config["image_quality"]["model"]
        yield alt


def select(candidates,votes,excluded):
    """Unanimous structural evidence takes precedence over model preference."""
    qualified=[]
    for key,item in candidates.items():
        marks=[v["results"].get(key,{}) for v in votes]
        if (item["sha256"] not in excluded and marks and
                all(supported(m,item["side"]) for m in marks)):
            qualified.append(key)
    if len(qualified)!=1:
        return None
    key=qualified[0]
    evidence=" ".join(votes[0]["results"][key][k]["observation"] for k in ("lower_face","midface","brow"))
    item=candidates[key]
    return dict(item,status="verified",review=dict(identity="same",angle="correct",
                facing=item["side"],anatomy="natural",evidence=evidence),shape_checks=[
                    dict(reviewer=v["reviewer"],**v["results"][key]) for v in votes])


def choose(engine,job,ref,items):
    from . import frame_review
    keys=list(items)
    labels=["view_"+str(i+1) for i in range(len(keys))]
    fields=frame_review.obj(dict(
        landmarks=dict(type="string",minLength=20,maxLength=230),
        best=dict(type="string",enum=labels+["none"])))
    verdict=engine.survey_opening(job,
        "Choose the one convincing profile of the first fictional portrait. Compare the relative "
        "midface height, jaw taper, chin projection, cheekbone, eye socket and upper eyelid. "
        "Ignore hair, skin texture, wrinkles and age cues. Choose none if none fits or the best is tied.",
        fields,[("Master",ref)]+list(zip(labels,items.values())))
    return dict(choice=dict(zip(labels,keys)).get(verdict.get("best")),evidence=verdict.get("landmarks",""))


def confirm_profile(engine,job,ref,item,initial):
    """Check the framing of the candidate alone. A cropped master can bias a paired reading."""
    from . import frame_review,media
    media.verify(item)
    media.verify(ref)
    enum=lambda *values:dict(type="string",enum=list(values))
    fields=frame_review.obj(dict(
        subjects=enum("one","multiple","unclear"),
        visible_eyes=enum("one","both","neither","unclear"),
        nose_tip=enum("inside","cut_off","hidden"),
        mouth_and_chin=enum("inside","cut_off","hidden"),
        pose=enum("profile","turned","front","other"),
        direction=enum("right","left","other")))
    framing=engine.survey_opening(job,
        "Inspect only this proposed photograph. Count people including any on screens or in mirrors. "
        "Count both eyes if even a sliver of the far iris is visible. A strict side profile shows only "
        "one eye. Direction is the side of the picture the nose points toward. A facial point is inside "
        "if there is space between it and the frame edge. Ignore cropped hair or clothing.",
        fields,[("Proposed portrait",item)])
    inside=(framing.get("nose_tip")==framing.get("mouth_and_chin")=="inside")
    ok=(inside and framing.get("subjects")=="one" and framing.get("visible_eyes")=="one"
        and framing.get("pose")=="profile" and framing.get("direction")==item["side"])
    result=dict(initial,first_reading=initial,framing=framing,pose=framing.get("pose"),
                direction=framing.get("direction"),outline="complete" if inside else "cropped")
    if not ok:
        return dict(result,likeness="unclear")
    if supported(initial,item["side"]):
        return result
    feature=frame_review.obj(dict(
        candidate=dict(type="string",minLength=8,maxLength=85),
        original=dict(type="string",minLength=8,maxLength=85),
        shape=enum("consistent","conflict","unreadable")))
    fields=frame_review.obj(dict(lower_face=feature,midface=feature,brow=feature,
        anatomy=enum("natural","distorted","unclear"),
        likeness=enum("convincing","resemblance_only","different","unclear")))
    grade=engine.survey_opening(job,
        "Compare fictional actor photographs. A is a side profile candidate. B is the original and defines "
        "the character. For each region describe A and B separately, using short phrases. Lower face: "
        "jaw angle, taper and mouth proportions. Midface: cheekbone, cheek fullness, nose width and tip. "
        "Brow: eyebrow angle and upper lid fold. Use only anatomy visible in BOTH. Ignore any cropped "
        "chin tip or hidden far eye. Allow for rotation. Hair, complexion, apparent age, stubble and "
        "lighting are irrelevant. Convincing requires the same facial structure in all three regions. "
        "Mark conflicting or insufficient evidence honestly. A different actor cannot pass.",
        fields,[("A candidate",item),("B original",ref)])
    for key in ("lower_face","midface","brow"):
        feature=grade.get(key) or {}
        a,b=[str(feature.get(label) or "").strip() for label in ("candidate","original")]
        shape=feature.get("shape") if min(len(a),len(b))>=8 else "unreadable"
        result[key]=dict(shape=shape,observation=f"Candidate {a}. Original {b}.")
    return dict(result,anatomy=grade.get("anatomy"),likeness=grade.get("likeness"))


def ruled_out(mark):
    return (mark.get("likeness") in ("different","resemblance_only") or mark.get("anatomy")=="distorted"
            or any((mark.get(k) or {}).get("shape")=="conflict" for k in ("lower_face","midface","brow")))


def framing_issue(width,people,side):
    """Conservative veto for likely turned or clipped faces. Never a likeness score."""
    if len(people)>1:
        return "Multiple people detected."
    if not people:
        return ""
    person=people[0]
    points=person["points"]
    scores=person["scores"]
    if scores[0]<6 or max(scores[3:5])<6:
        return ""
    nose=points[0][0]
    ear=max((points[i][0] for i in (3,4) if scores[i]>=6),key=lambda x:abs(nose-x))
    reach=abs(nose-ear)
    if reach<32:
        return ""
    if (nose>ear)!=(side=="right"):
        return "Nose and ear landmarks suggest the opposite direction."
    margin=width-nose if side=="right" else nose
    if margin<.12*reach:
        return "Too little space beyond the nose to verify the outline."
    # Keypoint R-CNN also estimates a hidden eye. Require strong, separated
    # detections of both eyes before challenging the side-view verdict.
    far,near=sorted((1,2),key=lambda i:abs(points[i][0]-nose))
    if (min(scores[1:3])>=10 and scores[far]>=.8*scores[near]
            and abs(points[1][0]-points[2][0])>.2*reach):
        return "Both eyes appear visible. Check the camera angle."
    return ""


def check_framing(items):
    from PIL import Image
    from . import media,wrist_pose
    if not items:
        return {}
    try:
        detect=wrist_pose.load_people()
    except (ImportError,RuntimeError,OSError):
        return {}
    if not detect:
        return {}
    issues={}
    for key,item in items.items():
        with Image.open(media.verify(item)) as im:
            people=detect(dict(width=im.width,height=im.height),im.convert("RGB").tobytes())
            issue=framing_issue(im.width,people,item["side"])
        if issue:
            issues[key]=issue
    return issues


def compare(engine,job,ref,items,blocked,progress,*,isolated=False):
    from pathlib import Path
    from . import media
    job=dict(job,director=True)
    if len({v["model"] for v in items.values() if v.get("model") and v["sha256"] not in blocked})<2:
        return dict(source=ref["sha256"],candidates=items,votes=[],selected=None)
    issues=check_framing(items)
    votes=[]
    judges=list(reviewers(engine))
    for index,judge in enumerate(judges):
        name=Path(judge.config["image_quality"]["model"]).name
        ratings={}
        for key in sorted(items,key=lambda k:items[k]["sha256"],reverse=bool(index)):
            item=items[key]
            if item["sha256"] in blocked:
                continue
            progress("checking facial structure · "+key+" · "+str(index+1)+"/"+str(len(judges)))
            if isolated:
                ratings[key]=confirm_profile(judge,job,ref,item,{}) if key not in issues else {}
            else:
                ratings[key]=inspect(judge,job,ref,item)
            if key in issues:
                ratings[key]=dict(ratings[key],framing_issue=issues[key])
        votes.append(dict(reviewer=name,results=ratings))
    # Keep the original ballots. A clear mismatch is final even if the second reader is positive.
    reviewable=[key for key,item in items.items() if not isolated and key not in issues and item["sha256"] not in blocked
                and not any(ruled_out(v["results"][key]) for v in votes)]
    for i in reversed(range(len(judges))):
        for key in reviewable:
            prior=votes[i]["results"][key]
            progress("checking isolated profile · "+key+" · "+str(i+1)+"/"+str(len(judges)))
            votes[i]["results"][key]=confirm_profile(judges[i],job,ref,items[key],prior)
    passed={k:item for k,item in items.items() if item["sha256"] not in blocked and all(
        supported(v["results"].get(k,{}),item["side"]) for v in votes)}
    if len(passed)>1:
        for i,judge in enumerate(judges):
            order=sorted(passed,key=lambda k:passed[k]["sha256"],reverse=bool(i))
            votes[i]["ranking"]=choose(judge,job,ref,{k:passed[k] for k in order})
        passed={k:item for k,item in passed.items() if all(v["ranking"]["choice"]==k for v in votes)}
    selected=select(passed,votes,blocked)
    if selected:
        media.verify(selected)
    return dict(source=ref["sha256"],candidates=items,votes=votes,selected=selected)


def audition(studio,job,actor,ref,side,progress,*,round_id=0):
    """Resume one graph at a time. Only reviewed, source-bound output can enter the cut."""
    from . import portrait_views as pv
    from .atomic_write import atomic_write_json
    root=studio.project_root(job["project_id"])
    blocked=withdrawn(root,ref)
    engine=studio.engine
    models=available(engine.client)
    judges=[(j.config["image_quality"]["model"],j.config["image_quality"].get("mmproj"))
            for j in reviewers(engine)]
    key=contracts.digest(["shape-v5",side,ref["sha256"],sorted(blocked),
                          [NAMES[m] for m in models],judges])
    if round_id:
        key=contracts.digest([key,"new-profile",round_id])
    folder=pv.directory(root,ref)
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/("comparison-"+key+".json")
    if cache.exists():
        record=json.loads(cache.read_bytes())
        choice=record.get("selected")
        if record.get("source")==ref["sha256"] and (not choice or
                (choice["sha256"] not in blocked and pv.verified(choice,ref,"profile",side)
                 and len(choice.get("shape_checks",[]))==len(judges)
                 and all(supported(m,side) for m in choice["shape_checks"]))):
            return record
    items={}
    errors={}
    for model in models:
        progress("generating side profile from original · "+model)
        try:
            variant=1000+round_id if round_id else 0
            item=pv.generate(studio,job,actor,ref,"profile",side,variant,model=model)
            if not round_id and item["sha256"] in blocked:
                item=pv.generate(studio,job,actor,ref,"profile",side,len(blocked)+2,model=model)
            if item["sha256"] not in blocked:
                items[model]=item
            if not round_id and model in ("flux2","flux3"):
                # Also test a wider angle to avoid a cropped nose or chin.
                wide=pv.generate(studio,job,actor,ref,"profile",side,1,model=model)
                if wide["sha256"] not in blocked:
                    items[model+"_wide"]=wide
        except ValueError as exc:
            errors[model]=str(exc)[:180]
    if len(items)<2:
        return dict(source=ref["sha256"],candidates=items,votes=[],selected=None,errors=errors,round_id=round_id)
    # The landscape graphs can yield several times. Resume without reloading the
    # pose detector or the vision models for candidates already reviewed.
    primary=folder/("primary-"+contracts.digest([key,items])+".json")
    record=json.loads(primary.read_bytes()) if primary.exists() else compare(engine,job,ref,items,blocked,progress)
    if (not round_id and not record.get("selected") and {"flux2","flux3"}<=set(models)
            and any(mark.get("framing_issue") or mark.get("outline")=="cropped"
                    for vote in record.get("votes",[]) for mark in vote["results"].values())):
        if not primary.exists():
            atomic_write_json(primary,record)
        extra={}
        for model in ("flux3","flux2"):
            progress("retrying profile in landscape · "+model)
            try:
                item=pv.generate(studio,job,actor,ref,"profile",side,2,model=model)
                if item["sha256"] not in blocked:
                    extra[model+"_landscape"]=item
            except ValueError as exc:
                errors[model+"_landscape"]=str(exc)[:180]
        if len(extra)==2:
            retry=compare(engine,job,ref,extra,blocked,progress,isolated=True)
            record["candidates"].update(extra)
            for vote,add in zip(record["votes"],retry["votes"],strict=True):
                if vote["reviewer"]!=add["reviewer"]:
                    raise ValueError("Profile reviewer changed during comparison.")
                vote["results"].update(add["results"])
                if "ranking" in add:
                    vote["landscape_ranking"]=add["ranking"]
            record["selected"]=retry["selected"]
    record["errors"]=errors
    if round_id:
        record["round_id"]=round_id
    atomic_write_json(cache,record)
    return record


def retire(root,ref,items,reason):
    """Every cut sharing this portrait must honor an explicit withdrawal."""
    from . import portrait_views as pv
    from .atomic_write import atomic_write_json
    folder=pv.directory(root,ref)
    folder.mkdir(parents=True,exist_ok=True)
    previous=withdrawn(root,ref)
    for v in items:
        if v["source"]!=ref["sha256"] or v["angle"] not in pv.ANGLES:
            raise ValueError("Wrong master for withdrawal.")
        previous[v["sha256"]]=dict(v,status="withdrawn",reason=reason)
    atomic_write_json(folder/"withdrawn.json",dict(source=ref["sha256"],items=previous))


def reset_pair(current,blocked):
    pair=dict(current)
    for item in blocked.values():
        angle=item["angle"]
        if angle not in pair or pair[angle].get("sha256") in blocked:
            pair[angle]=item
    return pair


def profile_needed(outcome):
    return [k for k,status in outcome.get("face_identities",{}).items()
            if status=="different" and outcome.get("checks",{}).get("opening_face_"+k)=="fail"
            and k not in outcome.get("ocular_only",[])]


def last_profile(image,key):
    for step in reversed(image.get("repair_history",[])):
        if step.get("actor")==key and step.get("kind")=="face":
            return step.get("angle") or (step.get("angle_view") or {}).get("sha256")


def bind_withdrawals(root,image,assets):
    """Carry a withdrawal to older checkpoints containing a patch made with that angle."""
    from . import portrait_views
    if not image.get("repair_history"):
        return
    for actor,asset in assets.items():
        used=last_profile(image,actor)
        ref=portrait_views.master(asset) if used else None
        if not ref:
            continue
        view=withdrawn(root,ref).get(used)
        if view and view["angle"]=="profile":
            image.setdefault("profile_holds",{})[actor]=dict(source=ref["sha256"],side=view["side"],opening=image["sha256"])


def unresolved(image,assets,views):
    """A fresh review of unchanged pixels cannot clear an unresolved profile."""
    from . import portrait_views
    for actor,hold in image.get("profile_holds",{}).items():
        if image.get("sha256")!=hold["opening"]:
            continue
        ref=portrait_views.master(assets.get(actor,{}))
        if not ref or ref["sha256"]!=hold["source"]:
            continue
        view=views.get(actor,{}).get("profile")
        if not (view and view.get("shape_checks") and portrait_views.verified(view,ref,"profile",hold["side"])):
            return "No side profile cleared the facial structure check for "+assets[actor]["name"]+". Opening retained."


def enforce_dispute(image,assets,outcome):
    """Allow a verified replacement to drive repair without approving unchanged pixels."""
    from . import portrait_views
    for actor,hold in image.get("profile_holds",{}).items():
        ref=portrait_views.master(assets.get(actor,{}).get("approved") or {})
        if (image.get("sha256")!=hold["opening"] or not ref or ref["sha256"]!=hold["source"]):
            continue
        outcome.setdefault("checks",{}).update({"opening_face_"+actor:"fail","face_match":"fail"})
        outcome.setdefault("face_identities",{})[actor]="different"
        outcome["decision"]="repair"
        outcome["correction"]="Replace only the disputed face using the original portrait and a checked side profile."


def request_profiles(state,target):
    """Advance the audition exactly once per explicit request. Keep all takes intact."""
    pending=held_profiles(state)
    if not pending or any(row["shot"]!=target for row in pending):
        raise ValueError("No unresolved side profile for this shot.")
    for row in pending:
        actor=row["actor"]
        old=state["profile_comparisons"][actor]
        state.setdefault("profile_history",{}).setdefault(actor,[]).append(old)
        state["profile_comparisons"][actor]=dict(source=old["source"],side=old["side"],
            opening=state["takes"][target]["image"]["sha256"],
            round_id=old.get("round_id",0)+1,pending=True,candidates={},votes=[],selected=None)
    state["takes"][target].pop("hold",None)


def held_profiles(state):
    """Expose only disputes that still apply to the pixels in the held shot."""
    target=state.get("blocked")
    take=state.get("takes",{}).get(target,{})
    if (take.get("hold") or {}).get("family")!="image":
        return []
    image=take.get("image") or {}
    results=[]
    for actor,hold in image.get("profile_holds",{}).items():
        if hold.get("opening")!=image.get("sha256"):
            continue
        record=state.get("profile_comparisons",{}).get(actor,{})
        if record.get("source")!=hold.get("source") or record.get("side")!=hold.get("side") or record.get("selected"):
            continue
        results.append(dict(actor=actor,shot=target,side=hold["side"],count=len(record.get("candidates",{}))))
    return results


def screening(records):
    results={}
    for actor,report in records.items():
        cards=[]
        for key,item in report["candidates"].items():
            marks=[v["results"].get(key,{}) for v in report["votes"]]
            cards.append(dict(label=key,path=item["path"],selected=item["sha256"]==(report.get("selected") or {}).get("sha256"),
                              grades=[dict(passed=supported(m,item["side"]),mark=m) for m in marks]))
        results[actor]=dict(source=report["source"],cards=cards)
    return results


def retry_profiles(studio,job,state,shot,assets,policy,image,outcome,progress):
    """Recast only the observed side, before a mismatched actor can enter local repair."""
    from . import local_repair,portrait_repair,portrait_views,shot_conditioning
    engine=studio.engine
    settings=engine.config.get("image",{})
    if (shot.get("relation")!="new_scene" or getattr(engine,"scans_every_frame",False) is not True
            or not settings.get("portrait_views",True) or not settings.get("auto_still_models",True)
            or not settings.get("local_repair",True) or settings.get("use_custom_loras")):
        return False
    targets=portrait_views.targets(shot,assets,policy)
    failed=[k for k in profile_needed(outcome) if k in targets and not shot_conditioning.nonhuman(assets[k])]
    if not failed:
        return False
    slots=local_repair.positions(shot,image,outcome,True)
    found=local_repair.landmarks(image,len(slots)) if slots else None
    if not found:
        return False
    for key in failed:
        if key not in slots:
            continue
        area=portrait_repair.geometry(*found,slots[key],profile_edge=True)
        if not area or not area["pose"].endswith("profile"):
            continue
        side=area["pose"].split()[0]
        ref=targets[key]
        report=state.get("profile_comparisons",{}).get(key,{})
        if (report.get("source")==ref["sha256"] and report.get("side")==side
                and report.get("opening")==image["sha256"]):
            continue
        pair=state.setdefault("portrait_views",{}).setdefault(key,{})
        current=pair.get("profile") or {}
        used=last_profile(image,key)
        if (used and used==current.get("sha256") and current.get("source")==ref["sha256"]
                and current.get("status")=="verified" and current.get("side")==side
                and not any(r["decision"]=="uncertain" for r in outcome.get("panel",[]))):
            root=studio.project_root(job["project_id"])
            retire(root,ref,[current],"This profile guided a repair that failed identity review.")
            pair.update(reset_pair(pair,withdrawn(root,ref)))
        round_id=report.get("round_id",0) if report.get("source")==ref["sha256"] and report.get("side")==side else 0
        record=audition(studio,job,key,ref,side,progress,round_id=round_id)
        state.setdefault("profile_comparisons",{})[key]=dict(record,side=side,opening=image["sha256"])
        image.setdefault("profile_holds",{})[key]=dict(source=ref["sha256"],side=side,opening=image["sha256"])
        if record["selected"]:
            pair["profile"]=record["selected"]
        else:
            if pair.get("profile",{}).get("status")=="verified":
                pair["profile"]=dict(pair["profile"],status="declined")
        return True
    return False
