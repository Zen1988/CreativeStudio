"""Bounded SDXL corrections on reviewed starting stills. All coordinates are source pixels."""
import json
import math
from pathlib import Path
import urllib.request

from . import media, workflows, opening_review, frame_review
from .atomic_write import atomic_write_json
from .comfy import outputs_of

MODEL="sd_xl_base_1.0.safetensors"


def upload(client, image):
    """The native PNG loader preserves the original RGB values through compositing."""
    path=Path(media.verify(image))
    name="studio_"+image["sha256"]+".png"
    boundary="studio-"+image["sha256"][:40]
    header=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            'Content-Type: image/png\r\n\r\n').encode()
    body=header+path.read_bytes()+f"\r\n--{boundary}--\r\n".encode()
    req=urllib.request.Request(client.url+"/upload/image",data=body,
            headers={"Content-Type":"multipart/form-data; boundary="+boundary})
    with urllib.request.urlopen(req,timeout=30) as response:
        item=json.load(response)
    if item.get("name")!=name or item.get("subfolder") or item.get("type")!="input":
        raise ValueError("Unexpected input for masked repair.")
    return name


def repair_model(plan):
    from .sdxl import ASIAN_REALISM
    selected=plan.get("model",MODEL)
    if selected==MODEL:
        return selected
    if (plan.get("kind")=="face" and selected in ASIAN_REALISM.values()
            and (plan.get("guide") or {}).get("sha256")):
        return selected
    raise ValueError("Unsupported repair checkpoint.")


def graph(filename,plan,seed):
    g,add=workflows.graph_builder()
    ck=add("model","CheckpointLoaderSimple",ckpt_name=repair_model(plan))
    clip,vae=["model",1],["model",2]
    source=add("source","LoadImage",image=filename)
    x,y,side=plan["crop"]
    size=896
    crop=add("crop","ImageCrop",image=source,x=x,y=y,width=side,height=side)
    canvas=add("canvas","ImageScale",image=crop,width=size,height=size,upscale_method="lanczos",crop="disabled")
    mask=add("blank","SolidMask",width=side,height=side,value=0.)
    for i,(left,top,w,h,feather) in enumerate(plan["regions"]):
        if not (x<=left<left+w<=x+side and y<=top<top+h<=y+side):
            raise ValueError("Repair mask outside crop.")
        patch=add(f"area{i}","SolidMask",width=w,height=h,value=1.)
        soft=add(f"soft{i}","FeatherMask",mask=patch,left=feather,right=feather,top=feather,bottom=feather)
        mask=add(f"region{i}","MaskComposite",destination=mask,source=soft,x=left-x,y=top-y,operation="add")
    mono=add("mono","MaskToImage",mask=mask)
    scaled=add("large","ImageScale",image=mono,upscale_method="bilinear",width=size,height=size,crop="disabled")
    noise=add("mask","ImageToMask",image=scaled,channel="red")
    if plan.get("kind")=="face":
        from . import sdxl
        portrait=add("portrait","LoadImage",image="studio_"+plan["guide"]["sha256"]+".png")
        adapter=add("adapter","IPAdapterModelLoader",ipadapter_file=sdxl.ADAPTER)
        vision=add("vision","CLIPVisionLoader",clip_name=sdxl.VISION)
        ck=add("face","IPAdapterAdvanced",model=ck,ipadapter=adapter,image=portrait,clip_vision=vision,
               attn_mask=noise,weight=.86,weight_type="linear",combine_embeds="concat",
               start_at=0.,end_at=.95,embeds_scaling="V only")
    elif guide:=plan.get("guide"):
        portrait=add("portrait","LoadImage",image="studio_"+guide["sha256"]+".png")
        scale=size/side
        for i,((u,v,w,h),(dx,dy,dw,dh,_)) in enumerate(zip(plan["guide_boxes"],plan["regions"])):
            eye=add(f"eye{i}","ImageCrop",image=portrait,x=u,y=v,width=w,height=h)
            fit=dict(width=round(dw*scale),height=round(dh*scale))
            eye=add(f"fit{i}","ImageScale",image=eye,upscale_method="lanczos",crop="disabled",**fit)
            cover=add(f"cover{i}","SolidMask",value=1.,**fit)
            f=round(fit["height"]*.23)
            cover=add(f"fade{i}","FeatherMask",mask=cover,left=f,right=f,top=f,bottom=f)
            canvas=add(f"guide{i}","ImageCompositeMasked",destination=canvas,source=eye,
                       x=round((dx-x)*scale),y=round((dy-y)*scale),mask=cover,resize_source=False)
    encoded=add("encoded","VAEEncode",pixels=canvas,vae=vae)
    latent=add("latent","SetLatentNoiseMask",samples=encoded,mask=noise)
    positive=add("positive","CLIPTextEncode",clip=clip,text=plan["prompt"])
    negative=add("negative","CLIPTextEncode",clip=clip,text=plan["negative"])
    out=add("sample","KSampler",model=ck,positive=positive,negative=negative,latent_image=latent,
            seed=seed,steps=24,cfg=4.8,sampler_name="dpmpp_2m",scheduler="karras",denoise=plan["strength"])
    image=add("decode","VAEDecode",samples=out,vae=vae)
    patch=add("small","ImageScale",image=image,width=side,height=side,upscale_method="area",crop="disabled")
    result=add("protect","ImageCompositeMasked",destination=source,source=patch,x=x,y=y,resize_source=False,mask=mask)
    add("result","PreviewImage",images=result)
    return g


def verify_pixels(before,after,regions):
    from PIL import Image, ImageChops
    with Image.open(before) as a,Image.open(after) as b:
        if a.size!=b.size or a.mode!="RGB" or b.mode!="RGB":
            raise ValueError("Masked repair changed the canvas format.")
        diff=ImageChops.difference(a,b)
        if not diff.getbbox():
            raise ValueError("Masked repair made no change.")
        for left,top,w,h,_ in regions:
            diff.paste((0,0,0),(left,top,left+w,top+h))
        if diff.getbbox():
            raise ValueError("Masked repair changed protected pixels.")



def problem(checks,ocular=()):
    """Only a positively matched cast with one local defect may be patched."""
    if any(checks.get(k)!="pass" for k in ("face_match","identity","cast","framing")):
        return None
    failed={k for k,v in checks.items() if v=="fail"}
    if not failed or any(v not in ("pass","fail","not_applicable") for v in checks.values()):
        return None
    if ocular and "facial_naturalness" not in failed and not any(k.startswith(("opening_eyes_","opening_gaze_")) for k in failed):
        return None
    failed-={"opening_face_"+key for key in ocular}
    eyes={k for k in failed if k.startswith(("opening_eyes_","opening_gaze_"))}
    if (eyes or "facial_naturalness" in failed) and failed<=eyes|{"anatomy","facial_naturalness","opening_attention"}:
        return "eyes"
    if failed & {"opening_grip","opening_hand_scale","hand_and_limb_integrity","opening_contact"} and failed<={
            "opening_grip","opening_hand_scale","hand_and_limb_integrity","opening_contact","opening_pose","anatomy"}:
        return "hand"
    if failed=={"wardrobe"}:
        return "clothing"
    return None


def positions(shot,image,outcome,face=False):
    cast=(image.get("conditioning") or {}).get("visible_cast",[])
    slots={}
    if set(cast)!=set(shot["incoming"]["cast"]) or not cast:
        return {}
    for actor in cast:
        label="opening_face_"+actor
        if outcome["checks"].get(label)!="pass" and actor not in outcome.get("ocular_only",[]) and not (
                face and (outcome["checks"].get(label)=="fail" or outcome.get("face_identities",{}).get(actor)=="same")):
            return {}
        if len(cast)==1:
            slots[actor]=1
        else:
            slot=outcome.get("face_slots",{}).get(actor)
            if not isinstance(slot,int) or not 1<=slot<=len(cast) or slot in slots.values():
                return {}
            slots[actor]=slot
    return slots


def landmarks(image,count):
    from PIL import Image
    from . import wrist_pose
    try:
        detect=wrist_pose.load_people()
    except (ImportError,OSError,RuntimeError):
        return None
    if not detect:
        return None
    with Image.open(media.verify(image)) as im:
        if im.mode!="RGB" or min(im.size)<256 or im.format!="PNG":
            return None
        people=detect(dict(width=im.width,height=im.height),im.tobytes())
        size=im.size
    if len(people)!=count:
        return None
    ordered=[]
    for person in people:
        a,b=sorted(person["points"][1:3])
        distance=math.dist(a,b)
        if min(person["scores"][:3])<3 or distance<12 or b[0]-a[0]<.8*distance:
            return None
        ordered.append(dict(eyes=[a,b],span=distance,nose=person["points"][0],
            ears=[pt for pt,score in zip(person["points"][3:5],person["scores"][3:5]) if score>=6],
            wrists=[person["points"][i] for i in (9,10) if person["scores"][i]>=5]))
    ordered.sort(key=lambda item:item["eyes"][0][0])
    if any(one["eyes"][1][0]>=two["eyes"][0][0] for one,two in zip(ordered,ordered[1:])):
        return None
    return size,ordered


def overlap(a,b):
    x,y,w,h=a[:4]
    u,v,r,s=b[:4]
    return x<u+r and u<x+w and y<v+s and v<y+h


def region(kind,size,people,slot,obs):
    width,height=size
    if not 1<=slot<=len(people):
        return None
    person=people[slot-1]
    (ax,ay),(bx,by)=person["eyes"]
    span=person["span"]
    if kind=="face":
        if span<24:
            return None
        cx,cy=(ax+bx)/2,(ay+by)/2+.43*span
        side=round(6*span)
        w,h=round(2.42*span),round(3.25*span)
        if w*h>.12*width*height:
            return None
        boxes=[[round(cx-w/2),round(cy-h/2),w,h,round(.29*span)]]
    elif kind=="eyes":
        if span<22:
            return None
        cx,cy=(ax+bx)/2,(ay+by)/2
        side=round(span*5.6)
        boxes=[]
        for eye,(x,y) in zip(("left","right"),person["eyes"]):
            if obs["side"] not in ("both",eye):
                continue
            # Foreshortening makes the far eye narrower on a turned face.
            offset=(person["nose"][0]-cx)/span
            far=(offset>.22 and eye=="right") or (offset<-.22 and eye=="left")
            w,h=round((.64 if far else .94)*span),round(.56*span)
            boxes.append([round(x-w/2),round(y-h/2+.05*span),w,h,max(3,round(.12*span))])
    else:
        left,top,right,bottom=obs["box"]
        if not (0<=left<right<=1000 and 0<=top<bottom<=1000):
            return None
        x,y=round(left*width/1000),round(top*height/1000)
        w,h=round((right-left)*width/1000),round((bottom-top)*height/1000)
        if min(w,h)<16 or max(w,h)>.32*min(size) or w*h>.05*width*height:
            return None
        cx,cy=x+w/2,y+h/2
        if kind=="hand" and not any(math.dist((cx,cy),pt)<=max(w,h) for pt in person["wrists"]):
            return None
        side=round(max(w,h)*2.4)
        boxes=[[x,y,w,h,max(4,round(min(w,h)*.12))]]
    if not boxes:
        return None
    for i,item in enumerate(people,1):
        if kind in ("eyes","face") and i==slot:
            continue
        (px,py),(qx,qy)=item["eyes"]
        r=item["span"]
        face=[(px+qx)/2-1.8*r,(py+qy)/2-2.5*r,3.6*r,5.5*r]
        if any(overlap(face,box) for box in boxes):
            return None
    side=min(min(size),max(160,side))
    x=max(0,min(width-side,round(cx-side/2)))
    y=max(0,min(height-side,round(cy-side/2)))
    if any(u<x or v<y or u+w>x+side or v+h>y+side for u,v,w,h,_ in boxes):
        return None
    return [x,y,side],boxes



def guide_boxes(portrait,person,side):
    detected=landmarks(portrait,1)
    if not detected:
        return None
    (width,height),(ref,)=detected
    span=ref["span"]
    def orientation(face):
        a,b=face["eyes"]
        return ((face["nose"][0]-(a[0]+b[0])/2)/face["span"],(b[1]-a[1])/face["span"])
    if span<28 or math.dist(orientation(ref),orientation(person))>.31:
        return None
    boxes=[]
    for which,(cx,cy) in zip(("left","right"),ref["eyes"]):
        if side not in (which,"both"):
            continue
        dx=orientation(person)[0]
        far=(dx>.22 and which=="right") or (dx<-.22 and which=="left")
        w,h=round(span*(.67 if far else .89)),round(span*.50)
        shift=math.copysign(.06*span,dx) if far else 0
        x,y=round(cx-w/2+shift),round(cy-h/2+.035*span)
        if x<0 or y<0 or x+w>width or y+h>height:
            return None
        boxes.append([x,y,w,h])
    return boxes


def eligible(engine,shot,assets,scene,take,*,tether=False):
    image=take.get("image") or {}
    config=engine.config.get("image",{})
    if (not config.get("auto_still_models",True) or not config.get("local_repair",True)
            or config.get("use_custom_loras") or shot.get("relation")!="new_scene"
            or not image.get("graph_path") or not image.get("sha256") or image.get("lora_bindings")
            or image.get("pending_edit") or image.get("pending_repair") or (image.get("local_repair") and not image.get("patch_checked"))
            or image.get("repair_attempted") or any(take.get(k) or shot.get(k) for k in
                ("image_pass","video","video_pass","protected_source","wall_plate","surface_parent",
                 "after_step","authored_start_only","composition_reference","active_lora"))):
        return False
    if scene.get("use")=="start":
        # The published still stays immutable. Only a separately generated alternative may be patched.
        source=(scene.get("image") or {}).get("sha256")
        if not tether or not source or source==image["sha256"]:
            return False
    if any((shot.get(k) or {}).get("sha256")==image["sha256"] for k in ("keyframe","candidate_image")):
        return False
    cond=image.get("conditioning") or {}
    return (cond.get("shot_id")==shot["id"] and
            cond.get("asset_versions")=={k:a["version"] for k,a in assets.items()})


def propose(engine,job,shot,assets,scene,take,outcome,kind=None,actor_id=None,focus=None):
    checks=outcome.get("checks",{})
    kind=kind or problem(checks,outcome.get("ocular_only",[]))
    if outcome.get("decision")!="repair" or not kind or not eligible(engine,shot,assets,scene,take):
        return None
    image=take["image"]
    slots=positions(shot,image,outcome,kind=="face")
    if not slots or MODEL not in engine.client.request("/models/checkpoints",timeout=8):
        return None
    detected=landmarks(image,len(slots))
    if not detected:
        return None
    size,people=detected
    failed={k:outcome.get("findings",{}).get(k,"") for k,v in checks.items() if v=="fail" and (not focus or k in focus)}
    names={actor:assets[actor]["name"] for actor in slots}
    actors=[k for k,n in slots.items() if "opening_gaze_"+k in failed or "opening_eyes_"+str(n) in failed
            or "opening_face_"+k in failed or len(slots)==1]
    if actor_id:
        actors=[actor_id]
    if len(actors)>1 or any(a not in slots for a in actors):
        return None
    enum=lambda *values: {"type":"string","enum":[*values,"unclear"]}
    fields=dict(actor=enum(*(actors or slots)),correction={"type":"string","minLength":1,"maxLength":220})
    prompt=("Localize only the named defect in this starting frame. Other problems will be checked separately. "
            "Return actor unclear for uncertain location or if a larger pose change is required. "
            "Choose an actor ID. Write a short English positive visual description for correcting ONLY the "
            +kind+" in this shot, preserving expression, lighting, style and accessories. "
            f"Actors {names}. Numbered left to right {slots}. Opening direction {shot['image_prompt']}. "
            f"Failed checks {failed}.")
    pictures=[("Starting frame",image)]
    portrait=None
    if kind=="face":
        from . import sdxl
        portrait=opening_review._portrait(assets[actor_id])
        if not portrait:
            return None
        from .portrait_trial import recommendation
        tag=recommendation(shot.get("portrait_trial"),portrait)
        checkpoint=sdxl.ASIAN_REALISM.get(tag,MODEL)
        if checkpoint!=MODEL and not sdxl.available(engine.client,True,checkpoint):
            checkpoint=MODEL
        if not sdxl.available(engine.client,True,checkpoint):
            return None
        pictures.append(("Approved portrait of "+names[actor_id],portrait))
        prompt+=" Match this one face with the approved portrait at the current pose. Preserve lighting and expression."
    elif kind=="eyes":
        fields.update(side=enum("left","right","both"),direction=enum("left","right","down left",
                      "down right","down","up","forward","keep"))
        prompt+=(" Report defective eye side as seen on screen, both for changing gaze. Direction means "
                 "the REQUIRED pupil direction in screen coordinates from the script. Use keep for shape only. "
                 "Return unclear if the face contour, age, head angle, or anything outside the eyes must change.")
        if actors:
            portrait=opening_review._portrait(assets[actors[0]])
            if portrait:
                fields["guide"]=enum("aligned","no")
                pictures.append(("Approved portrait of "+names[actors[0]],portrait))
                prompt+=" Guide aligned ONLY if portrait head angle, glasses and both visible eyes match the intended gaze."
    else:
        fields["box"]={"type":"array","items":{"type":"integer","minimum":0,"maximum":1000},
                       "minItems":4,"maxItems":4}
        prompt+=" Give a tight box [left, top, right, bottom] on a 0..1000 grid around the defect only."
    obs=engine.survey_opening(job,prompt,frame_review.obj(fields),pictures)
    actor=obs.get("actor")
    if actor not in (actors or slots) or not opening_review._evidence(obs.get("correction")):
        return None
    prompt=obs["correction"]+" Same subject, natural texture, matching light and perspective."
    negative="distortion, blurry, artifacts, extra fingers, fused fingers, text"
    if kind=="eyes":
        direction=obs["direction"]
        if direction=="unclear" or obs["side"]=="unclear" or (direction=="keep" and
                ("opening_gaze_"+actor in failed or "opening_attention" in failed)):
            return None
        if direction!="keep":
            obs["side"]="both"
            prompt=f"Both irises gazing together toward screen {direction}. "+prompt
        prompt+=" Natural eyelids, clean iris edges and a single dark pupil per eye."
        negative+=", crossed eyes, divergent gaze, split pupil, opaque eyes, smudged iris"
    location=region(kind,size,people,slots[actor],obs)
    if not location:
        return None
    crop,boxes=location
    plan=dict(kind=kind,source=image["sha256"],actor=actor,name=names[actor],seed=int(image["sha256"][:12],16),
              crop=crop,regions=boxes,prompt=prompt,negative=negative,strength=.38,
              failed=failed,model=MODEL)
    if kind=="face":
        plan.update(guide=portrait,strength=.50 if checkpoint!=MODEL else .48,model=checkpoint)
    elif portrait and obs.get("guide")=="aligned":
        guides=guide_boxes(portrait,people[slots[actor]-1],obs["side"])
        if guides:
            plan.update(guide=portrait,guide_boxes=guides,strength=.25)
    return plan


def finish(studio,job,image):
    """Resume the same masked graph without losing the parent take or its conditioning."""
    engine=studio.engine
    directory=engine.directory(job)
    path=directory/"graph.json"
    target=directory/"repair.png"
    plan=image["pending_repair"]
    source=media.verify(image)
    if image["sha256"]!=plan["source"] or plan["model"]!=repair_model(plan):
        raise ValueError("Starting image or repair model changed.")
    workflow=graph("studio_"+plan["source"]+".png",plan,plan["seed"])
    if path.exists():
        if json.loads(path.read_bytes())!=workflow:
            from .comfy import Uncertain
            raise Uncertain("Masked workflow differs from the saved submission.")
    else:
        upload(engine.client,image)
        if plan.get("guide"):
            upload(engine.client,plan["guide"])
        atomic_write_json(path,workflow)
    engine.session.release()
    if not target.exists():
        outputs=engine.client.graph(job["id"],workflow,directory)
        images=outputs_of(outputs,("images",))
        if len(images)!=1:
            raise ValueError("Expected a single repaired image.")
        engine.client.download(images[0],target)
    verify_pixels(source,target,plan["regions"])
    result=studio._managed(job["project_id"],dict(path=str(target)),"image")
    log={k:v for k,v in plan.items() if k!="guide"}
    log.update(graph_path=str(path),portrait=(plan.get("guide") or {}).get("sha256"))
    return {**{k:v for k,v in image.items() if k!="pending_repair"},**result,"local_repair":log,
            "patch_checked":False,"patch_plan":plan,"repair_history":[*image.get("repair_history",[]),log]}


STRUCTURAL={"cast","framing","screen_layout","setting","set_scale","relative_height","blocking","proportions","scene_surroundings",
            "face_visibility","scripted_visibility","scene_lighting","scene_causality","silhouette_match","performer_match",
            "camera","edit_entry","opening_turn","build_match","prop_scale","weather_continuity"}
HANDS={"opening_hand_scale","hand_and_limb_integrity","opening_contact","opening_grip"}
MAX_STEPS=6


def structural(checks):
    return any(v=="fail" and (k in STRUCTURAL or k.startswith("build_match_")) for k,v in checks.items())


def scope(outcome):
    """Yield separately actionable problems. Never pass a focused verdict to the approval gate."""
    checks=outcome.get("checks",{})
    if structural(checks) or checks.get("cast")!="pass" or checks.get("framing")!="pass":
        return
    failed={k for k,v in checks.items() if v=="fail"}
    slots=outcome.get("face_slots",{})
    if any(v=="uncertain" and (k in STRUCTURAL or k in ("identity","face_match"))
           for k,v in checks.items()):
        return
    faces={k for k in slots if "opening_face_"+k in failed and k not in outcome.get("ocular_only",[])}
    if (failed & {"identity","face_match"}) and not faces:
        return
    for actor in sorted(faces):
        yield "face",actor,{"opening_face_"+actor}
    if faces:
        return
    if any(k.startswith("opening_face_") and v=="uncertain" for k,v in checks.items()):
        return
    for actor,n in slots.items():
        focus=failed & {"opening_gaze_"+actor,"opening_eyes_"+str(n),"opening_face_"+actor}
        if focus:
            yield "eyes",actor,focus
    if failed & HANDS:
        yield "hand",None,failed & HANDS
    if "wardrobe" in failed:
        yield "clothing",None,{"wardrobe"}


def tether_region(size,obs):
    """Keep the collar, post and head outside the patch. Allow space for a hanging curve."""
    width,height=size
    points=obs.get("points")
    if (obs.get("clearance")!="clear" or obs.get("shape")!="straight"
            or not isinstance(points,list) or len(points)!=6
            or not all(type(n) is int and 0<=n<=1000 for n in points)):
        return None
    ax,ay,bx,by,head,ground=[round(n*dim/1000) for n,dim in zip(points,(width,height,width,height,height,height))]
    gap=abs(bx-ax)
    if not .07*width<gap<.45*width or min(ay,by)<=head:
        return None
    margin=max(4,round(.012*height))
    left=min(ax,bx)+margin
    w=gap-2*margin
    top=max(head+margin,min(ay,by)-2*margin)
    bottom=min(ground-margin,max(ay,by)+round(.36*height))
    h=bottom-top
    if (w<6*margin or bottom-max(ay,by)<.12*height or w*h>.145*width*height
            or max(w,h)>min(width,height)):
        return None
    side=min(width,height,round(max(w,h)*1.65))
    x=max(0,min(width-side,left-(side-w)//2))
    y=max(0,min(height-side,top-(side-h)//2))
    return [x,y,side],[[left,top,w,h,margin]]


def retain_tether(shot,assets,outcome):
    """An unverified tether is not a reason to discard a matched animal and set."""
    from . import shot_conditioning
    checks=outcome.get("checks",{})
    cast=shot.get("incoming",{}).get("cast",[])
    if ("tether_slack" not in checks or shot.get("relation")!="new_scene" or len(cast)!=1
            or not shot_conditioning.nonhuman(assets.get(cast[0],{}))
            or any(checks.get(k)!="pass" for k in ("identity","cast","framing","anatomy","setting"))):
        return False
    bad={k for k,v in checks.items() if v in ("fail","uncertain")}
    return bool(bad & {"tether_slack","physical_evidence","physical_logic","scene_causality"}) and bad<={
        "tether_slack","physical_evidence","physical_logic","scene_surroundings","scene_causality","scene_lighting"}


def tether_plan(engine,job,shot,assets,image,outcome):
    from PIL import Image
    from . import shot_conditioning
    checks=outcome["checks"]
    bad={k for k,v in checks.items() if v in ("fail","uncertain")}
    if (checks.get("tether_slack") not in ("fail","uncertain") or not bad<={"physical_evidence","physical_logic","tether_slack","scene_surroundings","scene_causality"}
            or any(checks.get(k)!="pass" for k in ("identity","cast","framing","anatomy","setting"))
            or len(shot["incoming"]["cast"])!=1):
        return None
    actor=shot["incoming"]["cast"][0]
    if not shot_conditioning.nonhuman(assets[actor]) or MODEL not in engine.client.request("/models/checkpoints",timeout=8):
        return None
    fields=dict(points={"type":"array","items":{"type":"integer","minimum":0,"maximum":1000},"minItems":6,"maxItems":6},
                shape={"type":"string","enum":["straight","sagging","unclear"]},
                clearance={"type":"string","enum":["clear","blocked","unclear"]})
    question=("Locate the collar clasp and fixed post ring in the image. Report points on a 0..1000 grid "
              "[clasp x, clasp y, post ring x, post ring y, bottom of animal head y, ground y]. "
              "Use clear ONLY if a single straight tether between these two visible ends is the sole defect, "
              "and there is open background for a deep hanging curve without covering legs or other objects. "
              "If the neck, posture, an attachment or surroundings also need repair use blocked.")
    obs=engine.survey_opening(job,question,frame_review.obj(fields),[("Candidate image",image)])
    with Image.open(media.verify(image)) as im:
        location=tether_region(im.size,obs)
    if not location:
        return None
    crop,boxes=location
    return dict(kind="tether",source=image["sha256"],actor=actor,name=assets[actor]["name"],
                seed=int(image["sha256"][:12],16),crop=crop,regions=boxes,model=MODEL,strength=.78,
                prompt="One long loose tether of the same material, hanging in a deep rounded U under gravity "
                       "from the existing collar clasp up to the existing post ring. Continuous connections. "
                       "Matching background, texture, light and perspective.",
                negative="straight taut line, extra chain, disconnected ends, floating links, distortion",
                failed={k:outcome.get("findings",{}).get(k,"") for k in bad})


def next_plan(engine,job,shot,assets,scene,take,outcome):
    image=take["image"]
    history=image.get("repair_history",[])
    tether=outcome.get("checks",{}).get("tether_slack") in ("fail","uncertain")
    if (not (outcome.get("decision")=="repair" or (tether and outcome.get("decision")=="uncertain"))
            or len(history)>=MAX_STEPS or not eligible(engine,shot,assets,scene,take,tether=tether)):
        return None
    # An unrelated uncertain gesture need not prevent an isolated identity repair.
    checks=outcome["checks"]
    if (outcome.get("decision")=="repair" and checks.get("cast")==checks.get("framing")=="pass"
            and not any(v=="fail" and (k in STRUCTURAL or k.startswith("build_match_")) for k,v in checks.items())):
        for actor,identity in sorted(outcome.get("face_identities",{}).items()):
            if (checks.get("opening_face_"+actor)=="fail" and actor not in outcome.get("ocular_only",[])
                    and (identity=="different" or actor in outcome.get("age_mismatches",[]))):
                from . import portrait_repair
                return portrait_repair.plan(engine,job,shot,assets,image,outcome,actor)
    if tether:
        plan=tether_plan(engine,job,shot,assets,image,outcome)
        if not plan or any(overlap(a,b) for prev in history for a in prev["regions"] for b in plan["regions"]):
            return None
        plan["before"]=outcome["checks"]
        return plan
    if structural(outcome.get("checks",{})):
        return None
    # A single obvious issue follows the same path as the first local repair.
    plans=list(scope(outcome))
    if not plans:
        plans=[(None,None,None)]
    for kind,actor,focus in plans:
        plan=propose(engine,job,shot,assets,scene,take,outcome,kind,actor,focus)
        if not plan:
            continue
        if any(overlap(a,b) for prev in history for a in prev["regions"] for b in plan["regions"]):
            continue
        plan["before"]=outcome["checks"]
        return plan
    return None


def reconcile(root,image,outcome):
    """Discard a patch that fails its intended check or breaks a previously passing check."""
    patch=image.get("local_repair") or {}
    before=patch.get("before")
    if not before or image.get("patch_checked"):
        return image
    now=outcome.get("checks",{})
    if (all(now.get(k)=="pass" for k in patch["failed"])
            and (patch.get("method")!="portrait_comparison" or
                 outcome.get("face_identities",{}).get(patch["actor"])=="same")
            and all(now.get(k)=="pass" for k,v in before.items() if v=="pass")):
        return {**{k:v for k,v in image.items() if k!="patch_plan"},"patch_checked":True}
    prior=patch["source"]
    history=image["repair_history"][:-1]
    old={**image,"sha256":prior,"path":str(root/"media"/(prior+".png")),
         "repair_attempted":True,"patch_checked":True,"repair_history":history,
         "edit_notice":"Local change did not clear review. Restored the previous composition.",
         "declined_patch":{"sha256":image["sha256"],"checks":now,"repair":patch}}
    old.pop("local_repair",None)
    if patch.get("method")=="portrait_comparison":
        old["portrait_comparison"]=dict(patch["comparison"],choice=None,rolled_back=patch["model"])
    if history:
        old["local_repair"]=history[-1]
    plan=old.pop("patch_plan",None)
    if plan and not plan.get("retry") and outcome.get("decision")=="repair":
        # One alternate seed from the same clean pixels, never from the failed patch.
        strength=plan["strength"]*(.8 if any(now.get(k)!="pass" for k,v in before.items() if v=="pass") else 1.18)
        old["pending_repair"]={**plan,"seed":plan["seed"]+1,"strength":round(strength,3),"retry":True}
        old.pop("repair_attempted")
    media.verify(old)
    return old
