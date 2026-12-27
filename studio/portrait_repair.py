"""Portrait-guided alternatives for a single mismatched actor in a generated still."""
import copy
import io
import json
import math
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import contracts, evidence_review, frame_review, local_repair as lr, media, opening_review
from . import portrait_trial, qwen_edit, sdxl, still_models
from .atomic_write import atomic_write_json
from .comfy import Uncertain, outputs_of


def geometry(size,people,slot,*,profile_edge=False):
    """Fit a conservative inner contour. Ear-to-nose scale survives profile foreshortening."""
    person=people[slot-1]
    (ax,ay),(bx,by)=person["eyes"]
    nx,ny=person["nose"]
    cx,cy=(ax+bx)/2,(ay+by)/2
    span=person["span"]
    if abs(ay-by)>(.45 if profile_edge else .35)*span or ny<=cy:
        return
    ears=person.get("ears",[])
    ear=max(ears,key=lambda p:abs(p[0]-nx),default=None)
    reach=abs(ear[0]-nx) if ear else 0
    if reach>2.55*span:
        sign=1 if nx>ear[0] else -1
        if not (sign*(nx-cx)>0 and .14*reach<ny-cy<.55*reach and abs(ear[1]-cy)<.6*reach):
            return
        pose="right profile" if sign>0 else "left profile"
        # Coordinates relative to the nose, with the eye line at y=0.
        outline=[(-.86,.31),(-.81,.13),(-.69,.09),(-.58,-.17),(-.26,-.32),
                 (-.07,-.27),(-.07,.06),(.01,.26),(-.08,.41),(-.12,.60),
                 (-.21,.82),(-.39,.81),(-.68,.67),(-.86,.5)]
        if profile_edge:
            # Allow small changes to the actual profile, including the tip and chin.
            outline=[(-.93,.29),(-.85,.08),(-.66,-.24),(-.37,-.43),(.03,-.40),
                     (.10,.06),(.20,.32),(.09,.74),(-.08,1.02),(-.47,.99),(-.85,.72)]
        points=[(round(nx+sign*u*reach),round(cy+v*reach)) for u,v in outline]
        scale=reach*2.85
    else:
        if span<24 or not .20*span<ny-cy<1.05*span or abs(nx-cx)>.52*span:
            return
        pose="front" if abs(nx-cx)<.17*span else ("turned right" if nx>cx else "turned left")
        lower=min(1.76,max(1.32,2.6*(ny-cy)/span))
        outline=[(-.88,-.32),(-.53,-.51),(.53,-.51),(.88,-.32),(.91,.37),
                 (.73,.93),(.38,lower-.12),(0,lower),(-.38,lower-.12),(-.73,.93),(-.91,.37)]
        points=[(round(cx+u*span+.35*(nx-cx)*max(v,0)),round(cy+v*span)) for u,v in outline]
        scale=span*5.5
    xs,ys=zip(*points)
    x,y=min(xs),min(ys)
    w,h=max(xs)-x+1,max(ys)-y+1
    if (min(w,h)<42 or x<0 or y<0 or x+w>size[0] or y+h>size[1] or w*h>.12*math.prod(size)):
        return
    region=[x,y,w,h,max(3,round(min(w,h)*.055))]
    for i,other in enumerate(people,1):
        if i!=slot:
            r=max(other["span"]*1.65,abs(other["nose"][1]-other["eyes"][0][1])*2)
            u,v=other["nose"]
            if lr.overlap(region,[u-r,v-r,2*r,2*r]):
                return
        if any(x-w*.25<u<x+1.25*w and y-h*.25<v<y+1.25*h for u,v in other["wrists"]):
            return
    side=min(min(size),max(160,round(scale)))
    left=max(0,min(size[0]-side,round(x+(w-side)/2)))
    top=max(0,min(size[1]-side,round(y+(h-side)/2)))
    if not (left<=x and top<=y and x+w<=left+side and y+h<=top+side):
        return
    return dict(pose=pose,outline=points,regions=[region],crop=[left,top,side])


def mask(plan):
    x,y,side=plan["crop"]
    edge=plan["regions"][0][-1]
    area=Image.new("L",(side,side))
    ImageDraw.Draw(area).polygon([(u-x,v-y) for u,v in plan["outline"]],fill=255)
    # Feather inward only. No Gaussian tails outside the actor.
    return ImageChops.darker(area,area.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(edge*.6)))


def models(client,trial,portrait):
    available=[key for key in ("flux2","qwen") if still_models.installed(client,key)]
    tag=portrait_trial.recommendation(trial,portrait)
    if tag and sdxl.available(client,True,sdxl.ASIAN_REALISM[tag]):
        available.append(tag)
    if len(available)<2 and sdxl.available(client,True,lr.MODEL):
        available.append("sdxl")
    if len(available)<2:
        for version,file in sdxl.ASIAN_REALISM.items():
            if version not in available and sdxl.available(client,True,file):
                available.append(version)
            if len(available)>=2:
                break
    return available


def plan(engine,job,shot,assets,image,outcome,actor):
    slots=lr.positions(shot,image,outcome,True)
    ref=opening_review._portrait(assets[actor])
    policy=(shot.get("face_policy") or {}).get(actor) or {}
    if (not slots or not ref or ref.get("role") not in ("identity_photo","face_closeup")
            or not ref.get("sha256") or policy.get("mode","visible")!="visible"
            or outcome.get("reviewed_portraits",{}).get(actor,ref["sha256"])!=ref["sha256"]):
        return
    detected=lr.landmarks(image,len(slots))
    pair=shot.get("portrait_views",{}).get(actor,{})
    area=geometry(*detected,slots[actor],profile_edge=bool(pair.get("profile"))) if detected else None
    if not area:
        return
    view=angle_reference(pair,ref,area["pose"])
    for step in image.get("repair_history",[]):
        if not any(lr.overlap(area["regions"][0],box) for box in step["regions"]):
            continue
        old=step.get("angle") or (step.get("angle_view") or {}).get("sha256")
        if not (step.get("kind")=="face" and step.get("actor")==actor and view and view.get("shape_checks")
                and old and old!=view["sha256"]):
            return
    if area["pose"].endswith("profile") and pair.get("profile") and not view:
        return
    options=models(engine.client,shot.get("portrait_trial"),ref)
    if not options:
        return
    name=assets[actor]["name"]
    pose=area["pose"]
    prompt=(f"Inspect the visible side of {name}'s face in the FIRST crop ({pose}). "
            "Is an object, hand or another person crossing the face? A far eye hidden by the nose, glasses "
            "and normal shading are expected. Use concealed if the visible eye, nose and mouth are unreadable "
            "or the face is a silhouette. Describe the approved SECOND portrait's brow, eyelid, nose, cheek, "
            "lips and chin in one sentence. Ignore grooming.")
    schema=frame_review.obj(dict(obstruction={"type":"string","enum":["none","object","concealed","unclear"]},
                                 features={"type":"string","minLength":10,"maxLength":240}))
    detail=crop(engine.directory(job),image,area)
    obs=engine.survey_opening(job,prompt,schema,[("Source pose",detail),("Approved portrait",ref)])
    if obs.get("obstruction")!="none" or not opening_review._evidence(obs.get("features")):
        return
    return dict(**area,kind="face",method="portrait_comparison",source=image["sha256"],actor=actor,
                name=name,guide=ref,angle_view=view,seed=int(image["sha256"][:12],16),models=options,results={},
                before=outcome["checks"],failed=["opening_face_"+actor],
                prompt=(f"Recreate the entire visible face of the exact person from the portrait in {pose}. "
                        "Keep the original shot's head angle, gaze, expression, hair, accessories, light "
                        "and visual style. Match the portrait's facial structure and apparent age. "+obs["features"]))


def angle_reference(views,ref,pose):
    from . import portrait_views
    if pose=="front":
        return None
    angle="profile" if "profile" in pose else "three_quarter"
    side="right" if "right" in pose else "left"
    item=views.get(angle)
    if portrait_views.verified(item,ref,angle,side):
        return item


def graph(plan,key):
    size=768
    x,y,side=plan["crop"]
    seed=plan["seed"]
    ref=plan["guide"]
    prompt=plan["prompt"]
    view=plan.get("angle_view")
    if view and angle_reference({view["angle"]:view},ref,plan["pose"])!=view:
        raise ValueError("Unverified or mismatched portrait angle.")
    refs=[ref,view] if view else [ref]
    if view:
        prompt+=" Match the master portrait's identity. The extra angle shows the same subject's facial contours only. Retain the shot's own light, gaze and accessories."
    if key=="flux2":
        g=still_models.graph(key,dict(prompt=prompt,width=size,height=size,seed=seed,image_ingredients=refs))
        g.pop("empty")
        g["sampler"]["inputs"]["sampler_name"]="euler"
        g["schedule"]=dict(class_type="ManualSigmas",inputs=dict(sigmas="0.875,0.805,0.718,0.604,0.455,0.298,0.14,0"))
        g["scale_0"]["inputs"].update(megapixels=.55,upscale_method="lanczos",resolution_steps=16)
    elif key=="qwen":
        g=qwen_edit.build_graph(["",*(r["path"] for r in refs)],"Use image 1 for pose and image 2 for identity. "+prompt,seed)
        g.pop("image1")
        g.pop("latent")
        for part in ("positive","negative"):
            g[part]["inputs"]["image1"]=["pose",0]
        g["sample"]["inputs"].update(steps=24,denoise=.94)
    else:
        # Reuse the SDXL face adapter and sampler with the same contour as both edit models.
        recipe=dict(plan,model=sdxl.ASIAN_REALISM.get(key,lr.MODEL),strength=.48,
                    negative="distorted face, deformed eyes, seams, unnatural skin, text")
        g=lr.graph("studio_"+plan["source"]+".png",recipe,seed)
        for node in ("blank","area0","soft0","region0","mono"):
            g.pop(node)
        g["large"]["inputs"]["image"]=["alpha",0]
        g["protect"]["inputs"]["mask"]=["boundary",0]
    def add(node,kind,**inputs):
        g[node]=dict(class_type=kind,inputs=inputs)
        return [node,0]
    alpha=add("alpha","LoadImage",image="studio_"+plan["mask"]["sha256"]+".png")
    boundary=add("boundary","ImageToMask",image=alpha,channel="red")
    if key in ("flux2","qwen"):
        source=add("source","LoadImage",image="studio_"+plan["source"]+".png")
        cut=add("cut","ImageCrop",image=source,x=x,y=y,width=side,height=side)
        pose=add("pose","ImageScale",image=cut,width=size,height=size,upscale_method="lanczos",crop="disabled")
        canvas=add("canvas","VAEEncode",pixels=pose,vae=["vae",0])
        big=add("large","ImageScale",image=alpha,width=size,height=size,upscale_method="bilinear",crop="disabled")
        noise=add("mask","ImageToMask",image=big,channel="red")
        g["sample"]["inputs"]["latent_image"]=add("masked","SetLatentNoiseMask",samples=canvas,mask=noise)
        patch=add("patch","ImageScale",image=["decode",0],width=side,height=side,upscale_method="area",crop="disabled")
        g["result"]["inputs"]["images"]=add("protect","ImageCompositeMasked",destination=source,source=patch,
                                            x=x,y=y,resize_source=False,mask=boundary)
    return g

def verify(original,rendered,plan):
    x,y,side=plan["crop"]
    with Image.open(media.verify(original)) as before,Image.open(rendered) as after:
        if before.size!=after.size or before.mode!="RGB" or after.mode!="RGB":
            raise ValueError("Portrait repair changed the image format.")
        diff=ImageChops.difference(before,after)
        area=Image.new("L",before.size)
        area.paste(mask(plan).point(lambda p:255 if p else 0),(x,y))
        # A beard-only or eye-only edit cannot represent a full-face comparison.
        box=diff.getbbox()
        _,top,_,height,_=plan["regions"][0]
        if (not box or box[1]>top+.4*height or box[3]<top+.65*height
                or ImageChops.composite(Image.new("RGB",diff.size),diff,area).getbbox()):
            raise ValueError("Missing change or pixels changed outside the approved face mask.")


def render(studio,job,image,plan,key):
    engine=studio.engine
    directory=engine.directory(job)
    path=directory/"graph.json"
    target=directory/"repair.png"
    buf=io.BytesIO()
    mask(plan).convert("RGB").save(buf,"PNG")
    prepared=dict(plan,mask=media.save_bytes(directory,buf.getvalue(),".png","face-mask.png"))
    workflow=graph(prepared,key)
    if path.exists():
        if json.loads(path.read_bytes())!=workflow:
            raise Uncertain("Face comparison graph changed since submission.")
    else:
        for item in (image,prepared["mask"],plan["guide"]):
            lr.upload(engine.client,item)
        atomic_write_json(path,workflow)
    engine.session.release()
    if not target.exists():
        outputs=engine.client.graph(job["id"],workflow,directory)
        files=outputs_of(outputs,("images",))
        if len(files)!=1:
            raise ValueError("Expected one portrait repair.")
        engine.client.download(files[0],target)
    verify(image,target,plan)
    item=studio._managed(job["project_id"],dict(path=str(target)),"image")
    verify(image,media.verify(item),plan)
    return dict(item,graph_path=str(path),mask=prepared["mask"]["sha256"])


def ballot(engine,job,guide,views,order,angle_view=None):
    names=[f"view_{i+1}" for i in range(len(order))]
    def enum(*items):
        return {"type":"string","enum":list(items)}
    # Labels first, so a verbose description cannot truncate a required judgment.
    grade=frame_review.obj(dict(likeness=enum("same","similar","different","unclear"),
                                pose=enum("preserved","changed","unclear"),
                                anatomy=enum("natural","fault","unclear"),
                                evidence={"type":"string","minLength":10,"maxLength":190}))
    fields=frame_review.obj({**dict.fromkeys(names,grade),"closest":enum(*names,"none")})
    prompt=("Review one fictional character. The approved portrait defines identity. The source crop defines "
            "pose, gaze, light and expression. Compare each numbered view independently against both. "
            "Use visible brow and upper lid, nose, cheek, lips, jaw and apparent age. Never infer eye spacing "
            "in profile. Hair, stubble and costume do not establish a match. Same requires at least two "
            "specific visible matching landmarks. Similar means resemblance without convincing identity. "
            "A changed head turn, gaze or expression fails pose. Warped eyes, seams, unnatural skin, a missing "
            "accessory or inconsistent lighting fail anatomy. Cite visible landmarks in one short sentence. "
            "Choose the closest convincing natural view with preserved pose. If none qualifies choose none.")
    pictures=[("Approved portrait",guide),("Source pose",views["original"])]
    if angle_view:
        from . import portrait_views
        if portrait_views.verified(angle_view,guide):
            pictures.append(("Checked alternate view of the same individual",angle_view))
            prompt+=" Compare the visible outline against the supplied alternate angle. Keep the original portrait as the identity authority."
    pictures.extend((name,views[key]) for name,key in zip(names,order))
    response=engine.survey_opening(job,prompt,fields,pictures)
    return dict(order=order,ratings={key:response.get(name,{}) for name,key in zip(names,order)},
                choice=dict(zip(names,order)).get(response.get("closest")))


def choose(votes):
    """A relative win alone never warrants replacing a face."""
    if len(votes)!=2:
        return None
    key=votes[0].get("choice")
    if not key or key=="original" or votes[1].get("choice")!=key:
        return None
    for vote in votes:
        mark=vote["ratings"].get(key) or {}
        if (mark.get("likeness")!="same" or mark.get("pose")!="preserved" or mark.get("anatomy")!="natural"
                or len(str(mark.get("evidence") or "").strip())<10
                or evidence_review.conflict("pass",mark.get("evidence"))):
            return None
    return key


def crop(directory,item,plan):
    x,y,side=plan["crop"]
    with Image.open(media.verify(item)) as source:
        buf=io.BytesIO()
        source.crop((x,y,x+side,y+side)).save(buf,"PNG")
        return media.save_bytes(directory,buf.getvalue(),".png","view.png")


def compare(engine,job,image,plan):
    directory=engine.directory(job)
    views={}
    for key,item in {"original":image,**plan["results"]}.items():
        if not item.get("sha256"):
            continue
        views[key]=crop(directory,item,plan)
    if len(views)<2:
        return []
    order=sorted(views,key=lambda k:views[k]["sha256"])
    alternate=copy.copy(engine)
    alternate.config=copy.deepcopy(engine.config)
    quality=alternate.config.get("image_quality") or {}
    peer=quality.get("peer") or {}
    if peer.get("model") and peer.get("mmproj") and all(Path(peer[k]).is_file() for k in ("model","mmproj")):
        quality.update({k:peer[k] for k in ("model","mmproj","gpu_layers") if k in peer})
        quality.pop("fallback",None)
    votes=[]
    for reviewer,keys in ((engine,order),(alternate,order[::-1])):
        vote=ballot(reviewer,job,plan["guide"],views,keys,plan.get("angle_view"))
        vote["reviewer"]=Path(reviewer.config.get("image_quality",{}).get("model","")).name
        votes.append(vote)
    return votes


def step(studio,job,image,progress):
    """Persist one completed model at a time. Never condition one candidate on another."""
    plan=image["pending_repair"]
    if image["sha256"]!=plan["source"]:
        raise ValueError("Portrait repair source changed.")
    media.verify(image)
    media.verify(plan["guide"])
    for key in plan["models"]:
        if key in plan["results"]:
            continue
        progress(f"{plan['name']} · full face · {key}")
        digest=contracts.digest([plan["source"],plan["guide"]["sha256"],plan["outline"],key,
                                 (plan.get("angle_view") or {}).get("sha256")])
        node={**job,"id":str(uuid.uuid5(uuid.UUID(job["id"]),digest))}
        try:
            plan["results"][key]=render(studio,node,image,plan,key)
        except ValueError as error:
            plan["results"][key]={"error":str(error)[:200]}
        return image
    progress(f"{plan['name']} · comparing portrait repairs")
    votes=compare(studio.engine,job,image,plan)
    choice=choose(votes)
    original={k:v for k,v in image.items() if k!="pending_repair"}
    report=dict(source=plan["source"],actor=plan["actor"],portrait=plan["guide"]["sha256"],
                results=plan["results"],votes=votes,choice=choice)
    if not choice:
        return dict(original,portrait_comparison=report,repair_attempted=True,
                    edit_notice=f"Kept the original. No agreed portrait improvement for {plan['name']}.")
    selected=plan["results"][choice]
    verify(image,media.verify(selected),plan)
    log={k:v for k,v in plan.items() if k not in ("guide","results")}
    log.update(model=choice,graph_path=selected["graph_path"],portrait=report["portrait"],comparison=report)
    return dict(original,path=selected["path"],sha256=selected["sha256"],name=selected["name"],
                local_repair=log,patch_checked=False,repair_history=[*image.get("repair_history",[]),log])
