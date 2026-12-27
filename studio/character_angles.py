"""Single-view character studies for the LoRA review tray. Never changes the cast bible."""
import json
from pathlib import Path
from PIL import Image
from . import contracts, media, portrait_views, shot_conditioning, still_models
from .atomic_write import atomic_write_json
from .comfy import outputs_of

ANGLES={
    "front":"Front view, head facing the lens squarely. Both ears equally visible. Level eyes looking straight into the lens.",
    "right_profile":"Exact side view facing screen right, looking horizontally right. Only the near eye and ear are visible, with the nose and both lips in silhouette against the background.",
    "left_profile":"Exact side view facing screen left, looking horizontally left. Only the near eye and ear are visible, with the nose and both lips in silhouette against the background.",
    "high_angle":"High angle portrait from 35 degrees above eye level. Look down on the crown and face. The actor faces forward with a level head. Both eyes, cheeks, nose and chin visible.",
    "low_angle":"Low angle portrait from 25 degrees below eye level. Look up from the upper chest toward the face. The actor faces forward. Show underside of chin, jaw, nostrils, brow and both eyes.",
    "three_quarter":"Three-quarter view facing screen left at 45 degrees. Both eyes visible, the farther cheek appears narrower. Gaze follows the turn.",
    "back":"Direct rear view of head and shoulders. Show the back of the hairstyle, both ears, nape and shoulders above the coat collar. The face is completely hidden."
}


LOCATION={
    "front":"Straight-on establishing view, level horizon. Face the principal landmark directly.",
    "left":"Move a few steps left and look back toward the same landmark, revealing its left side.",
    "right":"Move a few steps right and look back toward the same landmark, revealing its right side.",
    "back":"Reverse view across the same space. Look back toward the original camera position from behind the main landmark.",
    "high_angle":"Look down from a high vantage point inside this space at the same layout, near overhead.",
    "low_angle":"Low viewpoint just above floor or ground, looking up through this same space."
}
SHADOW={
    "front":"Head-on frontal view of the same projected outline on the wall.",
    "left":"View the same shadow on the wall from an oblique viewpoint on the left.",
    "right":"View the same shadow on the wall from an oblique viewpoint on the right.",
    "back":"Pull back for a wider view of the same shadow on the same wall, showing the surroundings.",
    "high_angle":"View down at the wall and projection from a higher viewpoint.",
    "low_angle":"View the wall and projection from close to ground level."
}


def shadow_graph(shape,wall,*,size,scale=1.,offset=(0,0),fills=(),threshold=.7,opacity=.84,softness=2.,floor=None,leg_fade=None):
    """Project a black-on-white study onto an unoccupied wall using native ComfyUI nodes.

    fills cover stray light marks inside the outline, in source pixel coordinates.
    Darken the original surface so its lighting and texture continue through the shadow.
    """
    from . import workflows
    w,h=size
    width,height=round(scale*w),round(scale*h)
    x,y=offset
    if min(x,y)<0 or min(width,height)<1 or x+width>w or y+height>h:
        raise ValueError("Keep the entire projection in frame.")
    g,add=workflows.graph_builder()
    src=add("shape","LoadImage",image=shape)
    plate=add("plate","LoadImage",image=wall)
    channel=add("channel","ImageToMask",image=src,channel="green")
    bright=add("bright","ThresholdMask",mask=channel,value=threshold)
    mask=add("outline","InvertMask",mask=bright)
    for i,(left,top,bw,bh) in enumerate(fills):
        fill=add("fill"+str(i),"SolidMask",width=bw,height=bh,value=1.)
        mask=add("cover"+str(i),"MaskComposite",destination=mask,source=fill,x=left,y=top,operation="add")
    mono=add("mono","MaskToImage",mask=mask)
    scaled=add("scaled","ImageScale",image=mono,width=width,height=height,upscale_method="lanczos",crop="disabled")
    penumbra=add("edge","ImageBlur",image=scaled,blur_radius=min(31,max(1,round(3*softness))),sigma=softness)
    shadow=add("shadow","ImageToMask",image=penumbra,channel="green")
    blank=add("blank","SolidMask",value=0.,width=w,height=h)
    projection=add("projection","MaskComposite",destination=blank,source=shadow,x=x,y=y,operation="add")
    if floor:
        seam,horizon,reach,drift=floor
        if not (0<horizon<seam<h and 0<reach<=h-horizon and 0<=drift<w):
            raise ValueError("Invalid wall or ground plane.")
        def strip(tag,source,y0,length,out_h):
            piece=add(tag+"_crop","ImageCrop",image=source,x=0,y=y0,width=w,height=length)
            return add(tag+"_scale","ImageScale",image=piece,width=w,height=out_h,upscale_method="bicubic",crop="disabled")
        # Reframe the blank set to reveal more ground. Keep the joint between planes fixed.
        upper=strip("wall",plate,0,seam,horizon)
        lower=strip("paving",plate,seam,h-seam,h-horizon)
        plate=add("surface","ImageCompositeMasked",destination=plate,source=upper,x=0,y=0,resize_source=False)
        plate=add("ground","ImageCompositeMasked",destination=plate,source=lower,x=0,y=horizon,resize_source=False)
        full=add("matte","MaskToImage",mask=projection)
        top=add("upright","ImageCrop",image=full,x=0,y=0,width=w,height=horizon)
        upright=add("cast","ImageToMask",image=top,channel="green")
        projection=add("on_wall","MaskComposite",destination=blank,source=upright,x=0,y=0,operation="add")
        base=strip("foreshorten",full,horizon,h-horizon,reach)
        for i in range(reach):
            row=add("slice"+str(i),"ImageCrop",image=base,x=0,y=i,width=w,height=1)
            band=add("row"+str(i),"ImageToMask",image=row,channel="green")
            projection=add("ground"+str(i),"MaskComposite",destination=projection,source=band,
                           x=round(drift*i/reach),y=horizon+i,operation="add")
    if leg_fade:
        start,softness,fade=leg_fade
        if not floor or not 0<start<horizon or not 1<=softness<=80 or not 0<=fade<=1:
            raise ValueError("Choose a leg fade above the floor and a valid blur and opacity.")
        # Diffuse the lower shadow, leaving the entire wall and the reflected light in focus.
        projected=add("projected","MaskToImage",mask=projection)
        factor=max(1,round(softness/5))
        small=add("reduced","ImageScale",image=projected,width=max(1,w//factor),height=max(1,h//factor),
                  upscale_method="area",crop="disabled")
        sigma=softness/factor
        blur=add("diffuse","ImageBlur",image=small,blur_radius=min(31,round(3*sigma)),sigma=sigma)
        diffuse=add("spread","ImageScale",image=blur,width=w,height=h,upscale_method="bilinear",crop="disabled")
        clear=add("clear","EmptyImage",width=w,height=h,batch_size=1,color=0)
        diffuse=add("weaken","ImageBlend",image1=diffuse,image2=clear,blend_mode="normal",blend_factor=fade)
        grad=add("leg_area","SolidMask",value=1.,width=w,height=h-start)
        grad=add("leg_transition","FeatherMask",mask=grad,top=min(h-start,horizon-start+reach//3),left=0,right=0,bottom=0)
        grad=add("leg_zone","MaskComposite",destination=blank,source=grad,x=0,y=start,operation="add")
        mixed=add("attenuate","ImageCompositeMasked",destination=projected,source=diffuse,mask=grad,x=0,y=0,resize_source=False)
        projection=add("faded","ImageToMask",image=mixed,channel="green")
    black=add("black","EmptyImage",width=w,height=h,batch_size=1,color=0)
    dark=add("dark","ImageBlend",image1=plate,image2=black,blend_factor=opacity,blend_mode="normal")
    image=add("composite","ImageCompositeMasked",destination=plate,source=dark,mask=projection,x=0,y=0,resize_source=False)
    add("result","PreviewImage",images=image)
    return g


def category(asset):
    approved=asset.get("approved") or {}
    if asset.get("kind")=="location":
        return "location"
    if asset.get("kind")!="character":
        raise ValueError("Choose a character or location.")
    if approved.get("form")=="shadow":
        return "shadow"
    if shot_conditioning.nonhuman(approved):
        return "animal"
    if not portrait_views.master(approved):
        facts=str(approved.get('description','')).lower()
        if any(term in facts for term in ('silhouette','face concealed','侧影','暗处','剪影')):
            return 'silhouette'
        return 'figure'
    return "portrait"


def angles(asset):
    return {"location":LOCATION,"shadow":SHADOW}.get(category(asset),ANGLES)


def size(asset):
    return (1152,672) if category(asset) in ("location","shadow") else (896,960)


def sources(asset):
    approved=asset.get("approved") or {}
    mode=category(asset)
    roles={"location":("establishing_wide","location_reference"),"shadow":("silhouette_profile",),
           "silhouette":("full_body_front","silhouette_profile"),"figure":("full_body_front",),"animal":("identity_photo","full_body_profile","full_body_front")}
    pictures=[v for v in approved.get("images",[]) if v.get("role")!="design_sheet"]
    if mode=="portrait":
        ref=portrait_views.master(approved)
    else:
        ref=next((v for role in roles[mode] for v in pictures if v.get("role")==role),None)
        if not ref and mode=="location" and pictures:
            ref=pictures[0]
    if not ref or not ref.get("sha256"):
        raise ValueError("Publish a single-view reference first.")
    back=next((v for v in approved.get("images",[]) if v.get("role")=="full_body_back"),None)
    return ref,back


def animal_body(asset,ref):
    return next((v for role in ("full_body_profile","full_body_front")
                 for v in asset["approved"]["images"] if v["role"]==role and v["sha256"]!=ref["sha256"]),None)


def graph(asset,angle,model,attempt=0):
    ref,back=sources(asset)
    if angle not in angles(asset) or model not in ("flux2","flux3"):
        raise ValueError("Unsupported character view or model.")
    redesign=replacement_studies(asset)
    if redesign:
        ref=redesign[0]
    refs=[ref,back] if angle=="back" and back else [ref]
    spec=asset["approved"].get("design_spec") or {}
    prompt=(angles(asset)[angle]+" A single natural camera photograph of the exact same individual in reference 1. "
            "Move the viewpoint only. Preserve this person's eye shape, eyelids, brow ridge, nose width and tip, "
            "cheekbones, lower face proportions, lip shape, ear shape and jaw angle. Preserve the original hair, "
            "skin texture, grooming and apparent age. Neutral relaxed expression, closed lips. "
            "Head and shoulders, centered. Include the whole head, space above the hair, beyond the nose, below "
            "the chin and both shoulders. Plain grey background. Large soft daylight source, no beauty filter. "
            "One person in one photograph. "+str(spec.get("outfit",""))[:180]+" "+angles(asset)[angle])
    if angle=="back":
        prompt=(ANGLES[angle]+" Single studio portrait, medium close-up from behind. Reference 1 defines the "
                "hair and proportions. "+("Reference 2 defines the back of the costume. " if back else "")+
                "Keep the entire head and upper shoulders in frame. Soft daylight, plain grey background. "+
                str(spec.get("outfit",""))[:180])
    mode=category(asset)
    facts=str(asset["approved"].get("description",""))[:260]
    if redesign:
        facts=redesign[0].get("study_description","")
    if mode=="portrait":
        appearance=" ".join(str(spec.get(k) or "") for k in ("face","hair","outfit")).strip()
        prompt+=" Published appearance: "+appearance[:420]
        if "成年女性" in facts:
            prompt="An adult woman, female subject. "+prompt
        if attempt and angle!="back":
            prompt=(ANGLES[angle]+" Single close-up of the foreground person from reference 1, as photographed "
                    "during the same minute. Retain exact facial geometry, age, skin texture, light, distinctive "
                    "eyebrows, eyelids, cheek volume, nose, lips and hairstyle. Show the whole "
                    "head and neck. No extra people, scenery, lettering or objects. "+appearance[:420]+" "+
                    ("Adult woman. " if "成年女性" in facts else "")+ANGLES[angle])
    if mode=="location":
        prompt=(LOCATION[angle]+" Photograph the exact same set from the new camera position. "
                "Preserve its geometry, materials, fixed objects, spacing, doors and paths, original weather, "
                "time of day, lighting direction and colors. No people, vehicles, new signs, added objects "
                "or layout changes. One cinematic still. "+facts)
    elif mode=="shadow":
        prompt=(SHADOW[angle]+" Only a flat silhouette projected onto textured masonry. Keep the exact outline "
                "and scale of the reference. The wall texture and rain pass through the shadow. No visible "
                "animal, no added body, no eyes, no fur, no details inside the outline. "+facts)
    elif mode in ("animal","silhouette","figure"):
        direction={"front":"Seen directly from the front.","right_profile":"In profile facing screen right.",
            "left_profile":"In profile facing screen left.","back":"Seen directly from behind.",
            "high_angle":"Viewed from above, looking down.","low_angle":"Viewed from floor level looking up.",
            "three_quarter":"Seen at a three-quarter angle."}[angle]
        if mode=="figure":
            prompt=(direction+" A single full-length photograph of the same person. Preserve the face, hair, "
                    "build, proportions, costume and lighting. Keep both feet in frame. "+facts)
        elif mode=="animal":
            body=animal_body(asset,ref)
            if body and len(refs)==1:
                refs.append(body)
            prompt=(direction+" One animal. Match the head, muzzle and ears to reference 1. "+
                    ("Reference 2 shows the same animal. Match its coat pattern, build and tail. " if len(refs)>1 else "")+
                    "Full body, paws and tail visible. "
                    "Natural stance. Keep species, shoulder height, muzzle, ear shape, fur markings and collar. "
                    "No people or additional animals. "+facts+" "+str(spec.get("body",""))+" "+str(spec.get("outfit",""))+" "+direction)
        else:
            prompt=(direction+" Preserve the exact anonymous silhouette and proportions of the figure in this "
                    "dark room. Keep hair outline, clothing, pose and warm rim light. Entire figure visible, "
                    "face and hands in deep shadow with absolutely no visible facial details. "+direction)
    seed=int(contracts.digest(["identity-study",angle,attempt,[r["sha256"] for r in refs]])[:12],16)
    w,h=size(asset)
    g=still_models.graph(model,dict(width=w,height=h,prompt=prompt,seed=seed,image_ingredients=refs))
    if model=="flux2":
        g["sampler"]["inputs"]["sampler_name"]="euler"
        g["scale_0"]["inputs"].update(megapixels=.65,upscale_method="lanczos",resolution_steps=16)
    return g


BODY=("front","three_quarter","left_profile","right_profile","back")
LOOKS={
    "body":"Bright neutral casting photo of the person standing, from hair to both shoes. Plain grey studio. "
           "Keep the original body proportions and everyday outfit. Leave air above the head and below the feet.",
    "wrap":"A white opaque silk wrap shirt dress with an open collar, folded sleeves, and a narrow tie at the waist. "
           "A gentle turn in the shoulders, one hand on the back of a chair. Keep the original body proportions.",
    "glasses":"Keep the same haircut and clothes. Add thin dark rectangular eyeglasses with clear lenses.",
    "qipao":"A fitted sleeveless red silk qipao with a high mandarin collar, gold dragon embroidery and frog buttons. "
            "A subtle contrapposto stance with one knee relaxed. Keep the original proportions.",
    "hair":"Keep precisely the same hair length and color. Gather the hair into one low twist at the nape, "
           "with natural loose strands around the temples. Retain the everyday outfit.",
    "silhouette":"Anonymous dance silhouette, a completely dark figure edged by faint warm light from an open "
                 "door behind the dancer. Dark room, naturally dark hands and face. Hide all facial details. "
                 "Keep the same proportions and long hair. A long opaque dress, one arm lifted in a dance pose.",
    "latin":"An elegant deep burgundy Latin ballroom dress with layered fringe, an asymmetric knee-length skirt "
            "and matching dance heels. Opaque lined fabric. Poised on a ballroom floor, with arms held in a dance frame.",
    "nightgown":"Floor-length satin nightgown with thin straps, seen in dim doorway light."
}
CAMERAS={"front":"Face the viewer squarely.","back":"Seen directly from behind, no face visible.",
         "right_profile":"Exact side view, facing screen right.","left_profile":"Exact side view, facing screen left.",
         "three_quarter":"Three-quarter view facing left.","high_angle":"Viewed from above at 35 degrees.",
         "low_angle":"Viewed from below at 25 degrees."}


GESTURES={
    "front":"Chin tipped up slightly. One fingertip pauses just below the lower lip, elbow low.",
    "right_profile":"Head tipped back. One fingertip traces the underside of her jaw, wrist relaxed.",
    "left_profile":"Her fingertips slide down the side of her throat, chin lifted, the elbow away from her body.",
    "three_quarter":"She turns away but glances back over her shoulder, one hand brushing the nape of her neck.",
    "high_angle":"Head bowed to one side, her fingers brushing hair behind her ear.",
    "low_angle":"A slow backward arch, chin raised, one hand resting lightly on the collarbone.",
    "back":"Both hands gather her hair up off her neck as she turns, elbows at different heights."
}


def look_graph(asset,angle,model,attempt,look):
    if category(asset)!="portrait" or look not in LOOKS or angle not in CAMERAS or model not in ("flux2","flux3"):
        raise ValueError("Choose a published portrait, camera angle and supported look.")
    ref=sources(asset)[0]
    spec=asset["approved"].get("design_spec") or {}
    text=CAMERAS[angle]+" One photograph of the same adult performer as reference 1. "+LOOKS[look]+" "
    if look!="silhouette":
        text+=("Keep the exact identity, face shape, apparent age, eye shape, nose, jaw, mouth, hair color, hair "
               "length and facial details of the person in the reference. Natural proportions. "+
               str(spec.get("face") or "")[:180]+" ")
    if look=="body":
        facts=str(asset["approved"].get("description") or "")[:180]
        if "成年女性" in facts:
            text="The same adult woman in every view. "+text
        text+=" "+facts+" "+str(spec.get("hair") or "")[:120]+" "+str(spec.get("outfit") or "")[:240]+" "+str(spec.get("body") or "")[:160]+" "
    if look in ("hair","glasses"):
        text+="Head and shoulders in soft daylight, whole head in frame. "+str(spec.get("outfit") or "")[:180]
    else:
        text+="Full length, entire figure from head to toe, both feet visible. "
    if look in ("silhouette","nightgown"):
        text=("A single intimate live-action film still. "+CAMERAS[angle]+" "+GESTURES[angle]+
              " A slow private dance caught in a charged pause, shoulders turned against the hips, weight "
              "settling into one hip. Same adult woman as the portrait, same hair length, loose strands, "
              "slender build and delicate round glasses in silhouette. A floor-length pearl silk satin nightgown with narrow spaghetti straps, a softly draped "
              "neckline and a long loose bias-cut hem flowing around bare feet. Fully lined opaque fabric. "
              "No sleeves, jacket, belt or wrap. "
              "A small warm spill of light through a half-open door behind her grazes the contours of her "
              "jaw, hand, neck and dress in a nearly black room. Deep black silhouette, face and hands stay "
              "unlit. Suggest longing through stillness and negative space. Cinematic grain, no audience, "
              "no spotlight. "+GESTURES[angle])
        if look=="nightgown":
            text=("Full-length portrait, the complete long silk nightgown from shoulder straps to its hem "
                  "brushing the floor. "+text+" Light the folds of the satin softly from the side. "
                  "Keep the face in deep shadow. Include both feet and the entire train.")
        else:
            text+=" Frame from hips to just above the head."
    text+=" One adult, no text or inset. "+CAMERAS[angle]
    seed=int(contracts.digest(["study-look",ref["sha256"],look,angle,attempt])[:12],16)
    w,h=study_size(asset,look)
    refs=[ref]
    if look=="body":
        role="full_body_back" if angle=="back" else "full_body_front"
        body=next((v for v in asset["approved"]["images"] if v.get("role")==role),None)
        if body:
            refs.append(body)
            text+=" Reference 1 defines facial identity. Reference 2 defines build, height, clothes and shoes."
    g=still_models.graph(model,dict(prompt=text,seed=seed,width=w,height=h,image_ingredients=refs))
    if model=="flux2":
        g["sampler"]["inputs"]["sampler_name"]="euler"
        g["scale_0"]["inputs"].update(megapixels=.65,upscale_method="lanczos",resolution_steps=16)
    return g


def study_size(asset,look):
    return (736,1120) if look and look not in ("hair","glasses") else size(asset)


def generate(studio,job,asset,model,attempt=0,progress=None,*,only=None,direction="",look=""):
    from . import director
    ref,back=sources(asset)
    media.verify(ref)
    if category(asset)=="animal" and (body:=animal_body(asset,ref)):
        media.verify(body)
    replacements=replacement_studies(asset)
    if replacements:
        media.verify(replacements[0])
    if back:
        media.verify(back)
    engine=studio.engine
    root=studio.project_root(job["project_id"])
    cache=portrait_views.directory(root,ref)/"training-views"
    cache.mkdir(exist_ok=True,parents=True)
    items=[]
    for angle in (BODY if look=='body' else angles(asset)):
        if only and angle not in only:
            continue
        workflow=look_graph(asset,angle,model,attempt,look) if look else graph(asset,angle,model,attempt)
        if direction:
            workflow["caption"]["inputs"]["text"]+=" "+direction
        key=contracts.digest(workflow)
        path=cache/(key+".json")
        if path.exists():
            item=json.loads(path.read_bytes())
            if (item["source"],item["workflow"],item["angle"],item.get("look",""))!=(ref["sha256"],key,angle,look):
                raise ValueError("Character study source changed.")
            media.verify(item)
        else:
            if progress:
                progress(angle)
            node=director.child(job,"character-study-"+key,"asset_image",asset["id"])
            directory=engine.directory(node)
            atomic_write_json(directory/"graph.json",workflow)
            engine.session.release()
            outputs=engine.client.graph(node["id"],workflow,directory)
            files=outputs_of(outputs,("images",))
            if len(files)!=1:
                raise ValueError("Expected one character view.")
            target=directory/"study.png"
            engine.client.download(files[0],target)
            with Image.open(target) as image:
                if image.size!=study_size(asset,look):
                    raise ValueError("Unexpected character study size.")
                image.verify()
            item=studio._managed(job["project_id"],dict(path=str(target)),"image")
            item.update(role=(look or category(asset))+"_"+angle,look=look,angle=angle,model=model,source=ref["sha256"],
                        workflow=key,attempt=attempt,reviewed=False)
            atomic_write_json(path,item)
        if replacements:
            source=replacements[0]
            item=dict(item,alternate_design=True,study_description=source.get("study_description",""),look=source["look"])
        items.append(item)
    return items

def eligible(asset):
    try:
        sources(asset)
    except ValueError:
        return False
    return True


def shared_performer(project,key):
    body=project.get("performance_roles",{}).get(key,{}).get("body")
    cast=project["assets"]
    if (body and body!=key and cast.get(key,{}).get("kind")=="character"
            and cast.get(body,{}).get("kind")=="character" and cast[body].get("approved")
            and body not in project.get("performance_roles",{})):
        return body


def inputs(project,target):
    assets=project["assets"]
    return {k:a["approved"] for k,a in assets.items() if (not target or k==target) and not shared_performer(project,k) and eligible(a)}


def current(asset,item):
    if not item.get("workflow") or not item.get("angle"):
        return True
    if not eligible(asset):
        return False
    return (item.get("source")==sources(asset)[0]["sha256"]
            and item.get("study_version")==asset["approved"]["version"])


def replacement_studies(asset):
    return [v for v in asset.get("training_images",[]) if v.get("alternate_design") and current(asset,v)]


def add_views(asset,views):
    """Stage separate unselected images, without publishing or changing the master."""
    from . import profile_casting
    master=sources(asset)[0]
    names={v.get("angle") for v in views}
    if not views or len(names)!=len(views) or not all(names):
        raise ValueError("Choose distinct views.")
    if names!=set(angles(asset)):
        looks={v.get("look") for v in views}
        if len(looks)!=1 or not (looks=={"mastiff"} and category(asset)=="shadow" or
                                 looks<=set(LOOKS) and category(asset)=="portrait"):
            raise ValueError("Incomplete reference set.")
    rows=list(asset.get("training_images",[]))
    known={r["sha256"] for r in [*asset["approved"]["images"],*rows] if current(asset,r)}
    for item in views:
        if item["source"]!=master["sha256"]:
            raise ValueError("The reference belongs to a different master.")
        path=Path(media.verify(item))
        if path.parent.name=="media" and item["sha256"] in profile_casting.withdrawn(path.parent.parent,master):
            raise ValueError("A withdrawn view cannot enter the training tray.")
        if item["sha256"] in known:
            continue
        known.add(item["sha256"])
        row=dict(item,reviewed=False,study_version=asset["approved"]["version"])
        if row.get("look") in ("nightgown","silhouette") or row.get("lighting_only"):
            row["excluded"]=row.get("excluded") or "Lighting study only. Review the bright identity source separately."
        rows.append(row)
    asset["training_images"]=rows


def run(studio,job):
    project=job["payload"]["snapshot"]
    target=job["payload"]["target"]
    options=job["payload"]["options"]
    directory=studio.engine.directory(job)
    checkpoint=directory/"reference_sets.json"
    result=json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
    for actor in inputs(project,target):
        if actor in result:
            continue
        asset=project["assets"][actor]
        look=options.get("look","")
        if look=="body" and category(asset)!="portrait":
            continue
        earlier=[v for v in asset.get("training_images",[]) if v.get("angle") and current(asset,v) and v.get("look","")==look]
        if not look and replacement_studies(asset):
            earlier=replacement_studies(asset)
        wanted=set(BODY if look=="body" else angles(asset))
        if not target and ({v["angle"] for v in earlier}>=wanted or replacement_studies(asset)):
            continue
        attempt=max((v.get("attempt",0) for v in earlier),default=-1)+1
        def progress(angle):
            atomic_write_json(directory/"planning_progress.json",
                              dict(stage=asset["name"]+" · "+angle.replace("_"," "),completed_sets=len(result)))
        result[actor]=generate(studio,job,asset,options["study_model"],attempt,progress,look=look)
        atomic_write_json(checkpoint,result)
    return result
