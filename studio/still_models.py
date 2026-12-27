"""Alternative opening stills for the Director's automatic FLUX 3 profile."""
import re

from . import qwen_edit, repair_memory, workflows, sdxl, flux3

FLUX2="flux-2-klein-4b-fp8.safetensors"
ZIMAGE="z_image_turbo_bf16.safetensors"
KREA="Krea2Realism_V1_INT8_ConvRot.safetensors"
KREA_ENCODER="qwen3vl_4b_fp8_scaled.safetensors"
KREA_VAE="qwen_image_vae.safetensors"
ENCODER="qwen_3_4b.safetensors"
VAE="flux2-vae.safetensors"
NAMES={"flux2":"FLUX 2 Klein", "qwen":"Qwen Image Edit · new composition",
       "zimage":"Z-Image Turbo layout + FLUX 2 Klein", "krea2":"Krea 2 Realism"}
DEFECTS={"face_match","face_distortion","facial_naturalness","identity","identity_drift",
         "anatomy","proportions","build_match","hand_and_limb_integrity","opening_hand_scale",
         "opening_grip","opening_contact","relative_height","performer_match","animal_match",
         "physical_evidence","face_visibility","scripted_visibility","cast","screen_layout"}


def installed(client,key):
    """Probe only the requested local bundle. A missing optional node skips that route."""
    def required(node):
        return client.request("/object_info/"+node,timeout=5)[node]["input"]["required"]
    try:
        if key=="qwen":
            return (qwen_edit.installed(client) and bool(required("EmptySD3LatentImage"))
                    and bool(required("ModelSamplingAuraFlow")) and bool(required("KSampler")))
        models=required("UNETLoader")["unet_name"][0]
        clip=required("CLIPLoader")
        vaes=required("VAELoader")["vae_name"][0]
        if key=="flux3":
            return (flux3.FILES["unet_name"] in models and flux3.FILES["clip_name"] in clip["clip_name"][0]
                    and "flux3" in clip["type"][0] and VAE in vaes and bool(required("BasicScheduler")))
        if not (FLUX2 in models and ENCODER in clip["clip_name"][0]
                and "flux2" in clip["type"][0] and VAE in vaes and required("Flux2Scheduler")):
            return False
        if key=="krea2":
            sampler=required("KSampler")
            return (KREA in models and KREA_ENCODER in clip["clip_name"][0] and "krea2" in clip["type"][0]
                    and KREA_VAE in vaes and bool(required("EmptyLatentImage"))
                    and "euler" in sampler["sampler_name"][0] and "simple" in sampler["scheduler"][0])
        return key=="flux2" or (ZIMAGE in models and "lumina2" in clip["type"][0]
                and "ae.safetensors" in vaes and bool(required("EmptySD3LatentImage"))
                and bool(required("ModelSamplingAuraFlow"))
                and "res_multistep" in required("KSampler")["sampler_name"][0])
    except (OSError,KeyError,IndexError,TypeError,ValueError):
        return False


def visual_style(direction):
    """Use written art direction only. Never infer an actor's background from a face."""
    text=str(direction).lower()
    if re.search(r"\b(anime|manga|cel[- ]shaded)\b|日漫|动漫|動漫|二次元|赛璐璐",text):
        return "anime"
    if re.search(r"\b(fantasy|sword and sorcery|high magic)\b|奇幻|魔幻|玄幻|仙侠|仙俠",text):
        return "fantasy"
    if re.search(r"\b(asian|chinese|korean|japanese|taiwanese)\b|华语|華語|中国|中國|亚洲|亞洲|日剧|韩剧|韓劇",text):
        return "asian_live_action"
    if re.search(r"realism|realistic|live[- ]action|photograph|cinematic|真人|实景|實景|写实|寫實|胶片|膠片",text):
        return "realism"
    return "default"


def base_profile(engine,state,shot,assets):
    config=engine.config.get("image",{})
    if (config.get("unet_name")==FLUX2 and not state.get("models",{}).get("image")
            and not config.get("use_custom_loras") and config.get("auto_still_models",True)):
        return dict(id="flux2",category=flux3.category(shot,assets))
    return flux3.choose(engine,state,shot,assets)


def preference(config,state,shot,style,kind):
    """Rank other shots of this kind within this cut. Require replicated passes."""
    configured=config.get("style_models") or {}
    first=configured.get(style) if isinstance(configured,dict) else None
    if isinstance(first,dict):
        first=first.get(kind,first.get("default"))
    if first in ("flux3","sdxl",*NAMES):
        return first,"configured"
    scores={}
    seen=set()
    for row in reversed(state.get("reviews",[])):
        profile=row.get("still_profile") or row.get("flux_profile") or {}
        digest=row.get("sha256")
        if (row.get("stage")!="image" or row.get("id")==shot["id"] or not digest or digest in seen
                or row.get("superseded_by_direction") or row.get("superseded_by_split")
                or row.get("decision") not in ("pass","repair") or profile.get("category")!=kind
                or profile.get("style",style)!=style):
            continue
        seen.add(digest)
        key=profile["id"] if row.get("still_profile") else "flux3"
        data=scores.setdefault(key,[])
        if len(data)<20:
            data.append(int(row["decision"]=="pass" and not row.get("withdrawn")))
    def rate(key):
        data=scores.get(key,[])
        return (sum(data)+1)/(len(data)+2)
    default="flux2" if config.get("unet_name")==FLUX2 else "flux3"
    options=[default]+[k for k in ("flux3",*NAMES) if k!=default and sum(scores.get(k,[]))>=2]
    first=max(options,key=rate)
    if not scores:
        if kind=="environment" and style in ("realism","fantasy","asian_live_action"):
            return "sdxl","location preference"
        if style in ("anime","realism"):
            return "flux2","animation preference" if style=="anime" else "photographic preference"
    return first,"review history" if first!=default else "default"


def choose(engine,state,shot,direction="",base=None,assets=None):
    """Called only for automatic starting images with no pinned model or LoRA."""
    config=engine.config["image"]
    if (config.get("auto_still_models",True) is False or shot.get("relation")=="continue"
            or shot.get("wall_plate") or shot.get("surface_parent")):
        return None
    strikes=[]
    seen=set()
    tried=[]
    for row in repair_memory.failures(state,shot["id"],"image"):
        digest=(row.get("qwen_edit") or {}).get("source") or row.get("sha256")
        if (not digest or digest in seen or row.get("stage")!="image"
                or row.get("withdrawn") or row.get("decision")!="repair"):
            continue
        seen.add(digest)
        key=(row.get("still_profile") or {}).get("id")
        tried.append(key or ("flux2" if config.get("unet_name")==FLUX2 and not row.get("flux_profile") else "flux3"))
        # Count the source and its optional edit as one render. An edit alone
        # should not disqualify a renderer whose source failed for another reason.
        checks=(row.get("original_review") or row).get("checks",{})
        faults=[k for k,v in checks.items() if v=="fail" and
                (k in DEFECTS or k.startswith(("opening_face_","opening_eyes_","opening_gaze_","build_match_")))]
        if faults:
            strikes.append(faults)
    style=visual_style(direction)
    kind=(base or {}).get("category","")
    first,reason=preference(config,state,shot,style,kind)
    if base is not None:
        base.update(style=style,selection=reason)
    take=state.get("takes",{}).get(shot["id"],{})
    recovery=take.get("model_recovery") or (take.get("hold") or {}).get("family")=="image"
    switch=len(strikes)>=2 or recovery
    if not switch:
        options=[first]
    else:
        photo=["krea2"] if style in ("realism","asian_live_action") else []
        options=list(dict.fromkeys([first,"flux3","flux2",*photo,"zimage","qwen"]))
        if base is not None:
            base["selection"]="repeated defects"
    if config.get("qwen_edit",True) is False:
        options=[key for key in options if key!="qwen"]
    # Try a light texture pass once on a near-match before replacing the composition.
    # A fresh FLUX 3 source still goes through the normal pre-contact checks.
    prior=repair_memory.failures(state,shot["id"],"image")
    if (switch and base and base.get("id") in flux3.PROFILES and not recovery
            and config.get("flux2_touch",True) and config.get("qwen_edit",True)
            and prior and prior[-1].get("qwen_edit") and prior[-1].get("checks",{}).get("cast")=="pass"
            and prior[-1].get("checks",{}).get("anatomy")=="pass"
            and not any((r.get("flux_profile") or {}).get("texture_pass") for r in prior)
            and installed(engine.client,"flux2")):
        base.update(texture_pass=True,selection="FLUX 3 → FLUX 2 texture → Qwen edit")
        return None
    if (switch or first=="sdxl") and "sdxl" not in tried and (style!="anime" or first=="sdxl"):
        plan=sdxl.setup(state,shot,assets)
        if not plan and first=="sdxl" and kind=="environment" and not shot.get("composition_reference"):
            plan=sdxl.environment(assets)
        if plan and sdxl.available(engine.client,plan["portraits"]):
            return dict(id="sdxl",name="Juggernaut XL v9"+(" + IPAdapter Face" if plan["portraits"] else ""),
                        style=style,category=kind,rejections=len(strikes),selection="reviewed composition" if plan.get("source") else reason,
                        faults=sorted({f for group in strikes[-2:] for f in group}),tried=tried,sdxl=plan)
    for key in sorted(options,key=tried.count):
        if key=="krea2" and not (config.get("krea2_realism") or reason=="configured" and first==key):
            continue
        if key=="sdxl":
            continue
        if key=="flux3":
            if config.get("unet_name")!=FLUX2:
                return None
        if installed(engine.client,key):
            return dict(id=key,name=NAMES.get(key,"FLUX 3 Klein"),rejections=len(strikes),style=style,category=kind,
                        selection="held image retry" if recovery else "repeated defects" if switch else reason,
                        faults=sorted({f for group in strikes[-2:] for f in group}),tried=tried)
    if base is not None:
        base["selection"]="preferred model unavailable"
    return None


def reopen(state,shot,profile):
    """Allow one bounded recovery round on older image holds when a new renderer is available."""
    take=state["takes"].get(shot["id"],{})
    if (not profile or profile["id"] in profile["tried"] or take.get("model_recovery")
            or (take.get("hold") or {}).get("family")!="image" or shot.get("relation")!="new_scene"
            or any(take.get(k) for k in ("image","image_pass","video","video_pass","protected_source",
                                         "wall_plate","surface_parent","after_step","authored_start_only"))):
        return False
    last=next((r for r in reversed(state["reviews"]) if r.get("id")==shot["id"]),{})
    if (last.get("stage")!="image" or last.get("decision")!="repair" or not last.get("sha256")
            or last["sha256"]!=(take.get("rejected") or {}).get("sha256")
            or last.get("superseded_by_split") or last.get("superseded_by_direction") or last.get("withdrawn")):
        return False
    take.update(model_recovery=profile["id"],recovery=True,fresh=True,
                source_revision="-model-retry-"+last["sha256"][:20],
                take_offset=last["attempt"]-3,attempts={**take.get("attempts",{}),"image":0})
    take.pop("hold")
    take.pop("prepared_flux",None)
    return True


def krea_layout(add,prompt,seed,width,height):
    model=add("model","UNETLoader",unet_name=KREA,weight_dtype="default")
    vae=add("vae","VAELoader",vae_name=KREA_VAE)
    positive,negative=workflows.encode(add,prompt,KREA_ENCODER,"krea2")
    latent=add("latent","EmptyLatentImage",width=width,height=height,batch_size=1)
    samples=add("sample","KSampler",model=model,positive=positive,negative=negative,
                latent_image=latent,seed=seed,steps=6,cfg=1.0,sampler_name="euler",
                scheduler="simple",denoise=1.0)
    return add("decode","VAEDecode",samples=samples,vae=vae)


def z_layout(add,prompt,seed,width,height):
    model=add("model","UNETLoader",unet_name=ZIMAGE,weight_dtype="default")
    model=add("shift","ModelSamplingAuraFlow",model=model,shift=3.0)
    vae=add("vae","VAELoader",vae_name="ae.safetensors")
    positive,negative=workflows.encode(add,prompt,ENCODER,"lumina2")
    latent=add("latent","EmptySD3LatentImage",width=width,height=height,batch_size=1)
    samples=add("sample","KSampler",model=model,positive=positive,negative=negative,
                latent_image=latent,seed=seed,steps=9,cfg=1.0,sampler_name="res_multistep",
                scheduler="simple",denoise=1.0)
    return add("decode","VAEDecode",samples=samples,vae=vae)


def texture_graph(source,seed,width,height):
    """Re-encode the existing pixels with the FLUX 2 VAE and use only low noise."""
    prompt=("Keep this exact still. Preserve all faces, skin tones, ages, outlines, hands, garments, "
            "lighting and background. Natural photographic skin texture, fine hair and fabric detail.")
    graph=workflows.image(dict(unet_name=FLUX2,clip_name=ENCODER,vae_name=VAE,
                               prompt=prompt,width=width,height=height,seed=seed))
    graph.pop("empty")
    graph["source"]=dict(class_type="VHS_LoadImagePath",inputs=dict(image=source,custom_width=0,custom_height=0))
    graph["canvas"]=dict(class_type="VAEEncode",inputs=dict(pixels=["source",0],vae=["vae",0]))
    graph["schedule"]=dict(class_type="ManualSigmas",inputs=dict(sigmas="0.24, 0.16, 0.08, 0.0"))
    graph["sampler"]["inputs"]["sampler_name"]="euler"
    graph["sample"]["inputs"]["latent_image"]=["canvas",0]
    return graph


def z_graph(prompt,seed,width,height):
    result,add=workflows.graph_builder()
    add("result","PreviewImage",images=z_layout(add,prompt,seed,width,height))
    return result


def portrait_order(references):
    return sorted(range(len(references)),key=lambda i:references[i].get("role") not in ("identity_photo","face_closeup"))


def qwen_graph(prompt,seed,width,height,references):
    order=portrait_order(references)
    mapping={old+1:new+1 for new,old in enumerate(order)}
    def number(match):
        index=int(match[1])
        return f"Picture {mapping[index]}" if index in mapping else match[0]
    prompt=re.sub(r"\breference\s+(\d+)\b",number,prompt,flags=re.I)
    prompt=("Compose a new single photograph from these pictures. Fill the entire canvas edge to edge, "
            "without black bars or borders. "
            "Preserve the distinct identities, ages and wardrobe. Replace the reference poses and "
            "backgrounds with this scene. "+prompt)
    return qwen_edit.build_graph([references[i]["path"] for i in order],prompt,seed,(width,height))


def graph(key,request):
    prompt,seed=request["prompt"],request["seed"]
    w,h=request["width"],request["height"]
    refs=request["image_ingredients"]
    if key=="qwen":
        return qwen_graph(prompt,seed,w,h,refs)
    if key=="flux3":
        return workflows.image(dict(**flux3.FILES,prompt=prompt,width=w,height=h,seed=seed,image_ingredients=refs))
    if key=="krea2" and not refs:
        result,add=workflows.graph_builder()
        add("result","PreviewImage",images=krea_layout(add,prompt,seed,w,h))
        return result
    if key not in ("flux2","zimage","krea2"):
        raise ValueError("Unknown automatic still model.")
    result=workflows.image(dict(unet_name=FLUX2,clip_name=ENCODER,vae_name=VAE,
                                prompt=prompt,width=w,height=h,seed=seed,image_ingredients=refs))
    if key in ("zimage","krea2"):
        # The layout stage is text-only. Use its composition as one extra reference,
        # retaining every approved portrait and location on the final render.
        def add(key,kind,**inputs):
            if "layout_"+key in result:
                raise ValueError(f"Duplicate layout node {key}")
            result["layout_"+key]=dict(class_type=kind,inputs=inputs)
            return ["layout_"+key,0]
        compose=krea_layout if key=="krea2" else z_layout
        layout=compose(add,re.sub(r"\breference\s+\d+:?\s*","",prompt,flags=re.I),seed,w,h)
        ref=add("reference","VAEEncode",pixels=layout,vae=["vae",0])
        guide=result["guide"]["inputs"]
        for side in ("positive","negative"):
            guide[side]=add("guide_"+side,"ReferenceLatent",conditioning=guide[side],latent=ref)
        result["caption"]["inputs"]["text"]+=(
            f" Reference {len(refs)+1} guides composition only. Preserve the original identities and setting.")
    return result
