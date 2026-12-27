"""SDXL retries use the last reviewed composition and separate portrait regions."""
import re
from . import media, workflows

CHECKPOINT="Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
ASIAN_REALISM={tag:"asianRealismByStable_"+tag+"FP16.safetensors" for tag in ("v10","v20")}
ADAPTER="ip-adapter-plus-face_sdxl_vit-h.safetensors"
VISION="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"


def available(client,portraits,checkpoint=CHECKPOINT):
    def required(node):
        return client.request("/object_info/"+node,timeout=5)[node]["input"]["required"]
    try:
        if checkpoint not in required("CheckpointLoaderSimple")["ckpt_name"][0]:
            return False
        return not portraits or (ADAPTER in required("IPAdapterModelLoader")["ipadapter_file"][0]
                and VISION in required("CLIPVisionLoader")["clip_name"][0]
                and bool(required("IPAdapterAdvanced")) and bool(required("FeatherMask"))
                and bool(required("MaskComposite")))
    except (OSError,KeyError,IndexError,TypeError,ValueError):
        return False


def environment(assets):
    """An unoccupied set can start from a single location view without a portrait adapter."""
    if not assets or len(assets)!=1:
        return None
    place=next(iter(assets.values()))
    if place.get("kind")!="location":
        return None
    return dict(location=True,portraits=[])


def setup(state,shot,assets):
    """Use the last review's left-to-right order, never guess from cast list order."""
    source=state.get("takes",{}).get(shot["id"],{}).get("rejected") or {}
    manifest=source.get("conditioning") or {}
    refs=manifest.get("references",[])
    if (not refs or manifest.get("shot_id")!=shot["id"] or not source.get("sha256")
            or not source.get("path") or not assets
            or manifest.get("asset_versions")!={k:v.get("version") for k,v in assets.items()}):
        return None
    review=next((r for r in reversed(state.get("reviews",[])) if r.get("id")==shot["id"]
                 and r.get("stage")=="image"),{})
    if (review.get("sha256")!=source["sha256"] or review.get("decision")!="repair"
            or review.get("withdrawn") or review.get("superseded_by_split")
            or review.get("superseded_by_direction") or review.get("checks",{}).get("cast")=="fail"):
        return None
    cast=manifest.get("visible_cast",[])
    slots={}
    for actor in cast:
        finding=review.get("findings",{}).get("opening_face_"+actor)
        if not finding:
            return None
        match=re.search(r" Position (\d+)\.$",finding)
        slot=int(match[1]) if match else 1
        if (len(cast)>1 and not match) or slot in slots or not 1<=slot<=len(cast):
            return None
        ids={r["sha256"] for r in assets.get(actor,{}).get("images",[]) if r.get("sha256")}
        index=next((i for i,r in enumerate(refs) if r.get("sha256") in ids
                    and r.get("role") in ("identity_photo","face_closeup")),None)
        if index is None:
            return None
        slots[slot]=index
    try:
        media.verify(source)
    except (OSError,ValueError):
        return None
    return dict(source={k:source[k] for k in ("path","sha256")},
                references=[r["sha256"] for r in refs],portraits=[slots[k] for k in sorted(slots)])


def graph(request,plan):
    g,add=workflows.graph_builder()
    width,height=request["width"],request["height"]
    model=add("model","CheckpointLoaderSimple",ckpt_name=CHECKPOINT)
    clip,vae=["model",1],["model",2]
    path=request["image_ingredients"][0]["path"] if plan.get("location") else media.verify(plan["source"])
    source=workflows.load_image(add,"source",path)
    canvas=add("canvas","ImageScale",image=source,upscale_method="lanczos",width=width,height=height,crop="center")
    latent=add("latent","VAEEncode",pixels=canvas,vae=vae)
    count=len(plan["portraits"])
    if count:
        adapter=add("adapter","IPAdapterModelLoader",ipadapter_file=ADAPTER)
        vision=add("vision","CLIPVisionLoader",clip_name=VISION)
        blank=add("blank","SolidMask",width=width,height=height,value=0.)
        for i,index in enumerate(plan["portraits"]):
            portrait=workflows.load_image(add,f"ref_{i}",request["image_ingredients"][index]["path"])
            x=width*i//count
            w=width*(i+1)//count-x
            area=add(f"band_{i}","SolidMask",width=w,height=height,value=1.)
            soft=add(f"soft_{i}","FeatherMask",mask=area,left=24 if i else 0,
                     right=24 if i<count-1 else 0,top=0,bottom=0)
            mask=add(f"mask_{i}","MaskComposite",destination=blank,source=soft,x=x,y=0,operation="add")
            model=add(f"face_{i}","IPAdapterAdvanced",model=model,ipadapter=adapter,image=portrait,
                      clip_vision=vision,attn_mask=mask,weight=.82,weight_type="linear",combine_embeds="concat",
                      start_at=0.,end_at=.95,embeds_scaling="V only")
    pos=add("caption","CLIPTextEncode",clip=clip,text=request["prompt"])
    neg=add("negative","CLIPTextEncode",clip=clip,text="duplicate people, distorted eyes, fused fingers, extra limbs, letterboxing")
    samples=add("sample","KSampler",model=model,positive=pos,negative=neg,latent_image=latent,
                seed=request["seed"],steps=28,cfg=5.5,sampler_name="dpmpp_2m",scheduler="karras",denoise=.48)
    add("result","PreviewImage",images=add("decode","VAEDecode",samples=samples,vae=vae))
    return g
