"""Optional second image pass. Never edit an approved or inherited frame."""
import json

from . import face_visibility, media, opening_review, shot_conditioning, workflows
from .atomic_write import atomic_write_json
from .comfy import outputs_of

MODEL="qwen-image-edit-2511-Q5_K_M.gguf"
ENCODER="qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE="qwen_image_vae.safetensors"


def installed(client):
    for node,field,name in (("UnetLoaderGGUF","unet_name",MODEL),("CLIPLoader","clip_name",ENCODER),
                            ("VAELoader","vae_name",VAE)):
        data=client.request("/object_info/"+node,timeout=8)
        if node not in data or name not in data[node]["input"]["required"][field][0]:
            return False
        if node=="CLIPLoader" and "qwen_image" not in data[node]["input"]["required"]["type"][0]:
            return False
    for node in ("TextEncodeQwenImageEditPlus","FluxKontextMultiReferenceLatentMethod","CFGNorm"):
        if node not in client.request("/object_info/"+node,timeout=8):
            return False
    return True


def schedule(engine,shot,assets,image,seed):
    """Only fresh Director generations can opt in. Missing optional weights leave FLUX intact."""
    if engine.config.get("image",{}).get("qwen_edit",True) is False or not image.get("flux_profile"):
        return
    edit=plan(shot,assets,image["render_prompt"],seed)
    if not edit:
        return
    try:
        if installed(engine.client):
            if image["flux_profile"].get("texture_pass"):
                edit["texture_pass"]=True
            image["pending_edit"]=edit
        else:
            image["edit_notice"]="Optional Qwen models or nodes are missing. Reviewing the original FLUX still."
    except (OSError,KeyError,ValueError,TypeError,IndexError):
        image["edit_notice"]="Could not verify Qwen components. Reviewing the original FLUX still."


def finish(studio,job,image):
    """Keep the FLUX prompt, Bible conditioning and source digest for comparison."""
    if image["pending_edit"].get("texture_pass"):
        edit=dict(image["pending_edit"])
        edit.pop("texture_pass")
        try:
            output=render(studio.engine,job,image)
            layer=studio._managed(job["project_id"],output,"image")
        except ValueError as error:
            layer={"edit_notice":"FLUX 2 texture pass unavailable. "+str(error)[:180]}
        return {**image,**layer,"pending_edit":edit}
    try:
        output=render(studio.engine,job,image)
        edited=studio._managed(job["project_id"],output,"image")
    except ValueError as error:
        # A failed optional graph must never count as either a pass or a quality rejection.
        edited={"edit_notice":"Qwen edit unavailable. Reviewing original FLUX still. "+str(error)[:240]}
    return {**{k:v for k,v in image.items() if k!="pending_edit"},**edited}


def compare_source(root,take,outcome,review):
    """A rejected edit is not proof that its source failed. Use the same independent checks."""
    image=take["image"]
    edit=image.get("qwen_edit")
    if not edit or outcome["decision"]=="pass" or image["sha256"]==edit["source"]:
        return outcome
    digest=edit["source"]
    source={**image,"sha256":digest,"path":str(root/"media"/(digest+".png")),"name":"candidate.png"}
    source.pop("qwen_edit")
    try:
        media.verify(source)
    except (OSError,ValueError):
        return outcome
    alternative=review({**take,"image":source})
    if alternative["decision"]!="pass":
        return {**outcome,"original_review":alternative}
    source["edit_notice"]="Qwen edit rejected. The original FLUX still passed independent review."
    take["image"]=source
    return {**alternative,"rejected_edit":{"sha256":image["sha256"],"edit":edit,"review":outcome}}


def plan(shot,assets,caption,seed):
    if (shot.get("relation")=="continue" or shot.get("wall_plate") or shot.get("surface_parent")
            or shot_conditioning.empty_cast(shot) or shot_conditioning.rear_view(shot)
            or any(face_visibility.stage(r,False) in face_visibility.CONCEALED
                   for r in shot.get("face_policy",{}).values())):
        return None
    people=[k for k in shot_conditioning.required_people(shot,assets) if k in shot["incoming"]["cast"]]
    if not people:
        return None
    refs=[]
    prompt=("Edit image 1 in place as a single movie still. Preserve the crop, location, lighting, costume, "
            "camera angle, cast count, individual heights and staging. Keep each actor in the same position. "
            "Restore natural facial geometry, matching skin texture and lighting through the cheeks, ears and "
            "neck. Keep each visible pupil and eyelid distinct through any glasses, focused on the intended "
            "target. Correct implausible wrists, fingers and hand size relative to their own forearm at the "
            "same depth. Preserve intentional occlusion. Do not add people, writing or props. ")
    for key in people:
        asset=assets[key]
        ref=opening_review._portrait(asset)
        if not ref or any(x["sha256"]==ref["sha256"] for x in refs):
            continue
        refs.append(ref)
        prompt+=f"Image {len(refs)+1} supplies only {asset['name']}'s facial identity and age. "
        if len(refs)==2:
            break
    if shot.get("precontact"):
        prompt+="Only the giver supports the object. Keep the receiver's fingers visibly separated. "
        prompt+=" ".join(shot.get("exchange_direction",[]))+" "
    return dict(prompt=prompt+"Intended opening of image 1. "+caption,portraits=refs,seed=seed)


def graph(source,edit):
    return build_graph([media.verify(item) for item in [source,*edit["portraits"]]],
                       edit["prompt"],edit["seed"])


def build_graph(paths,prompt,seed,size=None):
    """For a new composition start with an empty latent. Edits retain the source canvas."""
    result,add=workflows.graph_builder()
    model=add("model","UnetLoaderGGUF",unet_name=MODEL)
    shifted=add("shift","ModelSamplingAuraFlow",model=model,shift=3.1)
    norm=add("norm","CFGNorm",model=shifted,strength=1.0)
    clip=add("encoder","CLIPLoader",clip_name=ENCODER,type="qwen_image",device="default")
    vae=add("vae","VAELoader",vae_name=VAE)
    images={f"image{i}":workflows.load_image(add,f"image{i}",path)
            for i,path in enumerate(paths[:3],1)}
    # The multimodal encoder takes three pictures. Supply additional set / prop
    # references to the diffusion model in the same order on both CFG branches.
    extra=[]
    for i,path in enumerate(paths[3:],4):
        image=workflows.load_image(add,f"image{i}",path)
        pixels=add(f"scale{i}","ImageScaleToTotalPixels",image=image,
                   upscale_method="area",megapixels=0.5,resolution_steps=16)
        extra.append(add(f"ref{i}","VAEEncode",pixels=pixels,vae=vae))
    def condition(key,prompt):
        text=add(key,"TextEncodeQwenImageEditPlus",clip=clip,vae=vae,prompt=prompt,**images)
        for i,ref in enumerate(extra,4):
            text=add(f"{key}_{i}","ReferenceLatent",conditioning=text,latent=ref)
        return add(key+"_refs","FluxKontextMultiReferenceLatentMethod",conditioning=text,
                   reference_latents_method="index_timestep_zero")
    latent=(add("latent","EmptySD3LatentImage",width=size[0],height=size[1],batch_size=1)
            if size else add("latent","VAEEncode",pixels=images["image1"],vae=vae))
    samples=add("sample","KSampler",model=norm,positive=condition("positive",prompt),
                negative=condition("negative",""),latent_image=latent,seed=seed,
                steps=40,cfg=3.0,sampler_name="euler",scheduler="simple",denoise=1.0)
    pixels=add("decode","VAEDecode",samples=samples,vae=vae)
    add("result","PreviewImage",images=pixels)
    return result


def render(engine,job,source):
    """Resume the same edit by persisted prompt ID, independently of the FLUX graph."""
    directory=engine.directory(job)
    path=directory/"graph.json"
    edit=source["pending_edit"]
    from PIL import Image
    texture=edit.get("texture_pass")
    label="FLUX 2 texture pass" if texture else "Qwen edit"
    if texture:
        from . import still_models
        with Image.open(media.verify(source)) as original:
            workflow=still_models.texture_graph(source["path"],edit["seed"],*original.size)
    else:
        workflow=graph(source,edit)
    if path.exists():
        if json.loads(path.read_bytes())!=workflow:
            raise ValueError(label+" inputs changed since submission.")
    else:
        atomic_write_json(path,workflow)
    engine.session.release()
    target=directory/"edited.png"
    if not target.exists():
        outputs=engine.client.graph(job["id"],workflow,directory)
        images=outputs_of(outputs,("images",))
        if not images:
            raise ValueError(label+" returned no edited still.")
        engine.client.download(images[0],target)
    with Image.open(source["path"]) as original, Image.open(target) as candidate:
        if candidate.size!=original.size:
            raise ValueError(label+" changed the frame dimensions.")
        candidate.verify()
    if texture:
        return dict(path=str(target),flux2_touch=dict(source=source["sha256"],model=still_models.FLUX2,
                    prompt=workflow["caption"]["inputs"]["text"],graph_path=str(path)))
    return dict(path=str(target),qwen_edit=dict(model=MODEL,prompt=edit["prompt"],source=source["sha256"],
                references=[r["sha256"] for r in edit["portraits"]],graph_path=str(path)))
