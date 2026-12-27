"""Render paired, source-bound Director keyframes without replacing approved media."""
import json
from PIL import Image
from . import contracts, media, still_models, workflows
from .atomic_write import atomic_write_json

OPENING=("Faithfully restore this exact film still. Retain each actor's own face, age, expression, "
         "head angle, gaze and wardrobe. Preserve individual eyelids and natural skin detail, stray "
         "hair, glasses, every finger, object and point of contact. Preserve all positions, camera "
         "angle, perspective, exposure, bokeh and framing. Crisp fine photographic detail.")
EXIT=("Faithfully restore the same camera view. Keep the exact timber post boundaries, iron ring "
      "and every linked chain segment fixed in place. Weathered vertical wood grain, fine natural "
      "patina and pitted iron. Preserve the shallow focus and soft out-of-focus sunlit village "
      "behind the post, the same shadows, perspective, lighting and crop. Empty lane.")


def pair_graph(sources):
    graph={}
    for side,prompt,schedule in (("opening",OPENING,"0.20, 0.13, 0.07, 0.0"),
                                 ("gatepost",EXIT,"0.31, 0.22, 0.14, 0.07, 0.0")):
        source=sources[side]
        path=media.verify(source)
        with Image.open(path) as im:
            if im.width*9!=im.height*16:
                raise ValueError("Reference needs the same 16:9 framing as the shot.")
        w,h=workflows.SHOT_STILL_SIZE
        part=still_models.texture_graph(path,int(source["sha256"][:12],16),w,h)
        part["caption"]["inputs"]["text"]=prompt
        part["schedule"]["inputs"]["sigmas"]=schedule
        part["full_size"]=dict(class_type="ImageScale",inputs=dict(image=["source",0],width=w,height=h,
                                      upscale_method="lanczos",crop="disabled"))
        part["canvas"]["inputs"]["pixels"]=["full_size",0]
        # Namespace the two outputs so the same model, VAE and encoder can stay loaded.
        for name,node in part.items():
            for k,val in node["inputs"].items():
                if isinstance(val,list) and val[0] in part:
                    node["inputs"][k]=[side+"_"+val[0],val[1]]
            graph[side+"_"+name]=node
    return graph


def render(studio,job,shot_id,take,*,after_prompt=None):
    from .director import child
    if not take.get("image_pass") or not job.get("director"):
        raise ValueError("An approved Director opening is required.")
    plan=take["exit_plan"]
    sources={"opening":take["image"],"gatepost":plan["guide"]}
    if plan.get("source")!=sources["opening"]["sha256"] or sources["gatepost"].get("source")!="post_approach":
        raise ValueError("The gatepost no longer belongs to this opening.")
    graph=pair_graph(sources)
    node=child(job,"detail-"+shot_id+"-"+contracts.digest(graph),"shot_image",shot_id)
    engine=studio.engine
    folder=engine.directory(node)
    path=folder/"graph.json"
    if not path.exists():
        atomic_write_json(path,graph)
    if json.loads(path.read_bytes())!=graph:
        raise ValueError("The saved detail pass changed.")
    outputs=engine.client.graph(node["id"],graph,folder,after_prompt=after_prompt)
    record=dict(id=shot_id,job=node["id"],model=still_models.FLUX2,images={},status="candidate")
    for side,source in sources.items():
        results=outputs.get(side+"_result",{}).get("images",[])
        if len(results)!=1:
            raise ValueError("Missing or ambiguous "+side+" output.")
        target=folder/(side+".png")
        if not target.exists():
            engine.client.download(results[0],target)
        with Image.open(target) as image:
            if image.size!=workflows.SHOT_STILL_SIZE:
                raise ValueError("Incorrect reference pass dimensions.")
            image.verify()
        item=studio._managed(job["project_id"],dict(path=str(target)),"image")
        record["images"][side]=dict(item,reference=source["sha256"],size=list(workflows.SHOT_STILL_SIZE))
    atomic_write_json(folder/"candidates.json",record)
    return record
