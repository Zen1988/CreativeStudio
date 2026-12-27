"""Produce only the light obstruction. Preserve the exact filmed surface under it."""
from PIL import Image, ImageFilter, ImageOps, ImageChops, ImageDraw
from . import media, still_models, workflows


def render(engine,job,reference,direction,seed):
    prompt=("Extract the creature from the supplied shadow reference as a single pure black silhouette "
            "on a completely flat pure white background. Film shadow matte, widescreen side profile. "
            "Preserve its monstrous jaws, teeth and horns. The head is connected to a massive neck "
            "and shoulder which continues out of the right edge. Keep open negative space in the jaws. "
            "A single readable organic outline with absolutely solid black interior. "
            "No scenery, text, eyes, fur detail or surface texture. Direction: "+direction)
    return engine.image({**job,"full_scene_caption":True,"image_size":workflows.SHOT_STILL_SIZE,
                         "still_profile":{"id":"flux2","name":still_models.NAMES["flux2"]}},
                        prompt,[reference],seed)


def matte(path):
    """A floating head, an empty image and an inverted background are unusable."""
    with Image.open(path) as source:
        grey=ImageOps.grayscale(source)
    w,h=grey.size
    pixels=grey.point(lambda v:255 if v<110 else 0)
    count=pixels.histogram()[255]
    if not .09<count/(w*h)<.82:
        return None
    # Identify the largest component attached to a side or the bottom.
    border=[(x,y) for x in (0,w-1) for y in range(0,h,4)]+[(x,h-1) for x in range(0,w,4)]
    for xy in border:
        if pixels.getpixel(xy)!=255:
            continue
        ImageDraw.floodfill(pixels,xy,128)
        if pixels.histogram()[128]>.93*count:
            return pixels.point(lambda v:255 if v==128 else 0)
        pixels=pixels.point(lambda v:0 if v==128 else v)
    return None


def cast(wall,mask,path):
    with Image.open(media.verify(wall)) as source:
        plate=source.convert("RGB")
    shade=mask.resize(plate.size,Image.Resampling.LANCZOS)
    shade=shade.filter(ImageFilter.GaussianBlur(max(2,plate.height/95)))
    light=shade.point(lambda v:255-round(.87*v))
    ImageChops.multiply(plate,light.convert("RGB")).save(path)


def candidate(worker,job,shot,assets):
    """Only isolate a single referenced cast shadow over a registered wall."""
    engine=worker.engine
    config=engine.config.get("image",{})
    wall=shot.get("composition_reference")
    actors=[a for a in assets.values() if a.get("kind")=="character"]
    if (not wall or not shot.get("wall_plate") or not shot.get("surface_parent")
            or len(actors)!=1 or actors[0].get("form")!="shadow"
            or config.get("use_custom_loras") or not config.get("auto_still_models",True)):
        return
    reference=next((r for r in actors[0].get("images",[]) if r.get("role")=="silhouette_profile"),None)
    if not reference or not still_models.installed(engine.client,"flux2"):
        return
    media.verify(reference)
    media.verify(wall)
    direction=shot["image_prompt"][:320]+" "+shot["motion_prompt"][:280]
    image=render(engine,job,reference,direction,job["payload"]["options"]["seed"])
    mask=matte(image["path"])
    if mask is None:
        return
    target=engine.directory(job)/"cast.png"
    cast(wall,mask,target)
    record={**image,"path":str(target),"asset_snapshot":assets,
            "shadow_matte":image["path"],"surface_parent":shot["surface_parent"],
            "conditioning":{"references":[reference,{**wall,"role":"wall_plate"}]}}
    return worker._managed(job["project_id"],record,"image")
