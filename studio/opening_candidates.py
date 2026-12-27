"""Bounded opening comparisons. Keep the renderer warm, then judge the stills together."""
from PIL import Image
from . import edit_continuity,frame_review,media,overlap,workflows


def begin(state,index,take,config,remaining,*,reuse=False):
    shot=state["shots"][index]
    image=take.get("image") or {}
    count=config.get("opening_candidates",2)
    if (not state.get("sequence_size") or type(count) is not int or count not in (2,3)
            or shot["relation"]!="new_scene" or edit_continuity.waits_for_exit(state,index)
            or any(take.get(k) for k in ("opening_pool","image_pass","protected_source","composition_reference",
                                        "authored_start_only","surface_parent","wall_plate","pool_used"))
            or any(image.get(k) for k in ("local_repair","pending_repair","repair_attempted","qwen_edit",
                                         "pending_edit","flux2_touch","lora_bindings","opening_selection"))
            or not image.get("render_prompt") or not image.get("conditioning")
            or not (image.get("still_profile") or image.get("flux_profile"))):
        return False
    count=min(count,remaining+int(reuse))
    if count<2:
        return False
    take["opening_pool"]=dict(size=count,items=[image],reuse=reuse)
    take["pool_used"]=True
    return True


def variant(worker,node,base):
    """Keep the renderer and verified ingredients. New widescreen options meet the shot minimum."""
    with Image.open(media.verify(base)) as im:
        size=list(im.size)
        if im.width*9==im.height*16 and im.width<workflows.SHOT_STILL_SIZE[0]:
            size=list(workflows.SHOT_STILL_SIZE)
    request={**node,"full_scene_caption":True,"opening_variant":True,"image_size":size}
    if base.get("still_profile"):
        request["still_profile"]=base["still_profile"]
    else:
        profile=base["flux_profile"]
        request["image_overrides"]=dict(unet_name=profile["unet_name"],flux3_steps=profile["steps"],flux3_cfg=profile["cfg"])
    refs=base["conditioning"]["references"]
    result=worker.engine.image(request,base["render_prompt"],refs,seed=node["payload"]["options"]["seed"])
    if base.get("still_profile") and result.get("still_profile")!=base["still_profile"]:
        raise ValueError("The opening comparison renderer changed.")
    managed=worker._managed(node["project_id"],result,"image")
    if base.get("flux_profile"):
        managed["flux_profile"]=base["flux_profile"]
    return {**managed,"conditioning":base["conditioning"],"asset_snapshot":base["asset_snapshot"]}


def rank(engine,node,state,index,items):
    labels=list("ABC"[:len(items)])
    images=list(zip(labels,items))
    previous=state["takes"].get(state["shots"][index-1]["id"],{}) if index else {}
    if previous.get("video_pass") and not edit_continuity.separate_timeline(state,index):
        end=overlap.pair(engine,previous["video"],engine.directory(node),True)
        images=[("Previous exit 1",end[0]),("Previous exit 2",end[1])]+images
    shot=state["shots"][index]
    text={"type":"string","minLength":10,"maxLength":150}
    fields={k:text for k in labels}
    fields.update(best={"type":"string","enum":labels},reason=text)
    question=("Compare alternate openings "+", ".join(labels)+" of the SAME shot. "
        "Describe concrete visible strengths and faults for each. Choose the best foundation for motion. "
        "Prioritize correct cast, framing, spatial continuity from any preceding frames, usable clearance "
        "for the action, and physical plausibility. Respect a deliberate change of viewpoint. A minor "
        "repairable detail matters less than a wrong composition. Do not require the final action yet. "
        "Opening: "+shot["image_prompt"][:850]+" Later action: "+shot["motion_prompt"][:430])
    result=engine.survey_opening(node,question,frame_review.obj(fields),images)
    best=result.get("best")
    if best not in labels or any(len(str(result.get(k) or "").strip())<6 for k in labels+["reason"]):
        raise ValueError("Opening comparison needs a supported choice. The candidates are saved.")
    order=[best]+[k for k in labels if k!=best]
    return dict(best=best,reason=result["reason"],options=[
        dict(label=k,sha256=item["sha256"],detail=result[k]) for k,item in zip(labels,items)]),[
        items[labels.index(k)] for k in order]


def select(take,comparison,ranked):
    pool=take.pop("opening_pool")
    take["opening_spares"]=ranked[1:]
    take["image"]={**ranked[0],"opening_selection":dict(comparison,selected=ranked[0]["sha256"])}
    # A saved candidate costs no new render. Charge every new image once.
    attempts=take.setdefault("attempts",{})
    attempts["image"]=attempts.get("image",0)+len(pool["items"])-int(pool["reuse"])-1


def fallback(take,outcome):
    """Try a saved alternative only when the preferred composition itself failed."""
    from . import local_repair
    image=take["image"]
    selection=image.get("opening_selection")
    if not selection or image.get("local_repair") or image.get("repair_attempted"):
        return False
    checks=outcome.get("checks",{})
    if not local_repair.structural(checks):
        return False
    if "tether_slack" in checks and not any(
            checks.get(k)=="fail" for k in ("cast","framing","setting","animal_match")):
        return False
    rejected=[*selection.get("rejected",[]),dict(sha256=image["sha256"],checks=checks,evidence=outcome.get("evidence",""))]
    if take.get("opening_spares"):
        # Keep the first-ranked source and its exact diagnosis through all checkpoints.
        take.setdefault("opening_base",dict(image=image,outcome=outcome))
        next_image=take["opening_spares"].pop(0)
        take["image"]={**next_image,"opening_selection":dict(selection,selected=next_image["sha256"],rejected=rejected)}
        return True
    if saved:=take.pop("opening_base",None):
        original=saved["image"]
        take["image"]={**original,"opening_selection":dict(selection,selected=original["sha256"],
                                                           rejected=rejected,exhausted=True)}
        outcome.clear()
        outcome.update(saved["outcome"])
    return False
