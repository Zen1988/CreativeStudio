"""One-time portrait and eye checks on previously accepted guides."""
from . import bible, face_visibility, opening_review, shot_conditioning


def queue(state,after,first=None):
    if state.get("face_audit"):
        return
    pending={k:t["image"]["sha256"] for k,t in state["takes"].items()
             if t.get("image_pass") and t.get("image") and k!=after}
    if first in pending:
        pending={first:pending.pop(first),**pending}
    state["face_audit"]=dict(after=after,pending=pending,results={})


def next_check(state):
    audit=state.get("face_audit") or {}
    if not audit.get("pending") or state.get("batch"):
        return None
    lead=state["takes"].get(audit["after"],{})
    if not (lead.get("image_pass") or lead.get("hold") or lead.get("video_pass")):
        return None
    return next(iter(audit["pending"]))


def check(engine,job,state,project,key):
    audit=state["face_audit"]
    digest=audit["pending"][key]
    take=state["takes"].get(key,{})
    image=take.get("image") or {}
    def save(status,**data):
        audit["results"][key]=dict(status=status,sha256=digest,**data)
        del audit["pending"][key]

    if not take.get("image_pass") or image.get("sha256")!=digest:
        return save("superseded")
    index=next(i for i,s in enumerate(state["shots"]) if s["id"]==key)
    shot=state["shots"][index]
    assets={k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
    people=shot_conditioning.required_people(shot,assets)
    policy=face_visibility.resolve(shot,assets,people,bible.scene_for(project,index),project,index)
    people=[k for k in people if k in shot["incoming"]["cast"] and
            (k not in policy or face_visibility.stage(policy[k],False)=="visible")]
    if not people or (not policy and shot_conditioning.rear_view(shot)):
        return save("excluded")
    spec={"face_references":[assets[k]["name"] for k in people],"face_policy":policy}
    result={"checks":{},"decision":"pass"}
    # Limit this pass to portraits and magnified eyes. Do not rejudge an approved story beat.
    opening_review.check(engine,job,{**shot,"motion_prompt":"","face_policy":policy},assets,
                         people,spec,image,result)
    if result["decision"]=="pass" and result["checks"]:
        return save("pass",checks=result["checks"],findings=result["findings"])
    reason=result.get("evidence") or "The approved opening needs a closer face comparison."
    if (take.get("video_pass") or shot.get("relation")=="continue" or take.get("protected_source")
            or take.get("video")):
        return save("flag",evidence=reason)
    from . import director
    for row in reversed(state["reviews"]):
        if row["id"]==key and row["stage"]=="image" and row["sha256"]==digest and row["decision"]=="pass":
            row["withdrawn"]=reason
            break
    director.rebuild_guide(take,shot,{**result,"correction":result.get("correction") or reason})
    take.update(source_revision="-face-audit-"+digest[:16],priority=True)
    take.pop("rejected",None)
    take.pop("prepared_flux",None)
    take.pop("deferred",None)
    take.pop("hold",None)
    take["attempts"]={**take.get("attempts",{}),"image":0}
    save("repair",evidence=reason)
