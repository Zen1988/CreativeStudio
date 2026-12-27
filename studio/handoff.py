"""Use the photographed camera position when the next beat can start there."""
import copy
import json
import re

from . import bible, contracts, edit_continuity as cuts, frame_review, media, overlap, take_flow, workflows


def remember(engine,state,end,folder):
    """Keep only current, approved exits. The published design Bible stays untouched."""
    shots=state["shots"]
    book=state.setdefault("production_bible",{"sets":{},"routes":{},"discoveries":{}})
    endings=book.setdefault("endings",{})
    changed=False
    for key in set(endings).difference(s["id"] for s in shots):
        del endings[key]
        changed=True
    for i,shot in enumerate(shots):
        key=shot["id"]
        filmed=shot.get("filmed_entry")
        if filmed:
            source=state["takes"].get(shots[i-1]["id"],{}) if i else {}
            if not source.get("video_pass") or source["video"]["sha256"]!=filmed["parent"]:
                # A new parent must earn the link again. Never reuse a stale guide.
                original=next(r for r in reversed(state["handoff_history"]) if r["shot"]["id"]==key)
                shots[i]=copy.deepcopy(original["shot"])
                prior_guide=shot.get("landing_guide") or shot.get("reveal_guide")
                old=state["takes"].get(key,{})
                state["takes"][key]=dict(audio=old.get("audio"),fresh=True,notes=old.get("notes",""),
                                         source_revision="-rebind-"+filmed["parent"][:16])
                if prior_guide:
                    state["takes"][key].update(image=prior_guide,image_pass=True,references=original["take"].get("references",[]))
                state.get("edit_plans",{}).pop(key,None)
                changed=True
        take=state["takes"].get(key,{})
        video=take.get("video") if take.get("video_pass") else None
        saved=endings.get(key)
        if saved and (not video or saved["source"]!=video["sha256"]):
            del endings[key]
            changed=True
        if i>=end or not video or key in endings:
            continue
        frames=overlap.edge_frames(engine,video,folder,True,5)
        endings[key]=dict(source=video["sha256"],frames=frames)
        changed=True
    return changed


def proposal(engine,job,state,i,frames,notes,destination=None):
    left,right=state["shots"][i-1:i+1]
    book=state["production_bible"]
    cue=book["joins"][left["id"]]
    rows=state.get("rows") or []
    guide=(rows[i].get("scene_bible") or {}).get("direction",{}) if i<len(rows) else {}
    data=dict(camera=right.get("camera_bridge") or cue.get("bridge",""),seconds=right["duration"],
              opening=guide.get("image_prompt") or right.get("original_image_prompt") or right["image_prompt"][:430],
              action=take_flow.action(right)[:550],route=book.get("routes",{}).get(right["id"]),
              notes=notes[:450])
    action=cue["mode"]=="match_action"
    if action:
        data["preceding_action"]=take_flow.action(left)[:450]
    text={"type":"string","minLength":12,"maxLength":220}
    fields=frame_review.obj(dict(landmarks=text,movement=text,
                space={"type":"string","enum":["already_here","different","unclear"]},
                path={"type":"string","enum":["continuous","cut","unclear"]}))
    if action:
        fields["properties"]["action_phase"]=text
        fields["required"].append("action_phase")
    prompt=("These are the last displayed frames of the approved shot, oldest to newest. "
            "Locate the physical landmarks, their screen sides and the light. Describe camera movement "
            "across the frames. Can this exact view start the next camera move in the Bible? "
            "Use already_here only if the next place is physically visible now. A similar color is insufficient. "
            "Use continuous if the camera can reach the scripted view in the time available. A detail may "
            "come into view by parallax, pan or tilt. Never teleport a prop, move a fixed landmark, "
            "invent a person, change weather or jump in time. A new subject may be revealed beyond frame "
            "only by a planned move. Require cut for an incompatible viewpoint. Use unclear if unsure. "
            "Bible and direction: "+json.dumps(data,ensure_ascii=False))
    if action:
        prompt+=(" Describe the precise action_phase at the last frame, including limb trajectory, "
                 "contact and which reaction has begun. Require a cut if the next view needs a different axis "
                 "or if the existing movement cannot physically reach the next subject.")
    images=[(f"Exit {n}",f) for n,f in enumerate(frames,1)]
    if destination:
        images.append(("Proposed destination",destination))
        options=["reachable","incompatible","unclear"]
        prompt+=(" The last image is a separately reviewed destination, outside the motion sequence. "
                 "Use reachable only if the camera can naturally arrive at that precise composition "
                 "by the end of the available time, with matching geography, light, weather and action. "
                 "A returned wide angle, an earlier action phase or a required starting pose is incompatible.")
    else:
        options=["motion_only","render_destination"]
        prompt+=(" Choose motion_only when the existing footage and planned motion suffice. "
                 "Choose render_destination when the proposed composition is the endpoint of the move "
                 "and a precise new face, subject or layout needs a reviewed still to guide that arrival. "
                 "The target must follow the action, never depict an earlier phase.")
    if cuts.post_reveal(state,i):
        fields["properties"]["post"]={"type":"string","enum":["visible","missing","unclear"]}
        fields["properties"]["walkers"]={"type":"string","enum":["cleared","visible","unclear"]}
        fields["required"].extend(["post","walkers"])
        prompt+=(" For the exit alone identify the actual edge of the fixed gatepost and the direction of travel. "
                 "Cleared means walkers have visibly passed out of view or are fully concealed by the post at "
                 "the last frame. Never make people disappear. The proposed listener pose, if supplied, is "
                 "the first reveal just beyond that edge, before the reaction. Judge whether it can be reached "
                 "within the first 0.75 seconds, preserving the same post, daylight and camera momentum. "
                 "The rest of the time is reserved for the reaction. An unseen post is insufficient.")
    fields["properties"]["destination"]={"type":"string","enum":options}
    fields["required"].append("destination")
    return engine.survey_opening(job,prompt,fields,images)


def compatible(result):
    return (result.get("space")=="already_here" and result.get("path")=="continuous"
            and cuts.entry_evidence(dict(exit=result.get("landmarks"),entry=result.get("movement"))))


def promote(worker,state,project,i,result,frames):
    """Change only the working cut. Keep the old composition available for comparison."""
    left,right=state["shots"][i-1:i+1]
    prior=state["takes"][left["id"]]
    key=right["id"]
    take=state["takes"][key]
    parent=prior["video"]["sha256"]
    guide=worker._managed(project["id"],frames[-1],"image")
    if guide["sha256"]!=frames[-1]["sha256"]:
        raise ValueError("The inherited opening changed during import.")
    guide.update(source="director_previous_take",motion_parent=parent,context_frames=overlap.CONTEXT)
    action=take_flow.action(right)
    reveal=right.get("camera_bridge") or right.get("original_image_prompt") or right["image_prompt"]
    shot=copy.deepcopy(right)
    shot.update(relation="continue",incoming=copy.deepcopy(left["outgoing"]),
                filmed_entry=dict(parent=parent,landmarks=result["landmarks"],movement=result["movement"]),
                image_prompt=result["landmarks"],
                motion_prompt=("Continue from the filmed ending. "+action+
                               " Reveal these details during the move, preserving fixed positions: "+reveal))
    if cuts.post_reveal(state,i):
        # This only follows a verified empty/occluded exit. No cast is erased mid-frame.
        shot["incoming"]["cast"]=[]
        shot["filmed_entry"].update(post_reveal=True,reveal_prompt=reveal)
        shot["motion_prompt"]=("Continue around the visible gatepost with the filmed direction and speed. "
            "Reveal the listener within 0.75 seconds. "+reveal+" Only then begin the response. "+action)
        if result.get("destination")=="reachable":
            shot["reveal_guide"]=take["image"]
            shot["filmed_entry"]["destination"]=take["image"]["sha256"]
    elif result.get("destination")=="reachable":
        shot["landing_guide"]=take["image"]
        shot["filmed_entry"]["destination"]=take["image"]["sha256"]
    if result.get("action_phase"):
        shot["filmed_entry"]["action_phase"]=result["action_phase"]
        shot["motion_prompt"]=("At the join: "+result["action_phase"]+
                               " Continue this movement at its current speed. If contact is scripted, show it once before the reaction. "+action)
    shot["asset_ids"]=list(dict.fromkeys(right["asset_ids"]+[shot["incoming"]["location_id"]]))
    shot["scene_plan"]={**(shot.get("scene_plan") or {}),"look":result["landmarks"],
                        "continuity":result["movement"],"camera":action}
    for field in ("original_image_prompt","original_motion_prompt"):
        shot.pop(field,None)
    state.setdefault("handoff_history",[]).append(dict(shot=right,take=take,source=parent))
    state["shots"][i]=shot
    reviews=[r for r in state.get("reviews",[]) if r["id"]==key]
    for review in reviews:
        review.setdefault("superseded_by_direction","Continued from the approved camera ending.")
    offset=max((r["attempt"] for r in reviews),default=0)
    state["takes"][key]=dict(audio=take.get("audio"),notes=take.get("notes",""),fresh=True,
        image=guide,image_pass=True,references=[],protected_source=parent,take_offset=offset,
        source_revision="-overlap-"+contracts.digest([parent,shot,offset])[:20])
    book=state["production_bible"]
    book.get("routes",{}).pop(key,None)
    for source in (left["id"],key):
        state.get("edit_plans",{}).pop(source,None)
        book["joins"].pop(source,None)


def consider(worker,job,state,project,i):
    if not cuts.can_inherit(state,i):
        return False
    left,right=state["shots"][i-1:i+1]
    take=state["takes"][right["id"]]
    prior=state["takes"].get(left["id"],{})
    video=prior.get("video") or {}
    saved=state["production_bible"].get("endings",{}).get(left["id"],{})
    if (not prior.get("video_pass") or not frame_review.passed(video) or video.get("black_hold")
            or video.get("finished_exit") or video["sha256"]!=saved.get("source")
            or any(take.get(k) for k in ("video","protected_source","composition_reference","authored_start_only",
                                        "pending_recovery","opening_pool","hold"))
            or right.get("keyframe") or right.get("candidate_image") or bible.scene_for(project,i).get("image")
            or any((project["assets"][k].get("approved") or {}).get("form")=="shadow" for k in right["asset_ids"])
            or any(project["assets"][k].get("active_lora") for k in right["asset_ids"])):
        return False
    # A generated still is only eligible as a destination after its own review.
    destination=take.get("image") if take.get("image_pass") else None
    arrived=bool(destination and video.get("landing_sha256")==destination["sha256"])
    disputed=(take.get("entry_check",{}).get("status")=="conflict"
              and take["entry_check"].get("pair")==[video["sha256"],(take.get("image") or {}).get("sha256")])
    if take.get("image") and not destination and not disputed:
        return False
    if any((take.get("image") or {}).get(k) for k in ("pending_repair","pending_edit")):
        return False
    frames=saved["frames"]
    if len(frames)!=5:
        return False
    notes=take.get("notes","")
    if re.search(r"\b(?:new angle|hard cut|cut to|start outside|fresh opening)\b|硬切|重新构图|切到",notes,re.I):
        return False
    signature=contracts.digest([saved["source"],right,notes,(destination or {}).get("sha256"),state["production_bible"]["joins"][left["id"]]])
    if take.get("handoff_check",{}).get("signature")==signature:
        if cuts.post_reveal(state,i) and not take.get("awaiting_destination"):
            take["hold"]={"family":"image","reason":"Gatepost handoff still needs a visible, reachable exit. "+str(take["handoff_check"].get("movement",""))}
            return True
        return False
    for frame in frames:
        media.verify(frame)
    if destination:
        media.verify(destination)
    result=proposal(worker.engine,job,state,i,frames,notes,None if arrived else destination)
    take["handoff_check"]=dict(result,signature=signature)
    needs_phase=state["production_bible"]["joins"][left["id"]]["mode"]=="match_action"
    if cuts.post_reveal(state,i) and (not compatible(result) or result.get("post")!="visible"
            or result.get("walkers")!="cleared"):
        take["hold"]={"family":"image","reason":"The filmed gatepost handoff needs review. Preserve the preceding clip. "
                      +str(result.get("landmarks",""))+" "+str(result.get("movement",""))}
        return True
    if compatible(result) and (not needs_phase or len(str(result.get("action_phase") or "").strip())>=12):
        if arrived:
            promote(worker,state,project,i,{**result,"destination":"motion_only"},frames)
        elif destination or result.get("destination")=="render_destination":
            if destination and result.get("destination")!="reachable":
                take["hold"]={"family":"image","reason":"Cannot reach the proposed destination from the approved ending. "+result["movement"]}
            elif not worker.engine.client.request("/object_info/LTXVAddGuide").get("LTXVAddGuide"):
                take["hold"]={"family":"image","reason":"This continuous move requires LTXVAddGuide for its destination."}
            elif not destination:
                take["awaiting_destination"]=video["sha256"]
            else:
                promote(worker,state,project,i,result,frames)
        else:
            promote(worker,state,project,i,result,frames)
    elif disputed or take.get("awaiting_destination") or (destination and result.get("path")!="cut"):
        # Resuming a disputed opening must not loop back to the same failed still.
        take["hold"]={"family":"image","reason":"The previous view cannot safely start this move. "+
                      str(result.get("landmarks",""))+" "+str(result.get("movement",""))}
    return True


def check_destination(engine,job,video,target,folder):
    """Inspect the delivered frames, never the padded end of the diffusion render."""
    media.verify(target)
    frames=overlap.edge_frames(engine,video,folder,True,5)
    fields=frame_review.obj(dict(
        status={"type":"string","enum":["reached","missed","unclear"]},
        evidence={"type":"string","minLength":12,"maxLength":320},
        correction={"type":"string","maxLength":220}))
    prompt=("The first image is the intended final composition. The next five are consecutive "
            "displayed frames in playback order. Verify the final camera position, subject, scale, "
            "pose, light and landmarks against the target. A similar texture is insufficient. Reject a "
            "last-frame snap, substitution or reversal. Describe one specific visible detail in both "
            "the requested and actual views. Only choose reached for a natural arrival. Give a single "
            "instruction to correct the ending if needed.")
    result=engine.survey_opening(job,prompt,fields,[("Destination",target)]+
                                  [(f"End {i}",frame) for i,frame in enumerate(frames,1)])
    return dict(result,target=target["sha256"],video=video["sha256"])


def post_views(target,folder):
    """Frame the approach on either side of the reviewed reveal, without synthesizing new scenery."""
    from PIL import Image
    import hashlib
    result={}
    with Image.open(media.verify(target)) as image:
        # A little over half the width leaves room for the lane alongside the post.
        unit=min(round(image.width*.53/16),image.height//9)
        if unit<24:
            return result
        w,h=16*unit,9*unit
        y=min(image.height-h,image.height//16)
        for side,x in (("left",0),("right",image.width-w)):
            box=(x,y,x+w,y+h)
            view=image.crop(box).convert("RGB").resize(workflows.VIDEO_SIZE,Image.Resampling.LANCZOS)
            path=folder/(target["sha256"]+"-post-hd-"+side+".png")
            partial=path.with_suffix(".partial.png")
            view.save(partial)
            partial.replace(path)
            result[side]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              crop=list(box),crop_size=[w,h],parent=target["sha256"],source="post_approach")
    return result


def post_plan(engine,job,target):
    views=post_views(target,engine.directory(job))
    if not views:
        return dict(path="unclear",evidence="The listener image is too small for a separate approach.")
    fields=frame_review.obj(dict(side={"type":"string","enum":["left","right","neither"]},
                                 evidence={"type":"string","minLength":12,"maxLength":300}))
    prompt=("First image: the full reveal AFTER a moving camera clears the walkers. The other two "
            "are candidate close views immediately BEFORE the reveal. Select the crop showing a clear "
            "edge of that SAME fixed gatepost beside the lane, with no person, dog or other listener "
            "visible, even partially. A fixed fastening is allowed. Identify the matching details. "
            "Choose neither if unsure. Left and right refer to the labels on the candidate views.")
    result=engine.survey_opening(job,prompt,fields,[("Full reveal",target),*views.items()])
    guide=views.get(result.get("side"))
    if not guide:
        return dict(result,path="unclear")
    return dict(result,path="reachable",guide=guide)


def active_exit(state,i):
    current,following=state["shots"][i:i+2]
    take=state["takes"][current["id"]]
    plan=take.get("exit_plan",{})
    guide=plan.get("guide")
    other=state["takes"].get(following["id"],{})
    if (not guide or plan.get("next")!=following["id"] or not other.get("image_pass")
            or other.get("hold") or plan.get("source")!=(take.get("image") or {}).get("sha256")
            or (other.get("image") or {}).get("sha256")!=guide.get("parent",guide["sha256"])
            or not cuts.can_inherit(state,i+1)):
        return
    if (guide.get("source")=="post_approach")!=cuts.post_reveal(state,i+1):
        return
    return guide


POST_MOVE=("Track beyond the walkers while they keep walking. Keep the camera on the same side. "
           "Let the cast leave through the edge of the frame once, with no re-entry. "
           "Move closer to the fixed post and lane until the final view is empty of people. "
           "Keep moving gently around the post. The listener remains completely out of view.")


def plan_exit(engine,job,state,i):
    """When the next composition is ready early, approach it during this shot."""
    a,b=state["shots"][i:i+2]
    current=state["takes"][a["id"]]
    following=state["takes"].get(b["id"],{})
    if (not following.get("image_pass") or not following.get("image") or following.get("hold")
            or following.get("protected_source") or following.get("authored_start_only")
            or b.get("keyframe") or b.get("candidate_image") or a.get("landing_guide")
            or not current.get("image_pass") or not current.get("image")
            or (current.get("video") and (current.get("video_pass") or not cuts.post_reveal(state,i+1)))
            or not cuts.can_inherit(state,i+1)):
        return False
    source=current["image"]
    target=following["image"]
    if target["sha256"]==source["sha256"]:
        return False
    bridge=state["production_bible"]["joins"][a["id"]]
    signature=contracts.digest([source["sha256"],target["sha256"],a["motion_prompt"],bridge,a["duration"]])
    if current.get("exit_plan",{}).get("signature")==signature:
        return False
    if not engine.client.request("/object_info/LTXVAddGuide").get("LTXVAddGuide"):
        return False
    if cuts.post_reveal(state,i+1):
        result=post_plan(engine,job,target)
        current["exit_plan"]=dict(result,signature=signature,next=b["id"],source=source["sha256"])
        return True
    fields=frame_review.obj(dict(path={"type":"string","enum":["reachable","cut","unclear"]},
                                 evidence={"type":"string","minLength":12,"maxLength":300}))
    prompt=("Can A finish on the composition of B in a single continuous camera move? "
            "Check the visible geography, angle, scale, light, cast, action phase and available time. "
            "Choose reachable only if A can reach this view without cutting, morphing, omitting action "
            "or performing B's action early. State a shared landmark and the physical camera path. "
            "Directions: "+json.dumps(dict(seconds=a["duration"],action=take_flow.action(a)[:500],
                next_action=take_flow.action(b)[:350],bridge=bridge.get("bridge","")),ensure_ascii=False))
    result=engine.survey_opening(job,prompt,fields,[("A starting view",source),("B destination",target)])
    current["exit_plan"]=dict(result,signature=signature)
    if result.get("path")=="reachable":
        current["exit_plan"]["guide"]=target
        current["exit_plan"]["next"]=b["id"]
        current["exit_plan"]["source"]=source["sha256"]
    return True
