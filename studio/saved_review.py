"""Recover already rendered, independently reproducible takes for contextual review."""
import copy
from pathlib import Path

from . import edit_continuity, media, staging


REVIEW_VERSION = 13


def reviewed(row):
    version = row.get("review_version",0)
    if (version in (11,12) and row.get("stage")=="video" and row.get("decision")=="uncertain"
            and (row.get("checks") or {}).get("voice_gender_match")=="not_applicable"
            and "fail" not in row["checks"].values()):
        return False
    if version==12:
        scan=row.get("frame_review") or {}
        return not (row.get("decision") in ("repair","uncertain") and scan.get("contact_uncertain")
                    and "face_exposed" in scan.get("issues",{}) and not scan.get("rear_recheck"))
    if version==11:
        # Revisit only disputed silhouettes and light paths. Preserve settled
        # approvals and unrelated failures, including real contact breaks.
        checks=row.get("checks") or {}
        bad={k for k,v in checks.items() if v in ("fail","uncertain")}
        return not (row.get("decision") in ("repair","uncertain") and bad
                    and bad <= {"scene_lighting","silhouette_match"}
                    and checks.get("performer_match")=="pass")
    if version==10:
        report=row.get("frame_review") or {}
        return not (report.get("hand_uncertain") and report.get("hand_ownership",{}).get("method")=="body_tracks")
    if version==9:
        return (row.get("frame_review") or {}).get("hand_ownership",{}).get("method")!="individual_views"
    if version==8:
        return "hand_continuity" not in (row.get("frame_review") or {}).get("issues",{})
    if version==7:
        from .face_tracking import conflicting_motion
        return not any(conflicting_motion(obs["result"],obs["targets"]) for obs in
                       (row.get("frame_review") or {}).get("motion_review",[]))
    if version==6:
        return not (row.get("frame_review") or {}).get("motion_uncertain")
    if version==5:
        return "face_distortion" not in (row.get("frame_review") or {}).get("issues",{})
    if version==4:
        return not ("Unverified wearer of " in (row.get("evidence") or "")
                    or row.get("checks",{}).get("screen_layout")=="fail")
    if version==3:
        # Revisit only the old ambiguous wearer, grip or position findings.
        checks = row.get("checks",{})
        evidence = row.get("evidence") or ""
        return not (checks.get("screen_layout")=="uncertain"
                    or "Unverified wearer of " in evidence
                    or (checks.get("physical_evidence")=="fail" and "(none)" in evidence))
    return version==REVIEW_VERSION


def needs_second_look(result):
    """An ambiguous contact or placement gets one independent review per render."""
    return result.get("decision")!="pass" and any(
        result.get("checks",{}).get(k) in ("fail","uncertain")
        for k in ("hand_continuity","opening_contact","screen_layout","physical_evidence"))


def review_queue(state,batch):
    """A pending motion dispute can share a review phase once every render is saved."""
    if not batch:
        return list(current_rejects(state))
    from . import dispatch
    if any(dispatch.phase(state["takes"].get(k,{}))!=2 for k in batch):
        return []
    return [(index,row) for index,row in current_rejects(state) if row["id"] not in batch
            and ((row.get("frame_review") or {}).get("motion_review") or row.get("review_version") in (8,9,10))]


def held_profile(state,scope,assets):
    """One targeted retry of an older, otherwise cleared profile once its turn arrives."""
    latest={r["id"]:r for r in state["reviews"]}
    for i,shot in enumerate(state["shots"]):
        key=shot["id"]
        take=state["takes"].get(key,{})
        if key not in scope or take.get("video_pass"):
            continue
        row=latest.get(key,{})
        image=take.get("image") or {}
        checks=row.get("checks",{})
        versions=(image.get("conditioning") or {}).get("asset_versions")
        if (row.get("stage")=="image" and row.get("decision")=="uncertain" and row.get("review_version")==REVIEW_VERSION
                and row.get("sha256") and image.get("sha256")==row["sha256"] and (take.get("hold") or {}).get("family")=="image"
                and not any(take.get(k) for k in ("video","image_pass","after_step","replacement"))
                and not any(row.get(k) for k in ("withdrawn","superseded_by_direction","superseded_by_split","profile_retry","eye_rechecks"))
                and all(r.get("decision")=="pass" for r in row.get("panel",[]))
                and {k for k,v in checks.items() if v in ("uncertain","fail")}=={"opening_eyes_1"}
                and checks.get("face_match")=="pass" and len(row.get("face_identities",{}))==1
                and set(row["face_identities"].values())=={"same"} and versions
                and versions=={a:(assets.get(a,{}).get("approved") or {}).get("version") for a in shot["asset_ids"]}):
            return i,row
        if state.get("sequence_size"):
            break


def held_tethers(state,scope):
    """An older held opening has no rejected-image record. Recheck the exact saved still once."""
    latest={r["id"]:r for r in state["reviews"]}
    for index,shot in enumerate(state["shots"]):
        key=shot["id"]
        take=state["takes"].get(key,{})
        if state.get("sequence_size") and index:
            from . import edit_continuity
            parent=state["takes"].get(state["shots"][index-1]["id"],{})
            if not parent.get("video_pass") and edit_continuity.waits_for_exit(state,index):
                continue
        row=latest.get(key,{})
        if (key not in scope or row.get("stage")!="image" or row.get("decision") not in ("repair","uncertain")
                or row.get("tether_revisited") or row.get("withdrawn") or row.get("superseded_by_direction")
                or row.get("superseded_by_split") or (take.get("hold") or {}).get("family")!="image"
                or not row.get("sha256") or row["sha256"]!=(take.get("image") or {}).get("sha256")
                or any(take.get(k) for k in ("image_pass","video","video_pass","replacement","after_step"))
                or not any(x.get("subject")=="tether" for x in row.get("evidence_rechecks",[]))):
            continue
        bad={k for k,v in row.get("checks",{}).items() if v in ("fail","uncertain")}
        if bad and bad<={"physical_evidence","tether_slack"}:
            yield index,row


def current_rejects(state):
    """Review the newest saved candidate under changed rules before paying for a redo."""
    latest = {r["id"]:r for r in state["reviews"]}
    candidates = []
    for i,shot in enumerate(state["shots"]):
        key = shot["id"]
        take = state["takes"].get(key,{})
        rejected = take.get("rejected") or {}
        row = latest.get(key,{})
        stage = row.get("stage")
        # A separately framed cutaway can use the approved prior clip for
        # comparison. A continuation must keep its exact overlap frames.
        cutaway = (shot["relation"]=="cut" and stage=="image" and i>0 and
                   state["takes"].get(state["shots"][i-1]["id"],{}).get("video_pass"))
        if (reviewed(row) or stage not in ("video","image")
                or row.get("decision") not in ("uncertain","repair") or not rejected.get("sha256")
                or row.get("sha256")!=rejected["sha256"] or not rejected.get("graph_path")
                or any(row.get(k) for k in ("withdrawn","superseded_by_direction","superseded_by_split"))
                or (shot["relation"]!="new_scene" and not cutaway) or not take.get("audio")
                or any(take.get(k) for k in ("video_pass","video","after_step","replacement"))
                or (stage=="image" and (take.get("image") or take.get("image_pass")))
                or (stage=="video" and (not row.get("guide_sha256") or rejected.get("context_frames")
                    or (take.get("image") and take["image"]["sha256"]!=row["guide_sha256"])))):
            continue
        priority = row.get("review_version") in (3,4,5,6,7,8,9,10) or any(row.get("checks",{}).get(k) in ("fail","uncertain") for k in
                       ("hand_continuity","opening_contact","screen_layout"))
        candidates.append((not priority,stage!="image",i,row))
    for _,_,index,row in sorted(candidates):
        yield index,row


def original_direction(state,index,row):
    """A rewrite after rejection must not impose a new hand or camera on a saved take."""
    shot = state["shots"][index]
    if state["takes"][shot["id"]].get("refined_for")!=row.get("sha256"):
        return state
    old = dict(shot)
    for field in ("image_prompt","motion_prompt"):
        old[field] = (row.get("render_direction") or {}).get(field) or shot.get("original_"+field) or shot[field]
    shots = list(state["shots"])
    shots[index] = old
    return {**state,"shots":shots}


def obsolete_layout(shot,take,row):
    """A crop survey rejected an ambiguous subject. Require full-frame review."""
    video = take.get("rejected") or {}
    return (row.get("decision") in ("repair","uncertain")
            and set(row.get("checks",{}))=={"screen_layout"}
            and row.get("guide_sha256") and video.get("graph_path")
            and video.get("sha256")==row.get("sha256")
            and not edit_continuity.layout_targets(shot))


def pending(state):
    """Newest first. Never undo an approval, manual replacement, or linked edit."""
    by_id = {shot["id"]:i for i,shot in enumerate(state["shots"])}
    for row in reversed(state["reviews"]):
        scan = row.get("frame_review") or {}
        if (row.get("superseded_by_split") or row.get("superseded_by_direction")
                or reviewed(row) or row.get("recheck") or row.get("withdrawn") or row.get("stage")!="video"
                or row["id"] not in by_id or row.get("sha256")!=scan.get("sha256")):
            continue
        index = by_id[row["id"]]
        take = state["takes"].get(row["id"],{})
        if (state["shots"][index]["relation"]!="new_scene" or not take.get("audio")
                or any(take.get(k) for k in ("video_pass","video","after_step","hold"))):
            continue
        if obsolete_layout(state["shots"][index],take,row):
            yield index,row
            continue
        if (not scan.get("flagged") or scan.get("context_review") or row.get("decision")!="repair"
                or any(take.get(k) for k in ("source_revision","take_offset","recovery"))):
            continue
        if not 1<=row["attempt"]<=3 or row.get("checks",{}).get("frame_continuity")!="fail":
            continue
        yield index,row


def restore(engine,root,folder,project,index,take,reviews,row,latest=False):
    """An attempt number alone is not proof. Bind the original guide and both
    copies of the clip to the reviewed hashes. No workflow is submitted here."""
    shot = project["shots"][index]
    layout = latest or obsolete_layout(shot,take,row)
    if layout:
        saved = take["rejected"]
        graph = Path(saved["graph_path"]).resolve()
        if (graph.name!="graph.json" or graph.parent.parent!=(root/"jobs").resolve()
                or not graph.is_file() or saved.get("sha256")!=row["sha256"]):
            raise ValueError("The saved candidate no longer matches its render graph.")
        if row.get("stage")=="image":
            media.verify(saved)
            media.verify(take["audio"])
            result = {k:take[k] for k in ("audio","attempts","notes","body_restage","composition_reference",
                      "surface_parent","source_revision","recovery","take_offset","restage","fresh","rejected_portraits") if k in take}
            result.update(image=copy.deepcopy(saved),references=row.get("references",[]))
            if row.get("blocking"):
                result["blocking"]=staging.protect_layout(shot,row["blocking"])
                if result["blocking"].get("framing"):
                    result["shooting_plan"]=result["blocking"]
            return result
        if (saved.get("context_frames") or not take["audio"].get("sha256")
                or (saved.get("audio_snapshot") or {}).get("sha256")!=take["audio"]["sha256"]):
            raise ValueError("Saved layout candidate does not match this independent shot.")
        folder = graph.parent
    guide = None
    for prior in reviews:
        if prior is row:
            break
        if prior["id"]==shot["id"] and prior["stage"]=="image":
            guide = prior if prior["decision"]=="pass" and not prior.get("withdrawn") else None
    if (not guide or not (folder/"graph.json").is_file()
            or (layout and guide["sha256"]!=row["guide_sha256"])):
        raise ValueError("Missing original guide or render graph.")
    def asset(digest,ext):
        path = root/"media"/(digest+ext)
        item = {"path":str(path),"name":path.name,"sha256":digest}
        media.verify(item)
        return item
    image = asset(guide["sha256"],".png")
    if (take.get("image") or {}).get("sha256")==image["sha256"]:
        image = take["image"]
    video = asset(row["sha256"],".mp4")
    media.verify({**video,"path":str(folder/"clip.mp4")})
    media.verify(take["audio"])
    info = media.probe(video["path"],engine.ffprobe)
    duration = float(info["format"]["duration"])
    if abs(duration-shot["duration"])>.15 or not any(s["codec_type"]=="audio" for s in info["streams"]):
        raise ValueError("Saved video no longer matches the shot.")
    frames = media.extract_review_frames(video["path"],folder/"recheck",engine.ffmpeg,duration,detailed=True)
    video.update(duration=duration,review_frames=[media.import_file(root,f,"image") for f in frames],
                 graph_path=str(folder/"graph.json"),context_frames=0,render_prompt=row.get("caption",""),
                 asset_snapshot={k:project["assets"][k]["approved"] for k in shot["asset_ids"]},
                 audio_snapshot=copy.deepcopy(take["audio"]),lip_sync="not automatically verified",
                 checks={"duration":"pass","audio_stream":"pass","boundary":"human_review_required",
                         "identity":"human_review_required"})
    result = {k:take[k] for k in ("audio","attempts","notes","body_restage","composition_reference") if k in take}
    result.update(image=image,image_pass=True,video=video,references=row.get("references",[]))
    plan = row.get("blocking")
    if plan:
        result["blocking"] = staging.protect_layout(shot,plan)
        if plan.get("framing"):
            result["shooting_plan"] = result["blocking"]
    return result
