"""Recover already rendered, independently reproducible takes for contextual review."""
import copy
from pathlib import Path

from . import edit_continuity, media, staging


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
                or row.get("recheck") or row.get("withdrawn") or row.get("stage")!="video"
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


def restore(engine,root,folder,project,index,take,reviews,row):
    """An attempt number alone is not proof. Bind the original guide and both
    copies of the clip to the reviewed hashes. No workflow is submitted here."""
    shot = project["shots"][index]
    layout = obsolete_layout(shot,take,row)
    if layout:
        saved = take["rejected"]
        graph = Path(saved["graph_path"]).resolve()
        if (graph.name!="graph.json" or graph.parent.parent!=(root/"jobs").resolve()
                or saved.get("context_frames") or not take["audio"].get("sha256")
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
