"""Make opening titles and credits playable without waiting for a feature-length export."""
from pathlib import Path
from . import contracts,edit_continuity,media,typography


def prepare(studio,job,state,project):
    book=state["production_bible"]
    selected=state.get("selected_sequence") or {}
    baked=bool(selected and state.get("baked_titles"))
    cues=state.get("baked_titles" if baked else "titles") or []
    cues=sorted(cues,key=lambda c:c["start"])
    if project.get("mode")!="music" or not cues or cues[0]["start"]>60:
        return
    group=[cues[0]]
    for cue in cues[1:]:
        if cue["start"]>group[-1]["end"]+1 or cue["end"]>90:
            break
        group.append(cue)
    if len(group)<2 or not any(c["look"]=="white" for c in group):
        return
    target=selected["finish"] if baked else group[-1]["end"]
    elapsed=0
    videos=[]
    for shot in state["shots"]:
        item=state["takes"].get(shot["id"],{})
        if not item.get("video_pass") or (baked and item.get("selected_clip")!=item["video"]["sha256"]):
            book.pop("opening_preview",None)
            return
        videos.append(item["video"])
        elapsed+=shot["duration"]
        if elapsed>=target-1/48:
            break
    if elapsed<target-1/48 or any(i+1<len(videos) for i,_ in edit_continuity.pending(state)):
        book.pop("opening_preview",None)
        return
    hashes=[v["sha256"] for v in videos]
    signature=contracts.digest([hashes,group,selected.get("master"),state["production_bible"].get("light_reveals",[])])
    old=book.get("opening_preview") or {}
    if old.get("signature")==signature and Path(old["path"]).is_file():
        return
    if baked:
        if abs(elapsed-target)>1/48:
            return
        source=dict(path=str(studio.project_root(project["id"])/"media"/(selected["master"]+".mp4")),sha256=selected["master"])
        if not Path(source["path"]).is_file():
            return
        media.verify(source)
    else:
        clips=[media.verify(v) for v in videos]
        engine=studio.engine
        audio=media.verify(project["music"]["prepared"])
        node={**job,"film_seconds":elapsed,"film_titles":group}
        raw=engine.export(node,clips,audio)
        titles=[t for t in typography.shadow_titles(state) if t["start"]<=group[-1]["start"]]
        result=typography.composite_titles(engine,node,raw,titles)
        streams=media.probe(result["path"],engine.ffprobe)["streams"]
        for kind in ("audio","video"):
            stream=next((s for s in streams if s["codec_type"]==kind),{})
            if abs(float(stream.get("duration",0))-elapsed)>.15:
                raise ValueError("Opening preview does not match the song timing.")
        source=studio._managed(project["id"],{"path":result["path"]},"video")
    book["opening_preview"]=dict(path=source["path"],sha256=source["sha256"],signature=signature,
        duration=round(elapsed,3),cues=[dict(start=q["start"],text=q["text"]) for q in group],clips=hashes)
    return True
