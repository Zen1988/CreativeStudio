"""Deterministic black backgrounds, verified before separate title compositing."""
import re

from . import media


def requested(state, index):
    """Only a whole-shot hold qualifies. Never turn a fade or a dark scene into a blank."""
    shot = state["shots"][index]
    if any(shot.get(k, {}).get("cast") for k in ("incoming", "outgoing")):
        return False
    if any(e.get("shot")==shot["id"] and e.get("beat")=="title" and e.get("background")=="embers"
           for e in state.get("production_bible",{}).get("light_reveals",[])):
        # The cue covers the entire shot. The compositor adds the flash, sparks and exact type.
        item=state.get("takes",{}).get(shot["id"],{})
        return not item.get("video_pass") or bool((item.get("video") or {}).get("black_hold"))
    opening = shot.get("image_prompt", "").strip()
    action = shot.get("motion_prompt", "").removeprefix(opening).strip()
    action = action.removeprefix("Continue from the previous ending. Keep the current pose and expression until the next action.").strip()
    # A cut destination is not part of the held image.
    action = re.split(r"(?:入拍|踩点|随后|然后)?切(?:至|到)?(?:晨光|天亮|下一镜)|\bcut to\b", action, maxsplit=1, flags=re.I)[0].strip(" ，。,.")
    black = r"(?:纯黑|純黑|全黑|黑场|黑場|黑屏|黑底|black(?: screen| frame| background)?)"
    hold = r"(?:保持|持续|维持|停留在|hold(?: on)?|stay(?: on)?|remain)"
    if re.fullmatch(hold+r"\s*(?:solid |pure |clean )?"+black+r"(?:不变|不動|不动| throughout)?", action, re.I):
        return True
    if not re.search(black, opening, re.I):
        return False
    if not action and re.fullmatch(r"(?:solid |pure |clean )?"+black, opening, re.I):
        return True
    if not re.fullmatch(r"(?:留白给(?:署名|字幕|片名)|留白給(?:署名|字幕|片名)|"
                        r"(?:hold|leave space)(?: on black)? for (?:the )?(?:credits|titles))", action, re.I):
        return False
    if not re.fullmatch(r"(?:solid |pure |clean )?"+black, opening, re.I):
        if not index or shot.get("relation")!="continue":
            return False
        previous = state["shots"][index-1]["motion_prompt"]
        if not re.search(r"熄灭|熄滅|淡出至黑|淡至黑|fade[s]? to black|die[s]? (?:out|away)",previous,re.I):
            return False
    start = sum(s["duration"] for s in state["shots"][:index])
    until = start
    for cue in sorted(state.get("titles",[]), key=lambda c:c["start"]):
        if cue["start"] <= until+1/48:
            until = max(until,cue["end"])
    return until >= start+shot["duration"]-1/48


def measure(ffmpeg, path, expected=None, tail=False):
    """Inspect full-resolution extrema using limited-range 8-bit YUV, one record per decoded frame."""
    command = [ffmpeg,"-v","error","-xerror"]
    if tail:
        command += ["-sseof","-0.15"]
    command += ["-i",str(path),"-an","-vf","format=yuv420p,signalstats,metadata=print:file=-","-f","null","-"]
    records = media.run(command).split("frame:")[1:]
    if not records or (expected is not None and len(records)!=expected):
        raise ValueError(f"Black hold verification decoded {len(records)} frames, expected {expected or 'a visible boundary'}.")
    if tail:
        records = records[-1:]
    bad = []
    peak = 0
    for i,record in enumerate(records):
        values = dict(re.findall(r"signalstats\.(YMAX|YAVG|SATMAX)=([0-9.]+)", record))
        if len(values)!=3:
            raise ValueError("Incomplete black hold measurements.")
        peak = max(peak,int(values["YMAX"]))
        # Allow sparse encoder noise at the outgoing seam, never a sustained grey wash.
        if float(values["YAVG"])>16.5 or int(values["YMAX"])>22 or int(values["SATMAX"])>4:
            bad.append(i+1)
    return {"frames":len(records),"nonblack":len(bad),"first_bad":bad[0] if bad else None,"peak_y":peak}


def render(studio, node, shot, take):
    """Create a 24 fps plate in the Studio delivery format. Preserve an existing AAC track."""
    engine = studio.engine
    folder = engine.directory(node)
    target = folder/"black-hold.mp4"
    count = round(shot["duration"]*24)
    duration = count/24
    old = take.get("video")
    source = media.verify(old or take["audio"])
    command = [engine.ffmpeg,"-y","-v","error","-f","lavfi","-i","color=c=black:s=1920x1080:r=24",
               "-i",source,"-map","0:v:0","-map","1:a:0","-t",f"{duration:.9f}",
               "-c:v","libx264","-pix_fmt","yuv420p","-c:a","copy" if old else "aac",str(target)]
    media.run(command)
    streams = media.probe(str(target),engine.ffprobe)["streams"]
    for kind in ("video","audio"):
        stream = next((s for s in streams if s["codec_type"]==kind),{})
        if abs(float(stream.get("duration",0))-shot["duration"])>1/24:
            raise ValueError("Black hold has missing or mistimed "+kind+".")
    report = measure(engine.ffmpeg,target,count)
    if report["nonblack"]:
        raise ValueError(f"Black hold is contaminated at frame {report['first_bad']}.")
    frames = media.extract_review_frames(str(target),folder/"samples",engine.ffmpeg,duration)
    samples = [media.import_file(studio.project_root(node["project_id"]),p,"image") for p in frames]
    output = {"path":str(target),"duration":duration,"black_hold":report,"audio_snapshot":take["audio"],
              "review_frames":samples,"context_frames":0,"checks":{"duration":"pass","audio_stream":"pass","black_hold":"pass"}}
    return studio._managed(node["project_id"],output,"video")


def install(state,index,video):
    """Retain prior takes and revoke only edit decisions involving the changed clip."""
    shots = state["shots"]
    key = shots[index]["id"]
    take = state["takes"][key]
    history = [r for r in state["reviews"] if r["id"]==key and r["stage"]=="video"]
    attempt = max((r["attempt"] for r in history),default=0)+1
    for row in history:
        if row["sha256"]==take.get("video",{}).get("sha256") and not row.get("withdrawn"):
            row["withdrawn"] = "Replaced with a verified clean black background before title compositing."
    state["takes"][key] = {"audio":take["audio"],"video":video,"video_pass":True,
                           "image":video["review_frames"][0],"image_pass":True,"references":[],"take_offset":attempt-1}
    state["reviews"].append({"id":key,"stage":"video","attempt":attempt,"sha256":video["sha256"],
                             "decision":"pass","checks":video["checks"],"black_hold":video["black_hold"],
                             "evidence":f"Verified clean black on all {video['black_hold']['frames']} frames before titles.",
                             "correction":""})
    for i in (index-1,index):
        if i>=0:
            prior = state.get("edits",{}).pop(shots[i]["id"],None)
            if prior:
                state.setdefault("edit_archive",[]).append(prior)
    state["screen_next"] = key
