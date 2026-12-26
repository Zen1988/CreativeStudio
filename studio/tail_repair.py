"""Preserve an inspected LTX prefix, continue from its last nine frames, then verify the join."""
from fractions import Fraction
import subprocess
import wave
from . import media,overlap


def propose(video,outcome):
    scan=video.get("frame_review") or {}
    flags=scan.get("flagged") or []
    total=scan.get("frames",0)
    if (outcome.get("decision")!="repair" or not flags or scan.get("sha256")!=video.get("sha256")
            or not total or scan.get("checked")!=total or scan.get("opening_fault")
            or scan.get("hand_uncertain") or scan.get("motion_uncertain") or video.get("black_hold")
            or video.get("finished_exit") or video.get("video_model")!="LTX 2.5" or not video.get("graph_path")
            or not video.get("audio_snapshot") or video.get("tail_failed")):
        return None
    issues=scan.get("issues",{})
    if not issues or "unclear" in issues or not all(type(n)==int and 0<n<=total for n in [*flags,*issues.values()]):
        return None
    start=min(flags)
    if start!=min(issues.values()) or start<=overlap.CONTEXT:
        return None
    checks=outcome.get("checks",{})
    if scan.get("confirm") and not any(n==start and checks.get("confirm_"+k)=="fail" for k,n in issues.items()):
        return None
    if any(checks.get(k) in ("fail","uncertain") for k in ("opening_contact","framing","cast","setting","screen_layout","edit_entry")):
        return None
    history=video.get("tail_repairs",[])
    if len(history)>=3 or (history and start<history[-1]["start"]):
        return None
    return dict(source=video["sha256"],start=start,frames=total,issues=issues,
                correction=outcome.get("correction","")[:550])


def stream(engine,path):
    info=media.probe(str(path),engine.ffprobe)
    return next(s for s in info["streams"] if s["codec_type"]=="video")


def checksums(engine,path,count):
    result=subprocess.run([engine.ffmpeg,"-v","error","-i",str(path),"-an","-frames:v",str(count),
        "-pix_fmt","yuv420p","-f","framemd5","-"],capture_output=True,timeout=120)
    rows=[line.split(b",")[-1].strip() for line in result.stdout.splitlines() if line and not line.startswith(b"#")]
    if result.returncode or len(rows)!=count:
        raise ValueError("Could not verify every preserved frame.")
    return rows


def join(engine,original,tail,target,keep,total):
    partial=target.with_suffix(".partial.mp4")
    graph=(f"[0:v]trim=end_frame={keep},setpts=PTS-STARTPTS,setsar=1[a];"
           f"[1:v]trim=end_frame={total-keep},setpts=PTS-STARTPTS,setsar=1[b];"
           "[a][b]concat=n=2:v=1:a=0,setpts=N/(24*TB)[out]")
    media.run([engine.ffmpeg,"-y","-v","error","-i",str(original),"-i",str(tail),
               "-filter_complex",graph,"-map","[out]","-map","0:a:0","-c:a","copy","-r","24",
               "-c:v","libx264","-crf","0","-pix_fmt","yuv420p",str(partial)],timeout=300)
    if (int(stream(engine,partial).get("nb_frames") or 0)!=total
            or checksums(engine,original,keep)!=checksums(engine,partial,keep)):
        raise ValueError("Continuation changed the prefix or the frame count.")
    partial.replace(target)


def finish(studio,job,take,shot):
    engine=studio.engine
    video=take["video"]
    plan=video["pending_tail"]
    original=media.verify(video)
    if (plan["source"]!=video["sha256"] or take["audio"]["sha256"]!=video["audio_snapshot"]["sha256"]):
        raise ValueError("Continuation source or audio changed.")
    info=stream(engine,original)
    total=plan["frames"]
    keep=plan["start"]-1
    if (Fraction(info["avg_frame_rate"])!=24 or int(info.get("nb_frames") or 0)!=total or
            (info["width"],info["height"],info["pix_fmt"])!=(1024,576,"yuv420p") or not overlap.CONTEXT<=keep<total):
        raise ValueError("Cannot safely preserve this clip's cadence.")
    directory=engine.directory(job)
    previous=directory/"prefix.mp4"
    if not previous.exists():
        temp=directory/"prefix.partial.mp4"
        media.run([engine.ffmpeg,"-y","-v","error","-i",original,"-an","-frames:v",str(keep),
                   "-c:v","libx264","-crf","0","-pix_fmt","yuv420p",str(temp)],timeout=240)
        temp.replace(previous)
    sound=directory/"remaining.wav"
    with wave.open(media.verify(take["audio"]),"rb") as wav:
        if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())!=(24000,1,2):
            raise ValueError("Unsupported continuation soundtrack format.")
        wav.setpos(min(keep*1000,wav.getnframes()))
        media.write_wav(str(sound),wav.readframes((total-keep)*1000))
    cue=(f"Continue the live action from frame {keep} at {keep/24:.3f}s, without replaying earlier movement. "
         f"Finish only the remaining {(total-keep)/24:.3f}s. "+plan["correction"]+" Full shot intent: "+shot["motion_prompt"])
    request=dict(relation="continue",duration=(total-keep)/24,motion_prompt=cue,seed=job["payload"]["options"]["seed"])
    rendered=engine.video(job,request,take["image"],str(sound),str(previous))
    target=directory/"joined.mp4"
    join(engine,original,rendered["path"],target,keep,total)
    result=studio._managed(job["project_id"],dict(path=str(target)),"video")
    frames=media.extract_review_frames(str(target),directory/"complete_review",engine.ffmpeg,video["duration"],detailed=True,
                                      extra_time=keep/24)
    result["review_frames"]=[media.import_file(studio.project_root(job["project_id"]),p,"image") for p in frames]
    log={**plan,"graph_path":rendered["graph_path"],"prompt":cue}
    return {**{k:v for k,v in video.items() if k not in ("pending_tail","frame_review")},**result,
            "tail_repairs":[*video.get("tail_repairs",[]),log]}
