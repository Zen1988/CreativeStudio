"""Preserve an inspected LTX prefix, continue from its last nine frames, then verify the join."""
from fractions import Fraction
import subprocess
import wave
from . import media,overlap,workflows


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


def face_plan(engine,job,shot,assets,video,outcome,plan):
    """Localize a failed readable face. Never infer the onset from a clip-wide verdict."""
    from . import frame_review,local_repair,opening_review,sdxl,shot_conditioning
    scan=video.get("frame_review") or {}
    config=engine.config.get("image",{})
    tracks=scan.get("face_tracks") or {}
    if (outcome.get("decision")!="repair" or len(tracks)!=1 or scan.get("motion_uncertain")
            or not config.get("auto_still_models",True) or not config.get("local_repair",True)
            or config.get("use_custom_loras") or scan.get("hand_uncertain")
            or not hasattr(type(engine),"survey_face_track")
            or video.get("tail_repairs") or video.get("tail_failed")
            or video.get("video_model")!="LTX 2.5" or video.get("finished_exit")
            or video.get("black_hold") or not video.get("audio_snapshot") or not video.get("graph_path")
            or scan.get("opening_fault") or scan.get("sha256")!=video.get("sha256")
            or scan.get("checked")!=scan.get("frames") or not scan.get("frames")):
        return
    actor,track=next(iter(tracks.items()))
    if (set(shot["incoming"]["cast"]+shot["outgoing"]["cast"])!={actor}
            or shot_conditioning.nonhuman(assets[actor]) or assets[actor].get("form")=="shadow"):
        return
    if plan and set(plan["issues"])=={"face_distortion"} and plan["start"] in track.get("distorted",[]):
        start=plan["start"]
    elif (not scan.get("flagged") and not scan.get("issues") and track.get("frames")
            and outcome.get("face_verdicts",{}).get(actor)=="fail"
            and all(k=="face_continuity" or v not in ("fail","uncertain") for k,v in outcome["checks"].items())):
        # Before the first tracked frame this person was absent or obscured.
        start=min(track["frames"])
    else:
        return
    if not overlap.CONTEXT<start<=scan["frames"]:
        return
    portrait=opening_review._portrait(assets[actor])
    if (not portrait or not sdxl.available(engine.client,True,local_repair.MODEL)
            or not engine.client.request("/object_info/LTXVAddGuide").get("LTXVAddGuide")):
        return
    _,frames=frame_review.comparison_images(engine,job,video,scan,[start])
    source=frames[0]
    found=local_repair.landmarks(source,1)
    if not found:
        return
    size,people=found
    location=local_repair.region("face",size,people,1,{})
    if not location:
        return
    # A whole-track disagreement can belong to a later view. Confirm this exact frame.
    name=track["name"]
    verdict=engine.survey_face_track(job,actor,name,portrait,[(start,source)])
    if verdict.get("identity")!="different" and verdict.get("geometry")!="distorted":
        return
    if not all(opening_review._evidence(verdict.get(k)) for k in ("eyes","contour")):
        return
    crop,regions=location
    patch=dict(kind="face",actor=actor,name=name,source=source["sha256"],model=local_repair.MODEL,
               seed=int(source["sha256"][:12],16),crop=crop,regions=regions,strength=.48,guide=portrait,
               prompt="Match the portrait at the existing head angle and expression. Natural eyes and skin. "
                      "Preserve the original lens focus, motion softness, light, hair and accessories.",
               negative="pasted face, distorted features, mismatched pupils, duplicate eyes, text",failed=verdict)
    return {**(plan or dict(source=video["sha256"],start=start,frames=scan["frames"],
                            issues={"face_continuity":start},correction=outcome.get("correction","")[:550])),
            "face_patch":{**source,"pending_repair":patch}}


def repair_face(studio,job,plan):
    """Use a patch only as a temporal guide. Never splice a single corrected still into playback."""
    from . import local_repair,opening_review
    image=plan["face_patch"]
    patch=image["pending_repair"]
    corrected=local_repair.finish(studio,job,image)
    check=studio.engine.survey_face_track(job,patch["actor"],patch["name"],patch["guide"],
                                          [(plan["start"],corrected)])
    if (check.get("identity")!="same" or check.get("geometry")!="stable"
            or not all(opening_review._evidence(check.get(k)) for k in ("eyes","contour"))):
        raise ValueError("The repaired face did not pass portrait review.")
    plan["face_guide"]={k:corrected[k] for k in ("path","sha256","local_repair")}
    plan["face_review"]=check
    plan.pop("face_patch")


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


def join(engine,original,tail,target,keep,total,prefix=None):
    prefix=prefix or original
    partial=target.with_suffix(".partial.mp4")
    graph=(f"[0:v]trim=end_frame={keep},setpts=PTS-STARTPTS,setsar=1[a];"
           f"[1:v]trim=end_frame={total-keep},setpts=PTS-STARTPTS,setsar=1[b];"
           "[a][b]concat=n=2:v=1:a=0,setpts=N/(24*TB)[out]")
    media.run([engine.ffmpeg,"-y","-v","error","-i",str(prefix),"-i",str(tail),"-i",str(original),
               "-filter_complex",graph,"-map","[out]","-map","2:a:0","-c:a","copy","-r","24",
               "-c:v","libx264","-crf","0","-pix_fmt","yuv420p",str(partial)],timeout=300)
    if (int(stream(engine,partial).get("nb_frames") or 0)!=total
            or checksums(engine,prefix,keep)!=checksums(engine,partial,keep)):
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
            (info["width"],info["height"]) not in ((1024,576),workflows.VIDEO_SIZE) or info["pix_fmt"]!="yuv420p" or not overlap.CONTEXT<=keep<total):
        raise ValueError("Cannot safely preserve this clip's cadence.")
    directory=engine.directory(job)
    # An existing pre-upgrade graph still returns its original size.
    legacy=((info["width"],info["height"])!=workflows.VIDEO_SIZE and
            (not (directory/"graph.json").exists() or (directory/"prefix-hd.mp4").exists()))
    previous=directory/("prefix-hd.mp4" if legacy else "prefix.mp4")
    if not previous.exists():
        temp=directory/"prefix.partial.mp4"
        media.run([engine.ffmpeg,"-y","-v","error","-i",original,"-an","-frames:v",str(keep),
                   *(["-vf","scale=1920:1080:flags=lanczos,setsar=1"] if legacy else []),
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
    landing=shot.get("landing_guide") or take.get("exit_plan",{}).get("guide")
    if plan.get("approach"):
        from .handoff import POST_MOVE
        if not landing or landing["sha256"]!=plan["approach"] or plan.get("face_guide"):
            raise ValueError("The planned approach is no longer available.")
        request["landing_guide"]=landing
        request["motion_prompt"]=((plan.get("remaining_action") or cue)+" "+POST_MOVE)
    elif landing and not plan.get("face_guide") and video.get("landing_sha256")==landing["sha256"]:
        request["landing_guide"]=landing
    if plan.get("face_guide"):
        request["face_guide"]=plan["face_guide"]
        request["motion_prompt"]=("Carry the same motion and lens focus through the reveal. "
                                  "Preserve the face in the corrected guide. "+cue)
    rendered=engine.video(job,request,take["image"],str(sound),str(previous))
    target=directory/"joined.mp4"
    join(engine,original,rendered["path"],target,keep,total,previous if legacy else None)
    result=studio._managed(job["project_id"],dict(path=str(target)),"video")
    frames=media.extract_review_frames(str(target),directory/"complete_review",engine.ffmpeg,video["duration"],detailed=True,
                                      extra_time=keep/24)
    result["review_frames"]=[media.import_file(studio.project_root(job["project_id"]),p,"image") for p in frames]
    log={**plan,"scaled_prefix":legacy,"graph_path":rendered["graph_path"],"prompt":request["motion_prompt"]}
    if request.get("landing_guide"):
        if rendered.get("landing_sha256")!=landing["sha256"]:
            raise ValueError("The continuation did not use the planned ending.")
        result["landing_sha256"]=landing["sha256"]
    return {**{k:v for k,v in video.items() if k not in ("pending_tail","frame_review")},**result,
            "tail_repairs":[*video.get("tail_repairs",[]),log]}
