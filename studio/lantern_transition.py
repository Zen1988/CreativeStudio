"""A day-to-night edit inside the existing two shot clocks. Keep review masters ungraded."""
import re
from . import edit_continuity, media

EXIT = ("After the reaction, drift gently toward the quiet lane beyond the gate, keeping the "
        "foreground action readable. Let the street take the center of the frame.")
ENTRY = ("Begin on the small flame inside the carried lantern. Follow its moving pool of light "
         "as it reaches the mesh. Keep the light attached to the lantern.")


def roles(state):
    for i, (a,b) in enumerate(zip(state["shots"],state["shots"][1:]),1):
        if not edit_continuity.separate_timeline(state,i) or min(a.get("duration",0),b.get("duration",0))<3:
            continue
        def script(s):
            return " ".join([s.get(k,"") for k in ("image_prompt","motion_prompt","original_image_prompt",
                             "original_motion_prompt")]+[s.get("filmed_entry",{}).get("reveal_prompt","")])
        day,night=script(a),script(b)
        if (re.search(r"daylight|sunlight|daytime|白天|日光|阳光|陽光",day,re.I)
                and re.search(r"lane|village|street|gatepost|gate post|村|街|巷",day,re.I)
                and re.search(r"night|夜",night,re.I)
                and re.search(r"lantern|提灯|提燈|油灯|油燈",night,re.I)
                and not re.search(r"smash cut|jump cut|hard cut|no fade|硬切|跳切",day+" "+night,re.I)):
            yield a["id"],"dusk"
            yield b["id"],"lantern"


def grade(role,count):
    """Recover highlights before midtones. No added light, blending of takes or retiming."""
    if role=="dusk":
        length=min(30,count//2)
        return f"fade=t=out:start_frame={count-length-1}:nb_frames={length}:color=black"
    if role!="lantern":
        raise ValueError("Unknown lighting transition.")
    # Ramp from just the brightest source to the full recorded exposure over 1.25s.
    length=min(30,count//2)
    t=f"min(1,N/{length})"
    weight=f"({t}*{t}*(3-2*{t}))"
    gain=f"({weight}+(1-{weight})*0.42*clip((lum(X,Y)-164)/52,0,1))"
    # Evaluate all channels at identical coordinates in limited-range 4:4:4 YUV.
    def channel(name,black):
        return f"'{black}+({name}(X,Y)-{black})*{gain}'"
    return ("format=yuv444p,geq=lum="+channel("lum",16)+":cb="+channel("cb",128)+
            ":cr="+channel("cr",128)+f":enable='lt(n,{length})',format=yuv420p")


def render(engine,video,target,role):
    source=media.verify(video)
    def track(path):
        return next(s for s in media.probe(str(path),engine.ffprobe)["streams"] if s["codec_type"]=="video")
    src=track(source)
    count=int(src["nb_frames"])
    media.run([engine.ffmpeg,"-v","error","-y","-i",source,"-map","0:v:0","-map","0:a?",
               "-vf",grade(role,count),"-c:v","libx264","-crf","16","-pix_fmt","yuv420p",
               "-c:a","copy",str(target)])
    dst=track(target)
    if int(dst["nb_frames"])!=count or abs(float(src["duration"])-float(dst["duration"]))>.01:
        raise ValueError("Lighting transition changed the picture timing.")


def prepare(studio,job,state,end):
    active=dict(roles(state))
    for shot in state["shots"][:end]:
        key=shot["id"]
        take=state["takes"].get(key,{})
        role=active.get(key)
        if not role or not take.get("video_pass") or take.get("selected_clip"):
            continue
        video=take["video"]
        if presentation(take,role) is not video:
            continue
        path=studio.engine.directory(job)/(role+"-"+video["sha256"]+".mp4")
        render(studio.engine,video,path,role)
        item=studio._managed(job["project_id"],{"path":str(path)},"video")
        take["lighting_edit"]=dict(item,source=video["sha256"],role=role)
        return True


def presentation(take,role):
    source=take.get("video") or {}
    edit=take.get("lighting_edit") or {}
    if (role and take.get("video_pass") and edit.get("source")==source.get("sha256")
            and edit.get("role")==role and not take.get("selected_clip")):
        return edit
    return source
