"""Carry two unplayed motion frames into the next segment without stretching its clock."""
import hashlib
import math
from pathlib import Path
import subprocess

from . import media


CONTEXT = 9
HANDLES = 2
FPS = 24


def length(seconds,context,carried,extend):
    needed = math.ceil(seconds*FPS)+context-carried+(HANDLES if extend else 0)
    return math.ceil((needed-1)/8)*8+1


def samples(ffmpeg,path,start,count):
    result = subprocess.run([ffmpeg,"-v","error","-i",str(path),"-an","-vf",
        f"trim=start_frame={start}:end_frame={start+count},scale=96:54:flags=area",
        "-vsync","0","-pix_fmt","rgb24","-f","rawvideo","-"],capture_output=True,timeout=90)
    size = 96*54*3
    if result.returncode:
        raise ValueError("Cannot decode frames for the continuation.")
    return [result.stdout[i:i+size] for i in range(0,len(result.stdout),size)]


def distance(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))/len(a)


def pair(engine,video,folder,end):
    return edge_frames(engine,video,folder,end,2)


def edge_frames(engine,video,folder,end,count):
    """Use frame indices. Container duration can include AAC padding."""
    if count not in range(2,6):
        raise ValueError("Capture two to five consecutive frames.")
    path = media.verify(video)
    folder.mkdir(parents=True,exist_ok=True)
    prefix = video["sha256"]+("-end" if end else "-start")
    if count!=2:
        prefix+=f"-last{count}"
    files = [folder/f"{prefix}-{i}.png" for i in range(1,count+1)]
    if not all(f.is_file() for f in files):
        stream = next(s for s in media.probe(path,engine.ffprobe)["streams"] if s["codec_type"]=="video")
        start = max(0,int(stream.get("nb_frames") or round(video["duration"]*FPS))-count) if end else 0
        media.run([engine.ffmpeg,"-v","error","-y","-i",path,"-an","-vf",
                   f"trim=start_frame={start}:end_frame={start+count},setpts=PTS-STARTPTS",
                   "-vsync","0",str(folder/(prefix+"-partial-%d.png"))])
        for i,f in enumerate(files,1):
            (folder/f"{prefix}-partial-{i}.png").replace(f)
    return [{"path":str(f),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()} for f in files]


def prepare(engine,previous,folder):
    """Recover handles even from a pre-upgrade LTX render with spare padding.

    Match all seven preceding frames to the approved media before trusting
    raw output. A finished transition or an old render without extra frames
    stays on the standard nine-frame continuation path.
    """
    if not previous or not previous.get("graph_path") or previous.get("finished_exit") or previous.get("black_hold") or previous.get("tail_repairs"):
        return None
    accepted = media.verify(previous)
    root = Path(previous["graph_path"]).parent
    source = next((root/name for name in ("raw.mp4","raw.webm") if (root/name).is_file()),None)
    if source is None:
        return None
    stream = next(s for s in media.probe(accepted,engine.ffprobe)["streams"] if s["codec_type"]=="video")
    count = int(stream.get("nb_frames") or 0)
    if count<CONTEXT:
        return None
    joined = CONTEXT-HANDLES
    start = count-joined+previous.get("context_frames",0)-previous.get("carried_frames",0)
    raw = samples(engine.ffmpeg,source,start,CONTEXT)
    if len(raw)!=CONTEXT:
        return None
    last = samples(engine.ffmpeg,accepted,count-joined,joined)
    if len(last)!=joined or any(distance(a,b)>4 for a,b in zip(last,raw)):
        return None
    target = folder/"motion_context.mp4"
    partial = target.with_suffix(".partial.mp4")
    media.run([engine.ffmpeg,"-v","error","-y","-i",str(source),"-an","-vf",
              f"trim=start_frame={start}:end_frame={start+CONTEXT},setpts=PTS-STARTPTS",
              "-vsync","0","-c:v","libx264","-crf","0","-pix_fmt","yuv420p",str(partial)])
    partial.replace(target)
    return {"path":str(target),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
            "parent":previous["sha256"],"frames":HANDLES}


def finish(ffmpeg,source,audio,context,target,seconds,size=None):
    # The first seven conditioning frames already played in A. Play the two
    # new frames once, then continue B after all nine conditioning frames.
    count = round(seconds*FPS)
    resize=f"scale={size[0]}:{size[1]}:flags=lanczos," if size else ""
    graph = (f"[2:v]trim=start_frame={CONTEXT-HANDLES}:end_frame={CONTEXT},setpts=PTS-STARTPTS,{resize}setsar=1[lead];"
             f"[0:v]trim=start_frame={CONTEXT}:end_frame={CONTEXT+count-HANDLES},setpts=PTS-STARTPTS,setsar=1[body];"
             f"[lead][body]concat=n=2:v=1:a=0,setpts=N/({FPS}*TB)[out]")
    media.run([ffmpeg,"-y","-v","error","-i",str(source),"-i",str(audio),"-i",media.verify(context),
               "-filter_complex",graph,"-map","[out]","-map","1:a:0","-t",str(seconds),"-r",str(FPS),
               "-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-c:a","aac",str(target)],timeout=300)


def verify(engine,context,path,count):
    stream = next(s for s in media.probe(str(path),engine.ffprobe)["streams"] if s["codec_type"]=="video")
    if int(stream.get("nb_frames") or 0)!=count:
        raise ValueError("A continuation changed the frame count of the soundtrack segment.")
    expected = samples(engine.ffmpeg,media.verify(context),CONTEXT-HANDLES,HANDLES)
    actual = samples(engine.ffmpeg,path,0,HANDLES)
    if len(expected)!=HANDLES or len(actual)!=HANDLES or any(distance(a,b)>4 for a,b in zip(expected,actual)):
        raise ValueError("The continuation lost its two opening frames.")
