"""Managed media, exact audio assembly and lightweight rhythm measurements."""

import array
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import wave

from PIL import Image


def run(command: list, timeout: int = 180) -> str:
    result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace")[-3000:] or "Media command failed.")
    return result.stdout.decode("utf-8", errors="replace")


def import_file(root: Path, source: str, kind: str) -> dict:
    path = Path(source).expanduser().resolve()
    if not path.is_file() or path.stat().st_size > 1024 ** 3:
        raise ValueError("Choose an existing media file of at most 1 GB.")
    data = path.read_bytes()
    if kind == "image":
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Reference image is too large.")
            output = io.BytesIO()
            mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
            image.convert(mode).save(output, format="PNG")
            data = output.getvalue()
        extension = ".png"
    else:
        if path.suffix.lower() not in {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".webm", ".ogg"}:
            raise ValueError("Unsupported audio/video file extension.")
        extension = path.suffix.lower()
    return save_bytes(root,data,extension,path.name)


def save_bytes(root: Path, data: bytes, extension: str, name: str) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    target = root / "media" / (sha + extension)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(extension + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
    return {"path": str(target), "sha256": sha, "name": name}


def match_export_size(engine,clips,directory,size):
    """Normalize mixed old/new footage before concat so the filter clock never resets mid-film."""
    def picture(path):
        return next(s for s in probe(str(path),engine.ffprobe)["streams"] if s["codec_type"]=="video")
    streams=[picture(path) for path in clips]
    dimensions=[(s["width"],s["height"]) for s in streams]
    if len(set(dimensions))<=1:
        return clips
    normalized=[]
    for path,src,dim in zip(clips,streams,dimensions):
        if dim==size:
            normalized.append(str(path))
            continue
        width,height=size
        p=Path(path)
        key=hashlib.sha256(str((p.resolve(),p.stat().st_size,p.stat().st_mtime_ns,size)).encode()).hexdigest()
        target=directory/("export-"+key+".mp4")
        if not target.exists():
            temporary=target.with_suffix(".partial.mp4")
            resize=(f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1")
            run([engine.ffmpeg,"-v","error","-y","-i",str(path),"-map","0:v:0","-map","0:a?",
                 "-vf",resize,"-c:v","libx264","-crf","14","-pix_fmt","yuv420p","-c:a","copy",
                 str(temporary)],timeout=600)
            dst=picture(temporary)
            if src.get("nb_frames")!=dst.get("nb_frames") or abs(float(src["duration"])-float(dst["duration"]))>.01:
                raise ValueError("Scaling changed the frame count or timing of a saved clip.")
            temporary.replace(target)
        normalized.append(str(target))
    return normalized


def verify(media: dict) -> str:
    path = Path(media["path"])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != media["sha256"]:
        raise ValueError("Media is missing or changed. Restore/re-import the approved file.")
    return str(path)


def wav_info(path: str) -> dict:
    with wave.open(path, "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
            raise ValueError("Use 16-bit PCM WAV audio (or configure FFmpeg conversion).")
        return {"rate": audio.getframerate(), "channels": audio.getnchannels(),
                "frames": audio.getnframes(), "duration": audio.getnframes() / audio.getframerate()}


def normalize_audio(source: str, target: str, ffmpeg: str = "ffmpeg") -> dict:
    run([ffmpeg, "-y", "-v", "error", "-i", source, "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", target])
    return wav_info(target)


def write_wav(path: str, data: bytes, rate: int = 24000, channels: int = 1) -> None:
    with wave.open(path, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(data)


def silence(path: str, seconds: float) -> None:
    write_wav(path, bytes(round(seconds * 24000) * 2))


def concatenate_audio(paths: list, target: str, duration: float = None, prefix: float = 0) -> dict:
    data, rate = bytearray(), 24000
    for path in paths:
        info = wav_info(path)
        if info["rate"] != rate or info["channels"] != 1:
            raise ValueError("Speech adapter must return mono 24 kHz PCM WAV.")
        with wave.open(path, "rb") as audio:
            data.extend(audio.readframes(audio.getnframes()))
    actual = len(data) / 2 / rate
    if duration is not None and actual > duration + 0.02:
        raise ValueError(f"Dialogue takes {actual:.2f}s but shot allows {duration:.2f}s. Shorten the line or lengthen/replan the shot.")
    if duration is not None:
        data.extend(bytes(max(0, round(duration * rate) * 2 - len(data))))
    write_wav(target, bytes(round(prefix * rate) * 2) + data)
    return {**wav_info(target), "spoken_duration": actual}


def music_analysis(path: str) -> dict:
    """Estimate onset peaks and tempo from a mono PCM WAV; expose uncertainty."""
    info = wav_info(path)
    if info["channels"] != 1:
        raise ValueError("Normalize music to mono PCM for analysis.")
    with wave.open(path, "rb") as audio:
        samples = array.array("h", audio.readframes(audio.getnframes()))
    hop = max(1, round(info["rate"] * 0.02))
    rms = [math.sqrt(sum(x*x for x in samples[i:i+hop]) / max(1, len(samples[i:i+hop]))) for i in range(0, len(samples), hop)]
    onset = [0.0] + [max(0, rms[i] - rms[i-1]) for i in range(1, len(rms))]
    if not onset or max(onset) < 1:
        return {"duration": info["duration"], "bpm_estimate": None, "confidence": "no clear onset signal", "beat_times": [], "energy": []}
    threshold = max(onset) * 0.18
    candidates = [i for i in range(1, len(onset)-1) if onset[i] >= threshold and onset[i] >= onset[i-1] and onset[i] > onset[i+1]]
    peaks = []
    for i in candidates:
        if not peaks or (i - peaks[-1]) * 0.02 >= 0.24:
            peaks.append(i)
        elif onset[i] > onset[peaks[-1]]:
            peaks[-1] = i
    scores = []
    for lag in range(17, 51):
        score = sum(onset[i] * onset[i-lag] for i in range(lag, len(onset)))
        scores.append((score, lag))
    best, lag = max(scores, default=(0, 25))
    energy = [{"time": round(i * 0.02, 2), "rms": round(rms[i], 1)} for i in range(0, len(rms), 50)]
    return {"duration": info["duration"], "bpm_estimate": round(60 / (lag * 0.02), 1) if best else None,
            "confidence": "estimate: review tempo and half/double-time interpretation",
            "beat_times": [round(i * 0.02, 3) for i in peaks], "energy": energy}


def probe(path: str, ffprobe: str = "ffprobe") -> dict:
    return json.loads(run([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))


def extract_review_frames(video: str, directory: Path, ffmpeg: str, duration: float, *, detailed=False, extra_time=None) -> list:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    times = [0, duration/2, max(0, duration-.08)]
    if detailed:
        times = [0, duration/4, duration/2, 3*duration/4, times[-1]]
    if extra_time is not None and 0<extra_time<times[-1] and min(abs(t-extra_time) for t in times)>.04:
        times = sorted([*times,extra_time])
    for index, time in enumerate(times):
        target = directory / f"review_{index}.png"
        run([ffmpeg, "-y", "-v", "error", "-ss", str(time), "-i", video, "-frames:v", "1", str(target)])
        paths.append(str(target))
    return paths
