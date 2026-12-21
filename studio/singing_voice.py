"""Character Singing Voice Conversion (SVC): tune guide singing vocals to a character's voice.

Supports:
- Zero-shot SVC via local Seed-VC using a character's locked voice reference WAV,
- Permanent trained character singing models (RVC v2 .pth + optional .index) stored on the Bible & Series Vault,
- Custom ComfyUI SVC workflow profiles,
- Multi-character duet casting (male lines -> male lead voice, female lines -> female lead voice),
- Automatic F0-guided pitch shift estimation and studio vocal-to-instrumental remixing.
"""
import copy
import hashlib
import math
import subprocess
from pathlib import Path

from . import media, voice_gender

SUPPORTED_BACKENDS = ("seed_vc", "rvc", "comfy_svc")
VALID_MODEL_EXTS = {".pth", ".pt", ".safetensors", ".onnx"}


def backend_status(config):
    """Inspect local Studio config to report which SVC backends are installed and ready."""
    cfg = (config or {}).get("singing_voice") or {}
    profiles = (config or {}).get("profiles") or {}
    python = str(cfg.get("python") or (config or {}).get("voxcpm_python") or "").strip()
    seed_vc_dir = str(cfg.get("seed_vc_dir") or "").strip()
    rvc_python = str(cfg.get("rvc_python") or python).strip()
    rvc_script = str(cfg.get("rvc_script") or "").strip()
    comfy_profile = str(profiles.get("singing_voice") or "").strip()

    seed_vc_ready = bool(python and Path(python).is_file() and seed_vc_dir and (Path(seed_vc_dir) / "inference.py").is_file())
    rvc_ready = bool(rvc_python and Path(rvc_python).is_file() and (not rvc_script or Path(rvc_script).is_file()) and bool(cfg.get("rvc_enabled") or rvc_script))
    comfy_ready = bool(comfy_profile and Path(comfy_profile).is_file())

    available = []
    if seed_vc_ready:
        available.append("seed_vc")
    if rvc_ready:
        available.append("rvc")
    if comfy_ready:
        available.append("comfy_svc")
    preferred = str(cfg.get("backend") or "").strip().lower()
    if preferred not in SUPPORTED_BACKENDS:
        preferred = available[0] if available else "seed_vc"
    return {
        "ready": bool(available),
        "backend": preferred,
        "available": available,
        "seed_vc_ready": seed_vc_ready,
        "rvc_ready": rvc_ready,
        "comfy_svc_ready": comfy_ready,
        "f0_method": str(cfg.get("f0_method") or "rmvpe"),
    }


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_singing_model(asset, data):
    """Validate and build a character's singing_model binding (RVC .pth/.index or Seed-VC reference)."""
    backend = str(data.get("backend") or "seed_vc").strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError("Unsupported singing voice backend. Choose seed_vc, rvc, or comfy_svc.")
    pitch_shift = data.get("pitch_shift", "auto")
    if pitch_shift != "auto":
        pitch_shift = max(-12, min(12, int(pitch_shift)))
    f0_method = str(data.get("f0_method") or "rmvpe").strip().lower()
    if f0_method not in {"rmvpe", "crepe", "harvest", "pm", "fcpe"}:
        f0_method = "rmvpe"
    index_rate = max(0.0, min(1.0, float(data.get("index_rate", 0.55))))
    protect = max(0.0, min(0.5, float(data.get("protect", 0.33))))

    spec = {
        "backend": backend,
        "pitch_shift": pitch_shift,
        "f0_method": f0_method,
        "index_rate": round(index_rate, 3),
        "protect": round(protect, 3),
    }
    if backend == "rvc":
        model_path = str(data.get("model_path") or "").strip()
        if not model_path or not Path(model_path).is_file():
            raise ValueError("Select a valid local RVC singing model checkpoint (.pth / .safetensors / .onnx).")
        if Path(model_path).suffix.lower() not in VALID_MODEL_EXTS:
            raise ValueError("RVC singing model must be a .pth, .pt, .safetensors, or .onnx checkpoint.")
        spec["model_path"] = str(Path(model_path).resolve())
        spec["model_sha256"] = _file_sha256(model_path)
        index_path = str(data.get("index_path") or "").strip()
        if index_path:
            if not Path(index_path).is_file():
                raise ValueError("Configured RVC .index file was not found.")
            spec["index_path"] = str(Path(index_path).resolve())
            spec["index_sha256"] = _file_sha256(index_path)
    else:
        # Zero-shot Seed-VC or ComfyUI SVC uses the character's locked voice sample / reference WAV.
        ref_path = character_voice_reference(asset) or str(data.get("reference_path") or "").strip()
        if not ref_path or not Path(ref_path).is_file():
            raise ValueError(f"Lock a speaking/singing voice reference WAV for {asset.get('name', 'this character')} before binding {backend}.")
        spec["reference_path"] = str(Path(ref_path).resolve())
        spec["reference_sha256"] = _file_sha256(ref_path)
    return spec


def character_voice_reference(asset):
    """Return the best existing voice WAV path for a character asset, or ''."""
    if not isinstance(asset, dict):
        return ""
    candidates = [
        (asset.get("singing_model") or {}).get("reference_path"),
        ((asset.get("approved") or {}).get("voice") or {}).get("reference", {}).get("path"),
        (asset.get("voice") or {}).get("reference", {}).get("path"),
        (asset.get("voice_sample") or {}).get("path"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    return ""


def recommended_semitones(source_wav, target_wav=None, source_gender=None, target_gender=None):
    """Estimate a musical semitone pitch shift from guide vocal to target character voice."""
    src_f0, tgt_f0 = None, None
    src_g = voice_gender.normalize_gender(source_gender)
    tgt_g = voice_gender.normalize_gender(target_gender)
    if source_wav and Path(source_wav).is_file():
        try:
            res = voice_gender.classify_wav(source_wav)
            src_f0 = res.get("f0_hz")
            if src_g not in voice_gender.BINARY_GENDERS:
                src_g = res.get("gender", "unknown")
        except (OSError, ValueError):
            pass
    if target_wav and Path(target_wav).is_file():
        try:
            res = voice_gender.classify_wav(target_wav)
            tgt_f0 = res.get("f0_hz")
            if tgt_g not in voice_gender.BINARY_GENDERS:
                tgt_g = res.get("gender", "unknown")
        except (OSError, ValueError):
            pass

    if src_f0 and tgt_f0 and src_f0 > 40 and tgt_f0 > 40:
        raw = 12.0 * math.log2(float(tgt_f0) / float(src_f0))
        # Within same gender and close pitch (<= 2.5 semitones), keep natural melody pitch (0 st).
        if src_g in voice_gender.BINARY_GENDERS and src_g == tgt_g and abs(raw) <= 2.5:
            return 0
        return max(-12, min(12, int(round(raw))))
    if src_g == "male" and tgt_g == "female":
        return 12
    if src_g == "female" and tgt_g == "male":
        return -12
    return 0


def plan_vocal_cast(alignment, cast_map):
    """Group aligned lyric lines into chronological conversion spans assigned to target characters.

    cast_map supports:
      - {"all": "char_id"} (convert the whole song vocal to one character), and/or
      - {"female": "char_f", "male": "char_m"} (duet routing by lyric vocal_gender), and/or
      - {"lines": {"lyric_001": "char_id"}} (explicit per-line overrides).
    """
    cast_map = cast_map or {}
    lines = (alignment or {}).get("lines") or []
    duration = float((alignment or {}).get("duration") or 0.0)
    line_overrides = cast_map.get("lines") or {}
    default_all = str(cast_map.get("all") or "").strip()
    female_id = str(cast_map.get("female") or "").strip()
    male_id = str(cast_map.get("male") or "").strip()

    # Whole-song single character mode when no gender split or per-line overrides exist.
    if default_all and not female_id and not male_id and not line_overrides:
        return [{
            "start": 0.0,
            "end": round(duration, 3) if duration > 0 else round(max((float(r["end"]) for r in lines), default=0.0), 3),
            "character_id": default_all,
            "vocal_gender": "all",
            "lyric_ids": [r["id"] for r in lines],
        }]

    spans = []
    for row in lines:
        lid = row["id"]
        vg = voice_gender.normalize_gender(row.get("vocal_gender"))
        cid = str(line_overrides.get(lid) or "").strip()
        if not cid:
            if vg == "female" and female_id:
                cid = female_id
            elif vg == "male" and male_id:
                cid = male_id
            elif default_all:
                cid = default_all
        if not cid:
            continue
        start = max(0.0, float(row["start"]) - 0.12)
        end = min(duration, float(row["end"]) + 0.15) if duration > 0 else float(row["end"]) + 0.15
        if end <= start:
            continue
        # Merge adjacent spans sung by the same character if gap <= 1.2s so phrasing stays smooth.
        if spans and spans[-1]["character_id"] == cid and start - spans[-1]["end"] <= 1.2:
            spans[-1]["end"] = round(max(spans[-1]["end"], end), 3)
            spans[-1]["lyric_ids"].append(lid)
        else:
            spans.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "character_id": cid,
                "vocal_gender": vg,
                "lyric_ids": [lid],
            })
    return spans


def _pcm_read_mono(path):
    import struct, wave
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        ch = handle.getnchannels()
        width = handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("Fallback WAV mixer expects 16-bit PCM WAV.")
    vals = struct.unpack(f"<{len(raw)//2}h", raw)
    if ch > 1:
        mono = [sum(vals[i:i + ch]) / (ch * 32768.0) for i in range(0, len(vals), ch)]
    else:
        mono = [v / 32768.0 for v in vals]
    return mono, rate


def _pcm_write_mono(path, samples, rate):
    import struct, wave
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clamped = [max(-32767, min(32767, int(round(s * 32767.0)))) for s in samples]
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(rate))
        handle.writeframes(struct.pack(f"<{len(clamped)}h", *clamped))
    return str(out)


def _resample_linear(samples, src_rate, dst_rate):
    if src_rate == dst_rate or not samples:
        return list(samples)
    new_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    out = []
    scale = (len(samples) - 1) / max(1, new_len - 1)
    for i in range(new_len):
        pos = i * scale
        lo = int(pos)
        hi = min(len(samples) - 1, lo + 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def _has_ffmpeg(ffmpeg):
    import shutil
    return bool(ffmpeg and (Path(ffmpeg).is_file() or shutil.which(ffmpeg)))


def slice_wav(source_wav, start, end, output_wav, ffmpeg="ffmpeg"):
    """Extract [start, end] seconds of audio cleanly as PCM WAV."""
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.05, float(end) - float(start))
    if _has_ffmpeg(ffmpeg):
        subprocess.run([
            ffmpeg, "-y", "-v", "error",
            "-ss", f"{float(start):.4f}", "-t", f"{dur:.4f}",
            "-i", str(source_wav),
            "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out),
        ], check=True)
        return str(out)
    samples, rate = _pcm_read_mono(source_wav)
    s_i = max(0, min(len(samples), int(round(float(start) * rate))))
    e_i = max(s_i + 1, min(len(samples), int(round((float(start) + dur) * rate))))
    return _pcm_write_mono(out, samples[s_i:e_i], rate)


def stitch_vocal_track(original_vocal, converted_spans, total_duration, output_wav, ffmpeg="ffmpeg"):
    """Place converted character vocal spans onto the exact song timeline (keeping untouched spans if any)."""
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not converted_spans:
        raise ValueError("No vocal segments were converted.")
    if not _has_ffmpeg(ffmpeg):
        base, rate = _pcm_read_mono(original_vocal)
        total_samples = max(1, int(round(float(total_duration) * rate)))
        buf = (base[:total_samples] + [0.0] * max(0, total_samples - len(base)))
        for span in converted_spans:
            s_i = max(0, min(total_samples, int(round(float(span["start"]) * rate))))
            e_i = max(s_i, min(total_samples, int(round(float(span["end"]) * rate))))
            conv, c_rate = _pcm_read_mono(span["path"])
            conv = _resample_linear(conv, c_rate, rate)
            length = min(e_i - s_i, len(conv))
            for k in range(length):
                buf[s_i + k] = conv[k]
        return _pcm_write_mono(out, buf, rate)
    # Single full-track conversion: normalize directly to exact duration.
    if len(converted_spans) == 1 and converted_spans[0]["start"] <= 0.05 and abs(converted_spans[0]["end"] - total_duration) <= 0.25:
        subprocess.run([
            ffmpeg, "-y", "-v", "error",
            "-i", str(converted_spans[0]["path"]),
            "-af", f"apad,atrim=0:{total_duration:.4f}",
            "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out),
        ], check=True)
        return str(out)

    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(original_vocal)]
    # Mute converted intervals on the base vocal stem so original singer doesn't bleed under the converted voice.
    mute_exprs = [f"between(t,{s['start']:.4f},{s['end']:.4f})" for s in converted_spans]
    filters = [
        f"[0:a]aformat=sample_rates=44100:channel_layouts=mono,volume=0:enable='{'+'.join(mute_exprs)}'[base]"
    ]
    labels = ["[base]"]
    for idx, span in enumerate(converted_spans, 1):
        cmd.extend(["-i", str(span["path"])])
        dur = max(0.05, float(span["end"]) - float(span["start"]))
        fade = min(0.04, dur * 0.15)
        fade_out_st = max(0.0, dur - fade)
        delay_ms = max(0, int(round(float(span["start"]) * 1000)))
        filters.append(
            f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=mono,"
            f"atrim=0:{dur:.4f},afade=t=in:st=0:d={fade:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade:.3f},"
            f"adelay={delay_ms}|{delay_ms}[v{idx}]"
        )
        labels.append(f"[v{idx}]")
    filters.append(
        f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0,apad,atrim=0:{total_duration:.4f}[vout]"
    )
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[vout]", "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out)])
    subprocess.run(cmd, check=True)
    return str(out)


def remix_vocals_with_instrumental(converted_vocal, instrumental, output_wav, ffmpeg="ffmpeg", vocal_gain_db=0.0, inst_gain_db=0.0, duration=None):
    """Blend converted character vocals back onto the clean HTDemucs instrumental at studio quality."""
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not _has_ffmpeg(ffmpeg):
        voc, v_rate = _pcm_read_mono(converted_vocal)
        inst, i_rate = _pcm_read_mono(instrumental)
        target_rate = 24000
        voc = _resample_linear(voc, v_rate, target_rate)
        inst = _resample_linear(inst, i_rate, target_rate)
        total = int(round(float(duration) * target_rate)) if duration else max(len(voc), len(inst))
        vg = 10.0 ** (float(vocal_gain_db) / 20.0)
        ig = 10.0 ** (float(inst_gain_db) / 20.0)
        mixed = []
        for k in range(total):
            v = voc[k] * vg if k < len(voc) else 0.0
            i = inst[k] * ig if k < len(inst) else 0.0
            mixed.append(max(-0.95, min(0.95, v + i)))
        return _pcm_write_mono(out, mixed, target_rate)
    trim = f",atrim=0:{float(duration):.4f}" if duration else ""
    # Gentle vocal high-pass (80 Hz) + presence polish + peak limiter so remix sounds cohesive and clean.
    filter_complex = (
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,highpass=f=80,volume={vocal_gain_db:+.1f}dB[voc];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={inst_gain_db:+.1f}dB[inst];"
        f"[voc][inst]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95{trim}[mix]"
    )
    subprocess.run([
        ffmpeg, "-y", "-v", "error",
        "-i", str(converted_vocal),
        "-i", str(instrumental),
        "-filter_complex", filter_complex,
        "-map", "[mix]",
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out),
    ], check=True)
    return str(out)
