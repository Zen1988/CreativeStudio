"""Movie and series OST theme palette, scene mood mapping, and auto-ducked BGM mixing."""
import copy
import re
import subprocess
from pathlib import Path

from . import media


def normalize_palette(themes):
    """Normalize a list of reusable OST score themes for dialogue/silent productions."""
    out = []
    seen = set()
    for raw in themes or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()[:120]
        if not name:
            continue
        tid = re.sub(r"[^a-z0-9_]+", "_", str(raw.get("id") or name).lower()).strip("_")[:48] or f"theme_{len(out)+1}"
        while tid in seen:
            tid = f"{tid}_{len(out)+1}"
        seen.add(tid)
        out.append({
            "id": tid,
            "name": name,
            "mood": str(raw.get("mood") or "cinematic").strip()[:160],
            "instruments": str(raw.get("instruments") or "").strip()[:240],
            "prompt": str(raw.get("prompt") or f"Instrumental cinematic film score: {name}").strip()[:600],
            "usage": str(raw.get("usage") or "").strip()[:240],
            "gain_db": float(raw.get("gain_db", -14.0)),
            "audio": copy.deepcopy(raw.get("audio")) if isinstance(raw.get("audio"), dict) else None,
        })
    return out


def _tokens(text):
    return {
        tok for tok in re.findall(r"[a-z]{3,}|[\u4e00-\u9fff]{2,}", str(text or "").lower())
        if tok not in {"the", "and", "for", "with", "into", "from", "this", "that", "scene", "shot"}
    }


def pick_theme(shot, row, palette):
    """Select the best matching OST theme with audio for one shot/row."""
    ready = [t for t in (palette or []) if (t.get("audio") or {}).get("path") and Path(t["audio"]["path"]).is_file()]
    if not ready:
        return None
    explicit = str((shot or {}).get("ost_theme_id") or (row or {}).get("ost_theme_id") or "").strip().lower()
    if explicit == "none":
        return None
    if explicit:
        for t in ready:
            if t["id"].lower() == explicit or t["name"].lower() == explicit:
                return t
    plan = (shot or {}).get("scene_plan") or (row or {}).get("scene_plan") or {}
    query_text = " ".join(str(x or "") for x in (
        plan.get("beat"),
        plan.get("atmosphere"),
        plan.get("look"),
        (row or {}).get("summary"),
        (shot or {}).get("motion_prompt"),
    ))
    q_tokens = _tokens(query_text)
    best, best_score = ready[0], -1
    for t in ready:
        t_tokens = _tokens(" ".join((t.get("name", ""), t.get("mood", ""), t.get("usage", ""), t.get("instruments", ""))))
        score = len(q_tokens & t_tokens)
        if score > best_score:
            best, best_score = t, score
    return best


def map_shots_to_cues(shots, rows, palette):
    """Build continuous chronological OST cues by merging adjacent shots that share a theme."""
    cues = []
    elapsed = 0.0
    for idx, shot in enumerate(shots or []):
        dur = float(shot.get("duration") or 0.0)
        row = rows[idx] if rows and idx < len(rows) else {}
        theme = pick_theme(shot, row, palette)
        if theme is not None:
            has_dialogue = bool(shot.get("dialogue"))
            if cues and cues[-1]["theme_id"] == theme["id"] and abs(cues[-1]["end"] - elapsed) < 0.05:
                cues[-1]["end"] = round(elapsed + dur, 4)
                cues[-1]["duration"] = round(cues[-1]["end"] - cues[-1]["start"], 4)
                cues[-1]["duck_for_dialogue"] = cues[-1]["duck_for_dialogue"] or has_dialogue
            else:
                cues.append({
                    "theme_id": theme["id"],
                    "theme_name": theme["name"],
                    "audio_path": theme["audio"]["path"],
                    "gain_db": float(theme.get("gain_db", -14.0)),
                    "start": round(elapsed, 4),
                    "end": round(elapsed + dur, 4),
                    "duration": round(dur, 4),
                    "duck_for_dialogue": has_dialogue,
                })
        elapsed += dur
    return cues


def render_score_bed(cues, total_duration, output_path, ffmpeg="ffmpeg"):
    """Render a continuous 24 kHz WAV score bed matching total_duration with smooth cue fades."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cues or total_duration <= 0:
        media.silence(str(out), max(0.1, total_duration))
        return str(out)
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-t", f"{total_duration:.4f}", "-i", "anullsrc=r=24000:cl=mono"]
    filters = []
    labels = ["[0:a]"]
    for idx, cue in enumerate(cues, 1):
        cmd.extend(["-stream_loop", "-1", "-t", f"{cue['duration']:.4f}", "-i", str(cue["audio_path"])])
        fade_in = min(0.6, cue["duration"] * 0.25)
        fade_out = min(0.8, cue["duration"] * 0.25)
        fade_start = max(0.0, cue["duration"] - fade_out)
        delay_ms = max(0, int(round(cue["start"] * 1000)))
        gain = f"{cue.get('gain_db', -14.0):+.1f}dB"
        filters.append(
            f"[{idx}:a]aformat=sample_rates=24000:channel_layouts=mono,"
            f"volume={gain},"
            f"afade=t=in:st=0:d={fade_in:.3f},"
            f"afade=t=out:st={fade_start:.3f}:d={fade_out:.3f},"
            f"adelay={delay_ms}|{delay_ms}[c{idx}]"
        )
        labels.append(f"[c{idx}]")
    filters.append(
        f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0,atrim=0:{total_duration:.4f}[bed]"
    )
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[bed]", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out)])
    subprocess.run(cmd, check=True)
    return str(out)


def mix_score_into_film(film_path, score_path, output_path, ffmpeg="ffmpeg", duck=True):
    """Mix an OST score bed under an assembled film's dialogue track with optional sidechain auto-ducking."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if duck:
        # Split dialogue track: one copy drives sidechain ducking on the score bed, the other mixes cleanly on top.
        filter_complex = (
            "[0:a]aformat=sample_rates=24000:channel_layouts=mono,asplit=2[dlg_main][dlg_sc];"
            "[1:a]aformat=sample_rates=24000:channel_layouts=mono[score_in];"
            "[score_in][dlg_sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350:makeup=1[score_ducked];"
            "[dlg_main][score_ducked]amix=inputs=2:duration=first:normalize=0[aout]"
        )
    else:
        filter_complex = (
            "[0:a]aformat=sample_rates=24000:channel_layouts=mono[dlg_main];"
            "[1:a]aformat=sample_rates=24000:channel_layouts=mono[score_in];"
            "[dlg_main][score_in]amix=inputs=2:duration=first:normalize=0[aout]"
        )
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-i", str(film_path),
        "-i", str(score_path),
        "-filter_complex", filter_complex,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return str(out)
