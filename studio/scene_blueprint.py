"""Structured scene blueprints, atomic script splitting, and multi-chapter continuity."""
import copy
import math
import re

SCENE_PLAN_KEYS = ("story", "beat", "camera", "look", "atmosphere", "continuity")
FIELD_LIMITS = {
    "story": 1200,
    "beat": 160,
    "camera": 420,
    "look": 420,
    "atmosphere": 420,
    "continuity": 420,
}

MAX_SCRIPT_CHARS = 200_000
DEFAULT_CHAPTER_CHARS = 8_000
DEFAULT_ATOMIC_SECONDS = 4.0

BIBLE_FIELD_MAP = {
    "story": ("story", "beats", "action_beats", "story_beats"),
    "beat": ("beat", "emotional_beat", "mood", "tone", "emotion"),
    "camera": ("camera", "angle", "camera_angle", "framing", "lens", "shot_size", "camera_movement"),
    "look": ("look", "lighting", "color", "palette", "visual_look", "color_grade"),
    "atmosphere": ("atmosphere", "environment", "ambience", "setting_details", "materials", "weather"),
    "continuity": ("continuity", "staging", "transition", "cut", "eyeline", "exit", "handoff"),
}

ALL_BIBLE_SCENE_PLAN_FIELDS = {alias for aliases in BIBLE_FIELD_MAP.values() for alias in aliases}

_CHAPTER_HEADING = re.compile(
    r"^(?:\[?\s*(?:#{1,3}\s+)?(?:chapter|act|part|episode|sequence)(?:\s+[\w\dIVXivx]+|[:：])[^\n]*|"
    r"\[?\s*第\s*[零一二三四五六七八九十百千\d]+\s*[章节回幕集][^\n]*|"
    r"={3,}\s*[^=\n]+={0,}|-{3,}\s*[^-\n]+-{0,})$",
    re.I,
)
_SCENE_HEADING = re.compile(
    r"^(?:(?:INT\.|EXT\.|INT\./EXT\.|EXT\./INT\.|I/E\.)[^\n]*|"
    r"(?:SCENE|SHOT|BEAT)\s*\d+[^\n]*|"
    r"(?:内景|外景|内外景|场次|第\s*[零一二三四五六七八九十百千\d]+\s*[场镜幕])[^\n]*)$",
    re.I,
)


def empty_scene_plan():
    return {key: "" for key in SCENE_PLAN_KEYS}


def from_bible_fields(fields):
    """Extract canonical scene_plan fields from a Bible [Scene: ...] section."""
    if not isinstance(fields, dict):
        return empty_scene_plan()
    plan = empty_scene_plan()
    for target, aliases in BIBLE_FIELD_MAP.items():
        parts = []
        for alias in aliases:
            value = str(fields.get(alias) or "").strip()
            if value:
                if len(aliases) > 1 and alias != target and target in {"camera", "look", "atmosphere", "continuity"}:
                    parts.append(f"{alias.replace('_', ' ')}: {value}")
                else:
                    parts.append(value)
        if parts:
            plan[target] = "; ".join(parts)[:FIELD_LIMITS[target]]
    if not plan["story"]:
        fallback = str(fields.get("motion") or fields.get("description") or "").strip()
        if fallback:
            plan["story"] = fallback[:FIELD_LIMITS["story"]]
    if not plan["camera"] and fields.get("image_prompt"):
        # Only pull explicit camera/framing cues when no explicit Angle/Camera field exists.
        image_prompt = str(fields.get("image_prompt") or "").strip()
        if re.search(r"\b(?:wide|medium|close[- ]?up|extreme|over[- ]?the[- ]?shoulder|low[- ]?angle|high[- ]?angle|pov|dolly|pan|tilt|track|mm|anamorphic|locked)\b|"
                     r"全景|中景|近景|特写|特寫|仰拍|俯拍|平视|平視|推镜|推鏡|拉镜|拉鏡|跟拍|定机|定機", image_prompt, re.I):
            plan["camera"] = image_prompt[:FIELD_LIMITS["camera"]]
    return plan


def has_scene_plan(plan):
    return isinstance(plan, dict) and any(str(plan.get(k) or "").strip() for k in SCENE_PLAN_KEYS)


def has_authored_cinematography(fields):
    """Return True when a Bible scene explicitly authored angle/look/atmosphere/beat details."""
    if not isinstance(fields, dict):
        return False
    return bool(ALL_BIBLE_SCENE_PLAN_FIELDS & {k for k, v in fields.items() if str(v or "").strip()})


def normalize_scene_plan(raw, fallback_summary="", bible_fields=None):
    """Validate and merge an LLM/user scene_plan with any authored Bible fields."""
    authored = from_bible_fields(bible_fields) if bible_fields else empty_scene_plan()
    result = empty_scene_plan()
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError("scene_plan must be a JSON object.")
        unknown = set(raw) - set(SCENE_PLAN_KEYS)
        if unknown:
            raise ValueError("Unsupported scene_plan fields: " + ", ".join(sorted(unknown)))
        for key in SCENE_PLAN_KEYS:
            value = raw.get(key, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise ValueError(f"scene_plan.{key} must be a string.")
            result[key] = value.strip()[:FIELD_LIMITS[key]]
    # Authored Bible scene fields fill any blank entries and anchor cinematography.
    for key in SCENE_PLAN_KEYS:
        if authored[key] and not result[key]:
            result[key] = authored[key]
    if not result["story"] and fallback_summary:
        result["story"] = str(fallback_summary).strip()[:FIELD_LIMITS["story"]]
    return result


def scene_plan_schema(authored=None):
    """JSON Schema for grammar-enforced structured scene planning."""
    authored = authored or {}
    props = {}
    for key in SCENE_PLAN_KEYS:
        spec = {"type": "string", "minLength": 1, "maxLength": min(FIELD_LIMITS[key], 600 if key == "story" else 340)}
        props[key] = spec
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(SCENE_PLAN_KEYS),
        "properties": props,
    }


def first_story_beat(story_text):
    """Return only the opening beat for keyframe generation so later actions are not spoiled."""
    text = str(story_text or "").strip()
    if not text:
        return ""
    numbered = re.split(r"(?:^|\s+)(?=\d+[\.\)、]\s*)", text)
    numbered = [part.strip() for part in numbered if part.strip()]
    if len(numbered) > 1:
        return re.sub(r"^\d+[\.\)、]\s*", "", numbered[0]).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])|(?<=\.)\s+", text) if s.strip()]
    return sentences[0] if sentences else text


def compile_prompt(plan, temporal=False):
    """Turn a structured scene_plan into concise, concrete prompt lines for image or video models."""
    if not has_scene_plan(plan):
        return ""
    lines = []
    if temporal:
        if plan.get("story"):
            lines.append("Story beats: " + plan["story"].strip())
        if plan.get("beat"):
            lines.append("Emotional beat: " + plan["beat"].strip())
        if plan.get("camera"):
            lines.append("Camera & angle: " + plan["camera"].strip())
        if plan.get("look"):
            lines.append("Look & lighting: " + plan["look"].strip())
        if plan.get("atmosphere"):
            lines.append("Atmosphere: " + plan["atmosphere"].strip())
        if plan.get("continuity"):
            lines.append("Continuity & exit: " + plan["continuity"].strip())
    else:
        opening = first_story_beat(plan.get("story", ""))
        if opening:
            lines.append("Opening beat: " + opening)
        if plan.get("beat"):
            lines.append("Emotional beat: " + plan["beat"].strip())
        if plan.get("camera"):
            lines.append("Camera & angle: " + plan["camera"].strip())
        if plan.get("look"):
            lines.append("Look & lighting: " + plan["look"].strip())
        if plan.get("atmosphere"):
            lines.append("Atmosphere: " + plan["atmosphere"].strip())
        if plan.get("continuity"):
            lines.append("Opening continuity: " + plan["continuity"].strip())
    return "\n".join(lines)


def merge_prompt(base_prompt, plan, temporal=False):
    """Attach structured scene_plan fields that are not already present in base_prompt."""
    if not has_scene_plan(plan):
        return base_prompt
    base = str(base_prompt or "").strip()
    lowered = base.casefold()
    additions = []
    pairs = (
        [
            ("Camera & angle", plan.get("camera", "")),
            ("Look & lighting", plan.get("look", "")),
            ("Atmosphere", plan.get("atmosphere", "")),
            ("Emotional beat", plan.get("beat", "")),
            ("Continuity & exit" if temporal else "Opening continuity", plan.get("continuity", "")),
        ]
    )
    if temporal and plan.get("story"):
        pairs.insert(0, ("Story beats", plan["story"]))
    for label, value in pairs:
        value = str(value or "").strip()
        if not value:
            continue
        # Avoid duplicating text already baked into the prompt.
        probe = value[:48].casefold()
        if probe and probe in lowered:
            continue
        additions.append(f"{label}: {value}")
    if not additions:
        return base
    return (base + "\n" + "\n".join(additions)).strip()


def review_contract(plan, temporal=False):
    """Structured scene direction shared with the self-checking visual reviewer."""
    if not has_scene_plan(plan):
        return None
    contract = {}
    for key in ("beat", "camera", "look", "atmosphere", "continuity"):
        value = str(plan.get(key) or "").strip()
        if value:
            contract[key] = value
    story = str(plan.get("story") or "").strip()
    if story:
        contract["story"] = story if temporal else first_story_beat(story)
    return contract or None


def split_chapters(script_text, max_chars=DEFAULT_CHAPTER_CHARS):
    """Split a long movie script or novel into ordered chapters without losing text."""
    text = str(script_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if len(text) > MAX_SCRIPT_CHARS:
        raise ValueError(f"Script exceeds the {MAX_SCRIPT_CHARS:,}-character limit. Split it into volumes first.")
    max_chars = max(1200, int(max_chars))

    # First break on explicit chapter headings if present.
    lines = text.split("\n")
    sections = []
    current_title = ""
    buf = []
    for line in lines:
        stripped = line.strip()
        if _CHAPTER_HEADING.match(stripped) and buf:
            sections.append((current_title, "\n".join(buf).strip()))
            current_title = stripped.lstrip("#=-[ ").rstrip("=-] ").strip()
            buf = []
        elif _CHAPTER_HEADING.match(stripped) and not buf and not current_title:
            current_title = stripped.lstrip("#=-[ ").rstrip("=-] ").strip()
        else:
            buf.append(line)
    if buf:
        sections.append((current_title, "\n".join(buf).strip()))

    # Subdivide any oversized section cleanly at scene headings or paragraph boundaries.
    chapters = []

    def emit(title, body):
        body = body.strip()
        if not body:
            return
        index = len(chapters) + 1
        beats = extract_atomic_beats(body)
        est_seconds = max(6, min(960, round(sum(b["seconds"] for b in beats))))
        chapters.append({
            "index": index,
            "id": f"chapter_{index:03d}",
            "title": title or f"Chapter {index}",
            "text": body,
            "char_count": len(body),
            "estimated_beats": len(beats),
            "estimated_seconds": est_seconds,
        })

    for title, body in sections:
        if len(body) <= max_chars:
            emit(title, body)
            continue
        # Split on scene headings or blank lines.
        blocks = _split_blocks(body)
        part_num = 1
        chunk = []
        chunk_len = 0
        for block in blocks:
            if len(block) > max_chars:
                if chunk:
                    emit(f"{title} (Part {part_num})" if title else f"Chapter {len(chapters)+1}", "\n\n".join(chunk))
                    part_num += 1
                    chunk, chunk_len = [], 0
                for sub in _split_sentences_to_limit(block, max_chars):
                    emit(f"{title} (Part {part_num})" if title else f"Chapter {len(chapters)+1}", sub)
                    part_num += 1
                continue
            if chunk and chunk_len + len(block) + 2 > max_chars:
                emit(f"{title} (Part {part_num})" if title else f"Chapter {len(chapters)+1}", "\n\n".join(chunk))
                part_num += 1
                chunk, chunk_len = [block], len(block)
            else:
                chunk.append(block)
                chunk_len += len(block) + (2 if chunk_len else 0)
        if chunk:
            suffix = f" (Part {part_num})" if title and part_num > 1 else ""
            emit((title + suffix) if title else f"Chapter {len(chapters)+1}", "\n\n".join(chunk))
    return chapters


def _split_blocks(text):
    blocks = []
    buf = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
        elif _SCENE_HEADING.match(stripped) and buf:
            blocks.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def _split_sentences_to_limit(text, limit):
    pieces = [s.strip() for s in re.split(r"(?<=[。！？!?])|(?<=\.)\s+", text) if s.strip()]
    out, buf, size = [], [], 0
    for piece in pieces:
        if len(piece) > limit:
            if buf:
                out.append(" ".join(buf))
                buf, size = [], 0
            for i in range(0, len(piece), limit):
                out.append(piece[i:i + limit])
            continue
        if buf and size + len(piece) + 1 > limit:
            out.append(" ".join(buf))
            buf, size = [piece], len(piece)
        else:
            buf.append(piece)
            size += len(piece) + (1 if size else 0)
    if buf:
        out.append(" ".join(buf))
    return out


def extract_atomic_beats(script_text, max_beats=160):
    """Break a script/chapter into small atomic visual beats (1 clear action/angle per beat)."""
    text = str(script_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks = _split_blocks(text)
    beats = []
    current_heading = ""
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if _SCENE_HEADING.match(lines[0]):
            current_heading = lines[0]
            body = " ".join(lines[1:]).strip()
            if not body:
                continue
        else:
            body = " ".join(lines).strip()
        # Split dense paragraphs into small visual beats (1–2 sentences each, ~120–220 chars).
        sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])|(?<=\.)\s+", body) if s.strip()]
        buf, buf_len = [], 0
        for sentence in sentences:
            if buf and (buf_len + len(sentence) > 180 or len(buf) >= 2):
                beats.append(_make_beat(current_heading, " ".join(buf)))
                buf, buf_len = [sentence], len(sentence)
            else:
                buf.append(sentence)
                buf_len += len(sentence) + (1 if buf_len else 0)
        if buf:
            beats.append(_make_beat(current_heading, " ".join(buf)))
    if not beats:
        beats = [_make_beat("", text[:300])]
    # Merge adjacent beats smoothly if the chapter exceeds the 160-shot ceiling.
    while len(beats) > max_beats:
        merged = []
        i = 0
        while i < len(beats):
            if i + 1 < len(beats) and len(merged) + (len(beats) - i) > max_beats:
                a, b = beats[i], beats[i + 1]
                merged.append({
                    "heading": a["heading"] or b["heading"],
                    "text": (a["text"] + " " + b["text"]).strip()[:480],
                    "seconds": min(8.0, round(a["seconds"] + b["seconds"], 2)),
                })
                i += 2
            else:
                merged.append(beats[i])
                i += 1
        beats = merged
    return beats


def _make_beat(heading, text):
    # Estimate natural shot duration (2.5–6.0s) based on visual/action complexity.
    length = len(text)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    effective = length + cjk  # CJK carries more narrative density per character.
    seconds = max(2.5, min(6.0, round(2.2 + effective / 65.0, 2)))
    return {"heading": heading[:120], "text": text[:360], "seconds": seconds}


def atomic_slots_for_script(script_text, target_seconds=None, fps=24):
    """Create timed, script-anchored atomic slots for a chapter/script."""
    beats = extract_atomic_beats(script_text, max_beats=160)
    if not beats:
        return []
    if target_seconds is not None:
        total_frames = round(float(target_seconds) * fps)
        # Ensure beat count fits within [1s, 8s] per shot for the requested running time.
        min_shots = max(1, math.ceil(total_frames / (8 * fps)))
        max_shots = min(160, max(1, total_frames // fps))
        if len(beats) > max_shots:
            beats = extract_atomic_beats(script_text, max_beats=max_shots)
        elif len(beats) < min_shots:
            # Subdivide the longest beats so every slot stays within 8s.
            while len(beats) < min_shots:
                idx = max(range(len(beats)), key=lambda i: beats[i]["seconds"])
                b = beats[idx]
                half = round(b["seconds"] / 2, 2)
                beats[idx:idx + 1] = [
                    {**b, "seconds": max(1.0, half), "part_note": "Part 1 of 2"},
                    {**b, "seconds": max(1.0, b["seconds"] - half), "part_note": "Part 2 of 2"},
                ]
        weights = [max(1.0, b["seconds"]) for b in beats]
        total_weight = sum(weights)
        lengths = [max(fps, min(8 * fps, round(total_frames * w / total_weight))) for w in weights]
        while sum(lengths) != total_frames:
            step = 1 if sum(lengths) < total_frames else -1
            changed = False
            for i in range(len(lengths)):
                if sum(lengths) == total_frames:
                    break
                if fps <= lengths[i] + step <= 8 * fps:
                    lengths[i] += step
                    changed = True
            if not changed:
                break
    else:
        lengths = [max(fps, min(8 * fps, round(b["seconds"] * fps))) for b in beats]
        total_frames = sum(lengths)
        if total_frames > 960 * fps:
            scale = (960 * fps) / total_frames
            lengths = [max(fps, min(8 * fps, round(n * scale))) for n in lengths]
    slots = []
    cursor = 0
    for i, (beat, frames) in enumerate(zip(beats, lengths)):
        excerpt = (f"[{beat['heading']}] " if beat["heading"] else "") + beat["text"]
        if beat.get("part_note"):
            excerpt += f" ({beat['part_note']})"
        slots.append({
            "id": f"shot_{i+1:03d}",
            "start": cursor / fps,
            "duration": frames / fps,
            "script_excerpt": excerpt[:420],
        })
        cursor += frames
    return slots


def build_chapter_handoff(project):
    """Extract an end-of-chapter continuity ledger to carry into the next chapter."""
    shots = project.get("shots") or []
    rows = project.get("storyline") or []
    assets = project.get("assets") or {}
    last_shot = shots[-1] if shots else None
    last_row = rows[-1] if rows else None
    if not last_shot and not last_row:
        return None

    outgoing = copy.deepcopy(last_shot.get("outgoing")) if last_shot and isinstance(last_shot.get("outgoing"), dict) else None
    last_plan = copy.deepcopy(
        (last_shot or {}).get("scene_plan")
        or (last_row or {}).get("scene_plan")
        or empty_scene_plan()
    )
    location_id = (outgoing or {}).get("location_id") or (last_row or {}).get("location_id") or ""
    cast_ids = list((outgoing or {}).get("cast") or (last_row or {}).get("cast") or [])
    prop_ids = list((outgoing or {}).get("held_props", {}).keys())

    def name_of(asset_id):
        return (assets.get(asset_id) or {}).get("name") or asset_id

    script_info = project.get("script") or {}
    active_chapter = script_info.get("active_chapter", 1)
    summary = (last_row or {}).get("summary") or (last_shot or {}).get("motion_prompt", "")[:240]

    notes = []
    if location_id:
        notes.append(f"Ending location: {name_of(location_id)}")
    if cast_ids:
        notes.append("Ending cast: " + ", ".join(name_of(c) for c in cast_ids))
    if outgoing and outgoing.get("outfits"):
        notes.append("Outfits: " + "; ".join(f"{name_of(k)}={v}" for k, v in outgoing["outfits"].items()))
    if outgoing and outgoing.get("positions"):
        notes.append("Positions: " + "; ".join(f"{name_of(k)}={v}" for k, v in outgoing["positions"].items()))
    if outgoing and outgoing.get("held_props"):
        notes.append("Held props: " + "; ".join(f"{name_of(k)}={v}" for k, v in outgoing["held_props"].items()))
    if last_plan.get("look"):
        notes.append("Visual look: " + last_plan["look"])
    if last_plan.get("atmosphere"):
        notes.append("Atmosphere: " + last_plan["atmosphere"])
    if last_plan.get("continuity"):
        notes.append("Exit continuity: " + last_plan["continuity"])

    return {
        "from_project_id": project.get("id", ""),
        "from_title": project.get("title", ""),
        "chapter_index": active_chapter,
        "last_shot_id": (last_shot or last_row or {}).get("id", ""),
        "last_summary": summary[:320],
        "outgoing_state": outgoing,
        "last_scene_plan": last_plan,
        "location_name": name_of(location_id) if location_id else "",
        "cast_names": [name_of(c) for c in cast_ids],
        "prop_names": [name_of(p) for p in prop_ids],
        "style": project.get("style", ""),
        "continuity_note": " | ".join(notes)[:1500],
    }


def format_handoff_context(handoff):
    """Format an incoming chapter handoff cleanly for planner context."""
    if not isinstance(handoff, dict):
        return None
    result = {}
    for key in ("from_title", "chapter_index", "last_summary", "location_name", "cast_names", "continuity_note", "outgoing_state", "last_scene_plan"):
        if handoff.get(key):
            result[key] = copy.deepcopy(handoff[key])
    return result or None
