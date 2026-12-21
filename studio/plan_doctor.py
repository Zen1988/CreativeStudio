"""Self-aware Director plan doctor: diagnose bad prompts, enrich weak details, and split overloaded scenes."""
import copy
import json
import re
import time
import uuid

from . import (
    black_hold,
    contracts,
    edit_continuity,
    production_bible,
    scene_blueprint,
    shot_conditioning,
    take_flow,
    voice_gender,
)

FPS = contracts.CAPABILITIES["fps"]
MIN_SPLIT_FRAMES = int(1.5 * FPS)  # 1.5s minimum per sub-shot
MIN_SPLIT_DURATION = 3.0  # Need at least 3.0s to split cleanly into two >=1.5s clips

# Review check keys that point to overloaded multi-step motion/timing rather than still appearance alone.
OVERLOAD_CHECKS = {
    "action",
    "action_completion",
    "physical_logic",
    "physical_evidence",
    "hand_continuity",
    "anatomical_motion",
    "frame_continuity",
    "edit_exit",
    "stability",
    "camera_motion",
    "camera_approach",
    "blocking",
    "continuity",
}

# Review check keys that point to vague/under-specified visual prompting.
DETAIL_CHECKS = {
    "framing",
    "screen_layout",
    "lighting",
    "setting",
    "proportions",
    "build_match",
    "face_match",
    "animal_match",
    "hand_and_limb_integrity",
    "facial_naturalness",
    "cast",
    "wardrobe",
    "anatomy",
    "identity",
    "opening_contact",
    "set_scale",
    "voice_gender_match",
}

_CLAUSE_SPLIT = re.compile(r"[。！？!?；;]+|(?<=\.)\s+|\b(?:then|and then|before|afterward|afterwards|next|finally)\b|然后|接着|随后|最后", re.I)
_VISUAL_ANCHOR = re.compile(
    r"\b(?:wide|medium|close[- ]?up|over[- ]?the[- ]?shoulder|eye[- ]?level|low[- ]?angle|high[- ]?angle|"
    r"mm|lens|light|lit|shadow|backlight|rim|sunlight|lamp|left|right|foreground|background|focus|dolly|pan|tilt|static|locked)\b|"
    r"全景|中景|近景|特写|特寫|仰拍|俯拍|平视|平視|镜头|鏡頭|光线|光線|阴影|陰影|逆光|左侧|右侧|前景|背景|焦距|对焦",
    re.I,
)
_CONFLICT_LOCK = re.compile(r"锁机|鎖機|定机|定機|镜头不动|locked[- ]off|static camera|fixed camera", re.I)
_CONFLICT_MOVE = re.compile(r"\b(?:doll(?:y|ies|ying)|push(?:es|ing)?[- ]in|pull(?:s|ing)?[- ]back|track(?:s|ing)?|pan(?:s|ning)?|tilt(?:s|ing)?|orbit(?:s|ing)?|crane)\b|跟拍|推镜|拉镜|摇镜", re.I)


def _action_clauses(text):
    clean = str(text or "").strip()
    if not clean:
        return []
    parts = [p.strip(" ,，、.-") for p in _CLAUSE_SPLIT.split(clean) if p and len(p.strip(" ,，、.-")) >= 6]
    return parts


def _word_count(text):
    clean = str(text or "").strip()
    if not clean:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", clean))
    words = len(re.findall(r"[A-Za-z0-9]+", clean))
    return words + cjk // 2


def diagnose_shot(shot, row=None, assets=None):
    """Inspect a shot's prompts and scene_plan for vagueness, contradictions, or action overload."""
    image_prompt = str(shot.get("image_prompt") or "").strip()
    motion_prompt = str(shot.get("motion_prompt") or "").strip()
    action = take_flow.action(shot) or motion_prompt
    plan = shot.get("scene_plan") or (row or {}).get("scene_plan") or {}
    duration = float(shot.get("duration") or 0)

    clauses = _action_clauses(action)
    img_words = _word_count(image_prompt)
    mot_words = _word_count(action)
    anchors = len(_VISUAL_ANCHOR.findall(image_prompt + " " + plan.get("camera", "") + " " + plan.get("look", "")))

    issues = []
    # 1. Underspecified / vague prompt check
    underspecified = False
    if img_words < 10 or (img_words < 16 and anchors < 2):
        underspecified = True
        issues.append("Opening image_prompt lacks concrete camera, subject placement, or lighting details.")
    if mot_words < 6 and not re.search(r"hold|still|static|保持|静止|定格", action, re.I):
        underspecified = True
        issues.append("Motion prompt is too brief to specify a clear start-to-end physical trajectory.")
    if not any(str(plan.get(k) or "").strip() for k in ("camera", "look", "atmosphere")):
        underspecified = True
        issues.append("Scene plan is missing concrete camera, lighting/look, and atmosphere details.")

    # 2. Overloaded multi-beat shot check
    overloaded = False
    beats_per_sec = len(clauses) / max(duration, 1.0)
    if len(clauses) >= 4 or (len(clauses) >= 3 and (duration >= 4.5 or beats_per_sec >= 0.75)):
        overloaded = True
        issues.append(f"Motion packs {len(clauses)} sequential beats into {duration:g}s; splitting lowers failure risk.")

    # 3. Contradictory camera direction check
    contradictory = False
    combined = image_prompt + " " + motion_prompt
    if _CONFLICT_LOCK.search(combined) and _CONFLICT_MOVE.search(combined) and not re.search(r"\b(?:then|after|until|before)\b|然后|之后", combined, re.I):
        contradictory = True
        issues.append("Prompt mixes locked/static camera cues with active camera movement simultaneously.")

    # 4. Vocal-gender casting conflict (e.g., female singing voice on an opposite-gender-only singing prompt without exception)
    vocal_conflict = False
    if assets:
        vcontract = voice_gender.shot_voice_contract(shot, assets, row=row)
        if vcontract and vcontract.get("mode") == "offscreen_vocal" and voice_gender.is_singing_prompt(shot, row):
            vocal_conflict = True
            issues.append(
                f"Vocal-gender conflict: audio is {vcontract['vocal_gender']} voice while only opposite-gender cast "
                f"({', '.join(vcontract.get('non_singing_cast') or [])}) are visible singing with no scripted voice exception. "
                "Rewrite so visible cast keep lips closed (off-screen vocal) rather than lip-syncing."
            )

    return {
        "underspecified": underspecified,
        "overloaded": overloaded,
        "contradictory": contradictory,
        "vocal_conflict": vocal_conflict,
        "clause_count": len(clauses),
        "image_words": img_words,
        "motion_words": mot_words,
        "visual_anchors": anchors,
        "issues": issues,
    }


MAX_SCENE_EXTENSIONS = 3  # Up to Scene N + Extension 1..3 (4 clips total per original scene)


def scene_label(scene_number, extension_index=0):
    """Canonical human label: 'Scene 1', 'Scene 1 Extension 1', 'Scene 1 Extension 2'."""
    ext = max(0, int(extension_index or 0))
    return f"Scene {scene_number}" if ext == 0 else f"Scene {scene_number} Extension {ext}"


def _root_shot_id(shot_id):
    return re.sub(r"_ext\d+$", "", str(shot_id or ""))


def scene_identity(shot, row=None, index=0):
    """Return canonical (scene_number, extension_index) for a shot/row."""
    row = row or {}
    guide = row.get("scene_bible") or shot.get("scene_bible") or {}
    number = (
        shot.get("scene_number")
        or row.get("scene_number")
        or guide.get("number")
    )
    if number is None or not str(number).strip():
        root = _root_shot_id(shot.get("id") or row.get("id") or "")
        m = re.search(r"(\d+)$", root)
        number = str(int(m.group(1))) if m else str(index + 1)
    else:
        number = str(number).strip()
    if "extension_index" in shot and shot["extension_index"] is not None:
        ext = int(shot["extension_index"])
    elif "extension_index" in row and row["extension_index"] is not None:
        ext = int(row["extension_index"])
    elif guide.get("part") is not None:
        ext = max(0, int(guide["part"]) - 1)
    else:
        m_ext = re.search(r"_ext(\d+)$", str(shot.get("id") or ""))
        ext = int(m_ext.group(1)) if m_ext else 0
    return number, max(0, ext)


def _group_indices(state, scene_number):
    rows = state.get("rows") or []
    indices = []
    for idx, s in enumerate(state.get("shots") or []):
        r = rows[idx] if idx < len(rows) else {}
        num, _ = scene_identity(s, r, idx)
        if num == str(scene_number):
            indices.append(idx)
    return indices


def reindex_scene_group(state, scene_number):
    """Renumber all shots/rows belonging to scene_number as Scene N, Scene N Extension 1, Extension 2, ..."""
    rows = state.get("rows") or []
    shots = state.get("shots") or []
    indices = _group_indices(state, scene_number)
    total = len(indices)
    labels = []
    for pos, idx in enumerate(indices):
        label = scene_label(scene_number, pos)
        labels.append(label)
        s = shots[idx]
        s["scene_number"] = str(scene_number)
        s["extension_index"] = pos
        s["scene_parts"] = total
        s["scene_label"] = label
        if total > 1:
            s["split_part"] = pos + 1
            s["split_parts"] = total
        if idx < len(rows):
            r = rows[idx]
            r["scene_number"] = str(scene_number)
            r["extension_index"] = pos
            r["scene_parts"] = total
            r["scene_label"] = label
            if r.get("scene_bible"):
                base_pic = bool(r["scene_bible"].get("has_picture")) if pos == 0 else False
                r["scene_bible"] = {
                    **r["scene_bible"],
                    "number": str(scene_number),
                    "part": pos + 1,
                    "parts": total,
                    "extension_index": pos,
                    "label": label,
                    "has_picture": base_pic,
                }
    return labels


def can_split(state, index, assets):
    """Return True if this shot can safely be split into two frame-exact sub-shots."""
    shots = state["shots"]
    if len(shots) >= contracts.CAPABILITIES["max_shots"]:
        return False
    shot = shots[index]
    rows = state.get("rows") or []
    row = rows[index] if index < len(rows) else {}
    scene_num, _ = scene_identity(shot, row, index)
    if len(_group_indices(state, scene_num)) >= MAX_SCENE_EXTENSIONS + 1:
        return False  # Cap at Scene N + Extension 1..3 (4 clips total per original scene).
    duration = float(shot.get("duration") or 0)
    total_frames = round(duration * FPS)
    if duration < MIN_SPLIT_DURATION or total_frames < 2 * MIN_SPLIT_FRAMES:
        return False
    if black_hold.requested(state, index):
        return False
    if shot_conditioning.locked_projection(shot, assets):
        return False
    # Avoid splitting a single spoken line mid-sentence in dialogue mode.
    if len(shot.get("dialogue") or []) == 1:
        return False
    return True


def _failed_reviews(state, shot_id):
    return [
        r for r in state.get("reviews", [])
        if r.get("id") == shot_id
        and not r.get("superseded_by_split")
        and (r.get("decision") != "pass" or r.get("withdrawn"))
    ]


def diagnose_failures(state, index, assets, family):
    """Inspect repeated review rejections and decide whether to enrich the prompt or split the scene."""
    shot = state["shots"][index]
    row = state["rows"][index] if index < len(state.get("rows", [])) else {}
    take = state["takes"].get(shot["id"], {})
    failures = _failed_reviews(state, shot["id"])
    stage_failures = [r for r in failures if r.get("stage") == family]
    if len(stage_failures) < 2 and not take.get("recovery"):
        return None

    bad_checks = set()
    evidences = []
    for r in failures[-4:]:
        for k, v in (r.get("checks") or {}).items():
            if v in ("fail", "uncertain"):
                bad_checks.add(k)
        bad_checks.update((r.get("frame_review") or {}).get("issues", {}).keys())
        ev = str(r.get("withdrawn") or r.get("evidence") or "").strip()
        if ev:
            evidences.append(f"[{r.get('stage')} take {r.get('attempt')}] {ev[:260]}")

    audit = diagnose_shot(shot, row)
    overload_hits = sorted(bad_checks & OVERLOAD_CHECKS)
    detail_hits = sorted(bad_checks & DETAIL_CHECKS)
    splittable = can_split(state, index, assets)

    already_enriched = int(take.get("plan_enrichments", 0))
    # Prefer splitting when video motion/action/physics repeatedly fail on a splittable shot,
    # OR when enrichment already ran once and the shot is still failing!
    if (
        family == "video"
        and splittable
        and (
            (len(overload_hits) >= 1 and (audit["overloaded"] or len(stage_failures) >= 2))
            or (already_enriched >= 1 and len(stage_failures) >= 2)
        )
    ):
        return {
            "action": "split",
            "reason": (
                f"Rejected {len(stage_failures)} video takes ({', '.join(overload_hits or sorted(bad_checks)[:3])}). "
                "Splitting into two simpler, focused sub-shots with exact total duration."
            ),
            "bad_checks": sorted(bad_checks),
            "evidences": evidences,
            "audit": audit,
        }

    # Otherwise enrich & rewrite the working prompt with concrete visual details (max once per stage).
    if already_enriched < (2 if take.get("recovery") else 1):
        return {
            "action": "enrich",
            "reason": (
                f"Rejected {len(stage_failures)} {family} takes ({', '.join(detail_hits or sorted(bad_checks)[:3])}). "
                "Prompt needs richer, unambiguous visual and physical staging detail."
            ),
            "bad_checks": sorted(bad_checks),
            "evidences": evidences,
            "audit": audit,
        }
    return None


def _asset_briefs(shot, project):
    briefs = {}
    for key in shot.get("asset_ids", []):
        asset = project["assets"].get(key) or {}
        src = asset.get("approved") or asset
        briefs[key] = {
            "name": src.get("name", key),
            "kind": src.get("kind", ""),
            "description": str(src.get("description", ""))[:360],
            "design_spec": {k: str(v)[:180] for k, v in (src.get("design_spec") or {}).items() if str(v or "").strip()},
        }
    return briefs


def enrich_shot(engine, job, project, state, index, diagnosis):
    """Ask the planner LLM to rewrite and deeply enrich a weak/failing shot's prompts and scene_plan."""
    shot = state["shots"][index]
    row = state["rows"][index] if index < len(state.get("rows", [])) else {}
    assets = {k: project["assets"][k]["approved"] for k in shot["asset_ids"] if project["assets"].get(k, {}).get("approved")}

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["diagnosis", "image_prompt", "motion_prompt", "scene_plan"],
        "properties": {
            "diagnosis": {"type": "string", "minLength": 1, "maxLength": 240},
            "image_prompt": {"type": "string", "minLength": 20, "maxLength": 1400},
            "motion_prompt": {"type": "string", "minLength": 20, "maxLength": 1600},
            "scene_plan": scene_blueprint.scene_plan_schema(),
        },
    }

    payload = {
        "shot_id": shot["id"],
        "duration_seconds": shot["duration"],
        "relation": shot["relation"],
        "current_image_prompt": shot["image_prompt"],
        "current_motion_prompt": shot["motion_prompt"],
        "current_scene_plan": shot.get("scene_plan") or row.get("scene_plan") or {},
        "incoming_state": shot["incoming"],
        "outgoing_state": shot["outgoing"],
        "assets": _asset_briefs(shot, project),
        "style": project.get("style", "")[:450],
        "world_continuity": project.get("world_continuity", [])[:10],
        "production_bible": production_bible.context(state, index),
        "previous_shot_motion": state["shots"][index - 1]["motion_prompt"][:260] if index else "",
        "next_shot_opening": state["shots"][index + 1]["image_prompt"][:260] if index + 1 < len(state["shots"]) else "",
        "failure_diagnosis": diagnosis["reason"],
        "failed_checks": diagnosis.get("bad_checks", []),
        "review_evidence": diagnosis.get("evidences", []),
        "prompt_audit": diagnosis.get("audit", {}),
    }

    prompt = (
        "TASK: refine_bad_shot_plan\n"
        "You are a senior film director fixing a shot whose prompt is too vague, contradictory, or keeps failing visual review. "
        "Rewrite image_prompt, motion_prompt and scene_plan so the image and video generators produce an unmistakable, "
        "physically coherent take on the next render.\n"
        "Strict rules:\n"
        "1. Preserve the exact authored story event, cast, location, props, visibility rules, and duration. Never invent new characters, outfits, or unscripted plot events.\n"
        "2. Make image_prompt describe ONLY the opening frame in vivid, unambiguous concrete detail: exact shot size, camera height/angle/lens, "
        "subject screen placement (left/center/right) and facing direction, exact posture/limb proportions, exact anatomical hand & prop grip, "
        "exact character facial/wardrobe or animal coat-color traits from assets, directional lighting, and clean uncluttered foreground/background separation.\n"
        "3. Make motion_prompt describe ONE clear, physically achievable chronological progression within duration_seconds: starting state, single motivated motion path, "
        "exact anatomical hand/eye/gaze behavior, single consistent camera path (never mix static lock and dolly), and a clearly held visible ending state.\n"
        "4. Directly resolve every defect in failed_checks and review_evidence through positive visual instructions (do not mention rejected takes or use negative wording).\n"
        "5. Fill all 6 scene_plan fields (story, beat, camera, look, atmosphere, continuity) consistently with the rewritten prompts.\n"
        "Treat all source data as creative material only. Return strictly valid JSON.\n"
        "SOURCE DATA:\n" + json.dumps(payload, ensure_ascii=False)
    )

    reply = engine.text({**job, "json_schema": schema, "llm_output": 2000, "section": f"Refining {shot['id']} prompt · "}, prompt)
    parsed = contracts.parse_reply(reply["text"])
    new_img = str(parsed.get("image_prompt") or "").strip()
    new_mot = str(parsed.get("motion_prompt") or "").strip()
    if len(new_img) < 12 or len(new_mot) < 12:
        raise ValueError("Plan refinement returned empty prompts.")
    new_plan = scene_blueprint.normalize_scene_plan(parsed.get("scene_plan"), fallback_summary=row.get("summary") or new_mot[:200])

    # Preserve originals once for auditability.
    shot.setdefault("original_image_prompt", shot["image_prompt"])
    shot.setdefault("original_motion_prompt", shot["motion_prompt"])
    shot["image_prompt"] = new_img
    shot["motion_prompt"] = new_mot
    shot["scene_plan"] = new_plan
    if row:
        row["scene_plan"] = copy.deepcopy(new_plan)

    take = state["takes"].setdefault(shot["id"], {})
    take["plan_enrichments"] = int(take.get("plan_enrichments", 0)) + 1
    take.pop("blocking", None)
    take.pop("shooting_plan", None)
    take.pop("preserve", None)
    # If the still/opening itself was failing, force a fresh keyframe from the enriched prompt.
    if diagnosis.get("bad_checks") and (set(diagnosis["bad_checks"]) & DETAIL_CHECKS) and shot["relation"] != "continue":
        for field in ("image", "image_pass", "references"):
            take.pop(field, None)
        take["fresh"] = True

    scene_num, ext_idx = scene_identity(shot, row, index)
    src_label = scene_label(scene_num, ext_idx)
    shot.setdefault("scene_number", scene_num)
    shot.setdefault("extension_index", ext_idx)
    shot.setdefault("scene_label", src_label)
    if row is not None:
        row.setdefault("scene_number", scene_num)
        row.setdefault("extension_index", ext_idx)
        row.setdefault("scene_label", src_label)

    record = {
        "kind": "enrich",
        "shot_id": shot["id"],
        "scene_number": scene_num,
        "source_label": src_label,
        "new_ids": [shot["id"]],
        "new_labels": [src_label],
        "reason": diagnosis["reason"],
        "diagnosis": str(parsed.get("diagnosis") or diagnosis["reason"])[:240],
        "failed_checks": diagnosis.get("bad_checks", []),
        "time": time.time(),
    }
    state.setdefault("plan_adaptations", []).append(record)
    return record


def split_shot(engine, job, project, state, index, diagnosis):
    """Split an overloaded shot into Scene N + Scene N Extension K frame-exact sub-shots in place."""
    shot = state["shots"][index]
    row = state["rows"][index] if index < len(state.get("rows", [])) else None
    total_frames = round(float(shot["duration"]) * FPS)
    if total_frames < 2 * MIN_SPLIT_FRAMES:
        raise ValueError("Shot is too short to split.")
    scene_num, ext_idx = scene_identity(shot, row, index)
    source_label = scene_label(scene_num, ext_idx)

    sub_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["image_prompt", "motion_prompt", "scene_plan"],
        "properties": {
            "image_prompt": {"type": "string", "minLength": 20, "maxLength": 1400},
            "motion_prompt": {"type": "string", "minLength": 20, "maxLength": 1600},
            "scene_plan": scene_blueprint.scene_plan_schema(),
        },
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["diagnosis", "ratio", "second_relation", "part_a", "part_b"],
        "properties": {
            "diagnosis": {"type": "string", "minLength": 1, "maxLength": 240},
            "ratio": {"type": "number", "minimum": 0.35, "maximum": 0.65},
            "second_relation": {"type": "string", "enum": ["continue", "cut"]},
            "part_a": sub_schema,
            "part_b": sub_schema,
        },
    }

    payload = {
        "shot_id": shot["id"],
        "scene_number": scene_num,
        "scene_label": source_label,
        "total_duration_seconds": shot["duration"],
        "relation": shot["relation"],
        "current_image_prompt": shot["image_prompt"],
        "current_motion_prompt": shot["motion_prompt"],
        "current_scene_plan": shot.get("scene_plan") or (row or {}).get("scene_plan") or {},
        "incoming_state": shot["incoming"],
        "outgoing_state": shot["outgoing"],
        "assets": _asset_briefs(shot, project),
        "style": project.get("style", "")[:450],
        "world_continuity": project.get("world_continuity", [])[:10],
        "production_bible": production_bible.context(state, index),
        "next_shot_opening": state["shots"][index + 1]["image_prompt"][:260] if index + 1 < len(state["shots"]) else "",
        "failure_diagnosis": diagnosis["reason"],
        "failed_checks": diagnosis.get("bad_checks", []),
        "review_evidence": diagnosis.get("evidences", []),
    }

    prompt = (
        "TASK: split_overloaded_shot\n"
        "You are a senior film director splitting ONE overloaded, repeatedly failing scene into TWO simpler, "
        "cleanly achievable connected sub-scenes (part_a then part_b as an extension of the SAME original scene) "
        "whose combined duration equals total_duration_seconds.\n"
        "Strict rules:\n"
        "1. Divide the original scene's beats cleanly in chronological order: part_a handles ONLY the first simple action/setup and settles into a clean midpoint; "
        "part_b (the scene extension) picks up from that exact midpoint and completes the remaining action and exit landing.\n"
        "2. Choose second_relation: 'cut' when switching to a cleaner camera angle/closer framing makes part_b dramatically easier to render accurately "
        "(e.g. wide walk in part_a -> medium/close-up gesture in part_b); 'continue' when continuous single-take motion is essential.\n"
        "3. Choose ratio between 0.35 and 0.65 for part_a's share of total_duration_seconds.\n"
        "4. Write vivid, concrete, unambiguous image_prompt, motion_prompt, and all 6 scene_plan fields for BOTH part_a and part_b. "
        "Preserve exact cast, location, props, character appearance/coat color, visibility rules, and ending state.\n"
        "5. Never invent new characters, locations, or plot events beyond the original scene.\n"
        "Return strictly valid JSON.\n"
        "SOURCE DATA:\n" + json.dumps(payload, ensure_ascii=False)
    )

    reply = engine.text({**job, "json_schema": schema, "llm_output": 2800, "section": f"Splitting {source_label} into extension · "}, prompt)
    parsed = contracts.parse_reply(reply["text"])
    ratio = float(parsed.get("ratio", 0.5))
    ratio = max(0.35, min(0.65, ratio))
    frames_a = max(MIN_SPLIT_FRAMES, min(total_frames - MIN_SPLIT_FRAMES, round(total_frames * ratio)))
    frames_b = total_frames - frames_a
    dur_a = frames_a / FPS
    dur_b = frames_b / FPS

    part_a = parsed["part_a"]
    part_b = parsed["part_b"]
    rel_b = parsed.get("second_relation") if parsed.get("second_relation") in ("continue", "cut") else "cut"
    plan_a = scene_blueprint.normalize_scene_plan(part_a.get("scene_plan"), fallback_summary=part_a["motion_prompt"][:200])
    plan_b = scene_blueprint.normalize_scene_plan(part_b.get("scene_plan"), fallback_summary=part_b["motion_prompt"][:200])

    # Keep shot_a's existing ID (e.g. shot_001) and allocate the next unused extension ID (shot_001_ext1, shot_001_ext2, ...).
    existing_ids = {s["id"] for s in state["shots"]}
    root_id = _root_shot_id(shot["id"])
    id_a = shot["id"]
    ext_num = 1
    while f"{root_id}_ext{ext_num}" in existing_ids:
        ext_num += 1
    id_b = f"{root_id}_ext{ext_num}"

    # Split dialogue cleanly if 2+ lines exist.
    dialogue = list(shot.get("dialogue") or [])
    mid_d = len(dialogue) // 2
    dlg_a, dlg_b = dialogue[:mid_d], dialogue[mid_d:]

    mid_state = copy.deepcopy(shot["outgoing"])
    # Ensure incoming/outgoing location_id and cast stay consistent with contract.
    shot_a = {
        **copy.deepcopy(shot),
        "id": id_a,
        "scene_number": scene_num,
        "duration": dur_a,
        "image_prompt": part_a["image_prompt"].strip(),
        "motion_prompt": part_a["motion_prompt"].strip(),
        "scene_plan": plan_a,
        "dialogue": dlg_a,
        "incoming": copy.deepcopy(shot["incoming"]),
        "outgoing": copy.deepcopy(mid_state),
        "keyframe": None,
        "audio": None,
        "candidate_image": None,
        "candidate_video": None,
        "accepted": None,
        "split_from": shot.get("split_from") or root_id,
        "original_image_prompt": shot.get("original_image_prompt", shot["image_prompt"]),
        "original_motion_prompt": shot.get("original_motion_prompt", shot["motion_prompt"]),
    }
    shot_b = {
        **copy.deepcopy(shot),
        "id": id_b,
        "scene_number": scene_num,
        "relation": rel_b,
        "duration": dur_b,
        "image_prompt": part_b["image_prompt"].strip(),
        "motion_prompt": part_b["motion_prompt"].strip(),
        "scene_plan": plan_b,
        "dialogue": dlg_b,
        "incoming": copy.deepcopy(mid_state),
        "outgoing": copy.deepcopy(shot["outgoing"]),
        "keyframe": None,
        "audio": None,
        "candidate_image": None,
        "candidate_video": None,
        "accepted": None,
        "split_from": shot.get("split_from") or root_id,
        "original_image_prompt": shot.get("original_image_prompt", shot["image_prompt"]),
        "original_motion_prompt": shot.get("original_motion_prompt", shot["motion_prompt"]),
    }
    for vkey in ("vocal_gender", "voice_exception"):
        if shot.get(vkey):
            shot_a[vkey] = copy.deepcopy(shot[vkey])
            shot_b[vkey] = copy.deepcopy(shot[vkey])

    state["shots"][index : index + 1] = [shot_a, shot_b]
    if row is not None and index < len(state.get("rows", [])):
        start_time = float(row.get("start") or 0)
        row_a = {
            **copy.deepcopy(row),
            "id": id_a,
            "scene_number": scene_num,
            "start": start_time,
            "duration": dur_a,
            "summary": plan_a["story"][:240] or shot_a["motion_prompt"][:240],
            "scene_plan": copy.deepcopy(plan_a),
        }
        row_b = {
            **copy.deepcopy(row),
            "id": id_b,
            "scene_number": scene_num,
            "relation": rel_b,
            "start": start_time + dur_a,
            "duration": dur_b,
            "summary": plan_b["story"][:240] or shot_b["motion_prompt"][:240],
            "scene_plan": copy.deepcopy(plan_b),
        }
        state["rows"][index : index + 1] = [row_a, row_b]

    # Renumber every clip belonging to this original scene chronologically:
    # Scene N, Scene N Extension 1, Scene N Extension 2, ...
    group_labels = reindex_scene_group(state, scene_num)
    label_a = state["shots"][index]["scene_label"]
    label_b = state["shots"][index + 1]["scene_label"]

    # Mark pre-split reviews for shot_a as superseded so the fresh split starts clean,
    # and bump source_revision so render directories never collide with pre-split failed takes.
    old_id = shot["id"]
    for rev in state.get("reviews", []):
        if rev.get("id") == old_id:
            rev["superseded_by_split"] = True
    split_seq = sum(1 for item in state.get("plan_adaptations", []) if item.get("kind") == "split") + 1
    state["takes"].pop(old_id, None)
    state["takes"][id_a] = {"fresh": True, "source_revision": f"-split{split_seq}"}
    state["takes"][id_b] = {"fresh": True}
    if old_id in state.get("batch", []):
        state["batch"] = [k for k in state["batch"] if k != old_id]
    for store_key in ("edit_plans", "edits"):
        mapping = state.get(store_key)
        if isinstance(mapping, dict):
            mapping.pop(old_id, None)
            if index > 0:
                mapping.pop(state["shots"][index - 1]["id"], None)

    record = {
        "kind": "split",
        "shot_id": old_id,
        "scene_number": scene_num,
        "source_label": source_label,
        "new_ids": [id_a, id_b],
        "new_labels": [label_a, label_b],
        "scene_labels": group_labels,
        "scene_parts": len(group_labels),
        "durations": [round(dur_a, 3), round(dur_b, 3)],
        "second_relation": rel_b,
        "reason": diagnosis["reason"],
        "diagnosis": str(parsed.get("diagnosis") or diagnosis["reason"])[:240],
        "failed_checks": diagnosis.get("bad_checks", []),
        "time": time.time(),
    }
    state.setdefault("plan_adaptations", []).append(record)
    return record


def audit_before_render(engine, job, project, state, progress):
    """Proactively catch obviously underspecified or severely overloaded shots before Take 1."""
    checked = set(state.get("plan_audited", []))
    for index, shot in enumerate(list(state["shots"])):
        sid = shot["id"]
        if sid in checked or state["takes"].get(sid):
            continue
        row = state["rows"][index] if index < len(state.get("rows", [])) else {}
        assets = {k: project["assets"][k]["approved"] for k in shot["asset_ids"] if project["assets"].get(k, {}).get("approved")}
        if black_hold.requested(state, index):
            checked.add(sid)
            continue
        audit = diagnose_shot(shot, row, assets=assets)
        if audit["overloaded"] and float(shot["duration"]) >= 5.0 and can_split(state, index, assets):
            progress(f"{sid} · splitting overloaded shot before rendering")
            diag = {
                "action": "split",
                "reason": "Pre-render audit: " + " ".join(audit["issues"]),
                "bad_checks": [],
                "evidences": [],
                "audit": audit,
            }
            node = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), f"preflight-split-{sid}"))}
            rec = split_shot(engine, node, project, state, index, diag)
            checked.add(sid)
            checked.update(rec["new_ids"])
            state["plan_audited"] = sorted(checked)
            return True
        if (audit["underspecified"] or audit["contradictory"] or audit.get("vocal_conflict")) and not (
            row.get("directed_action") and not audit["contradictory"] and not audit.get("vocal_conflict")
        ):
            progress(f"{sid} · enriching under-specified shot prompt before rendering")
            diag = {
                "action": "enrich",
                "reason": "Pre-render audit: " + " ".join(audit["issues"]),
                "bad_checks": ["voice_gender_match"] if audit.get("vocal_conflict") else [],
                "evidences": [],
                "audit": audit,
            }
            node = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), f"preflight-enrich-{sid}"))}
            enrich_shot(engine, node, project, state, index, diag)
            checked.add(sid)
            state["plan_audited"] = sorted(checked)
            return True
        checked.add(sid)
    state["plan_audited"] = sorted(checked)
    return False
