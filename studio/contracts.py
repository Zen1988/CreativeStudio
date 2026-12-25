"""Validate model plans before they can schedule generation."""

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict


KINDS = {"character", "location", "prop", "mechanism", "style"}
ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
STATE_KEYS = {"location_id", "cast", "outfits", "positions", "held_props", "mechanisms"}
CAPABILITIES = {
    "engine": "ltx_i2v_context_prototype", "fps": 24, "max_duration": 8,
    "min_duration": 1, "frame_multiple": 8, "frame_offset": 1,
    "image_references": 4, "multi_frame_context": True,
    "max_shots": 160,
    "context_frames": 9, "speech": "per-character local voice or imported WAV",
    "semantic_video_review": "human required", "native_audio_context": False,
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_reply(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        # A local model can emit literal line breaks in otherwise valid strings.
        # Normalize only raw JSON whitespace. Keep quotes, escapes and structural
        # errors subject to the strict decoder and the caller's schema checks.
        if not exc.msg.startswith("Invalid control character") or text[exc.pos] not in "\r\n\t":
            raise
        value = json.loads(re.sub(r"[\r\n\t]", " ", text))
    if not isinstance(value, dict):
        raise ValueError("Planner must return a JSON object.")
    return value


def require_id(value: Any) -> str:
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("Invalid entity or shot ID.")
    return value


def analysis(value: Dict[str, Any], source: str) -> Dict[str, Any]:
    value = copy.deepcopy(value)
    if set(value) != {"assets", "questions", "style"} or not isinstance(value["style"], str):
        raise ValueError("Analysis must contain assets, questions and style.")
    if not isinstance(value["assets"], list) or len(value["assets"]) > 40:
        raise ValueError("Analysis supports at most 40 assets.")
    seen = set()
    for asset in value["assets"]:
        if set(asset) != {"id", "name", "kind", "description", "suggestions", "evidence"}:
            raise ValueError("Asset fields: id, name, kind, description, suggestions, evidence.")
        require_id(asset["id"])
        if asset["id"] in seen or asset["kind"] not in KINDS:
            raise ValueError("Duplicate asset ID or unsupported kind.")
        seen.add(asset["id"])
        if any(not isinstance(asset[key], str) or len(asset[key]) > 6000 for key in ("name", "description", "suggestions")):
            raise ValueError("Invalid asset description.")
        if not asset["name"].strip() or not isinstance(asset["evidence"], list) or not asset["evidence"]:
            raise ValueError("Every asset needs a name and source evidence.")
        for index, quote in enumerate(asset["evidence"]):
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError(f"Evidence for {asset['name']} is not an exact source quote.")
            if quote not in source:
                # Model formatting may collapse spaces/newlines. Preserve the actual
                # source span, and never approximate words, punctuation, or case.
                pattern = r"\s+".join(re.escape(part) for part in re.split(r"\s+", quote.strip()))
                match = re.search(pattern, source)
                if match is None:
                    raise ValueError(f"Evidence for {asset['name']} is not an exact source quote. "
                                     "The planner changed source words; revise the extraction before generating assets.")
                asset["evidence"][index] = match.group()
    if not isinstance(value["questions"], list) or len(value["questions"]) > 20:
        raise ValueError("Questions must be a list of at most 20 entries.")
    question_ids = set()
    for question in value["questions"]:
        if set(question) != {"id", "asset_id", "text"}:
            raise ValueError("Question fields: id, asset_id, text.")
        require_id(question["id"])
        if question["id"] in question_ids or question["asset_id"] not in seen | {""}:
            raise ValueError("Duplicate question or unknown question asset.")
        if not isinstance(question["text"], str) or not question["text"].strip():
            raise ValueError("Question text is required.")
        question_ids.add(question["id"])
    return copy.deepcopy(value)


def plan(value: Dict[str, Any], assets: Dict[str, Any], capabilities: Dict[str, Any] = None) -> list:
    value = copy.deepcopy(value)
    capabilities = capabilities or CAPABILITIES
    if set(value) != {"shots"} or not isinstance(value["shots"], list) or not 1 <= len(value["shots"]) <= capabilities.get("max_shots", 160):
        raise ValueError("Plan must contain 1–160 shots; longer sequences require multiple productions.")
    previous = None
    seen = set()
    required = {"id", "relation", "duration", "asset_ids", "image_prompt", "motion_prompt", "dialogue", "incoming", "outgoing"}
    optional = {"scene_plan"}
    for shot in value["shots"]:
        if not required.issubset(shot) or set(shot) - (required | optional):
            raise ValueError("Shot fields do not match the contract.")
        if "scene_plan" in shot:
            from . import scene_blueprint
            shot["scene_plan"] = scene_blueprint.normalize_scene_plan(shot["scene_plan"])
        require_id(shot["id"])
        if shot["id"] in seen or shot["relation"] not in {"new_scene", "cut", "continue"}:
            raise ValueError("Duplicate shot or invalid relation.")
        seen.add(shot["id"])
        duration = shot["duration"]
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration):
            raise ValueError("Shot duration must be a finite number.")
        if not capabilities["min_duration"] <= duration <= capabilities["max_duration"]:
            raise ValueError("Shot duration exceeds this engine's tested planning range.")
        if shot["relation"] == "continue" and not capabilities.get("multi_frame_context"):
            raise ValueError("This adapter cannot continue using video context.")
        if not previous and shot["relation"] != "new_scene":
            raise ValueError("The first shot must establish a new_scene.")
        if not isinstance(shot["asset_ids"], list) or len(set(shot["asset_ids"])) != len(shot["asset_ids"]):
            raise ValueError("Shot assets must be unique IDs.")
        selected = set(shot["asset_ids"])
        # State IDs and reference IDs are redundant model output. Include an
        # explicitly named approved place rather than rejecting an omitted slot.
        for state in (shot.get("incoming"), shot.get("outgoing")):
            location = state.get("location_id") if isinstance(state, dict) else None
            if isinstance(location, str) and location in assets and assets[location]["kind"] == "location" and assets[location].get("approved") and location not in selected:
                shot["asset_ids"].append(location)
                selected.add(location)
        # Establishing a new scene does not mean it starts at an unknown place.
        # Repair only an absent incoming location with one explicitly selected,
        # approved location also named by the outgoing state. Never guess an ID.
        incoming, outgoing = shot.get("incoming"), shot.get("outgoing")
        if shot["relation"] == "new_scene" and isinstance(incoming, dict) and isinstance(outgoing, dict):
            locations = [key for key in selected if key in assets and assets[key]["kind"] == "location" and assets[key].get("approved")]
            if len(locations) == 1 and incoming.get("location_id") in {None, "", "none", "null"} and outgoing.get("location_id") == locations[0]:
                incoming["location_id"] = locations[0]
        for asset_id in selected:
            if asset_id not in assets or not assets[asset_id].get("approved"):
                raise ValueError(f"Shot uses unapproved/unknown asset: {asset_id}")
        image_count = sum(bool(assets[key]["approved"].get("images")) for key in selected)
        if image_count > capabilities["image_references"]:
            raise ValueError("Shot exceeds reference image slots; replan the shot.")
        for field in ("image_prompt", "motion_prompt"):
            if not isinstance(shot[field], str) or not shot[field].strip():
                raise ValueError("Image and motion prompts are required.")
        for field in ("incoming", "outgoing"):
            state = shot[field]
            if not isinstance(state, dict) or set(state) not in (STATE_KEYS,STATE_KEYS|{"entity_states"}):
                raise ValueError("Scene state must include location_id, cast, outfits, positions, held_props, mechanisms.")
            mechanisms=state.get("mechanisms")
            entities=state.get("entity_states",{})
            if not isinstance(mechanisms,dict) or not isinstance(entities,dict):
                raise ValueError("Operating and entity states must be maps.")
            for key in list(mechanisms):
                if key in selected and assets[key]["kind"] not in {"prop","mechanism"}:
                    if key in entities and entities[key]!=mechanisms[key]:
                        raise ValueError(f"Conflicting states for {key}.")
                    entities[key]=mechanisms.pop(key)
            for key in set(entities)&set(mechanisms):
                if entities[key]!=mechanisms[key]:
                    raise ValueError(f"Conflicting states for {key}.")
                entities.pop(key)
            if entities:
                state["entity_states"]=entities
            else:
                state.pop("entity_states",None)
            location = state["location_id"]
            if location not in selected or assets[location]["kind"] != "location":
                raise ValueError(f"Shot {shot['id']} {field}.location_id must name an approved location included in asset_ids; got {location!r}.")
            if not isinstance(state["cast"], list) or len(set(state["cast"])) != len(state["cast"]):
                raise ValueError("State cast must be a unique list.")
            if any(key not in selected or assets[key]["kind"] != "character" for key in state["cast"]):
                raise ValueError("State cast must refer to selected characters.")
            for key in ("outfits", "positions", "held_props", "mechanisms")+(('entity_states',) if entities else ()):
                if not isinstance(state[key], dict) or any(not isinstance(v, str) for v in state[key].values()):
                    raise ValueError("State maps must use string values.")
            if any(key not in state["cast"] for key in set(state["outfits"]) | set(state["positions"])):
                raise ValueError("Outfits and positions must refer to visible cast.")
            if any(key not in selected or assets[key]["kind"] != "prop" for key in state["held_props"]):
                raise ValueError("Held props must refer to selected props.")
            if any(key not in selected or assets[key]["kind"] not in {"prop","mechanism"} for key in state["mechanisms"]):
                raise ValueError("Operating states must refer to selected prop or mechanism assets.")
            if any(key not in selected for key in entities):
                raise ValueError("Entity states must refer to selected approved assets.")
        if previous and shot["relation"] != "new_scene" and shot["incoming"] != previous["outgoing"]:
            raise ValueError(f"Continuity state mismatch before {shot['id']}.")
        if not isinstance(shot["dialogue"], list) or len(shot["dialogue"]) > 8:
            raise ValueError("Dialogue must be a list with at most 8 short lines.")
        for line in shot["dialogue"]:
            if set(line) != {"speaker_id", "text"} or line["speaker_id"] not in shot["incoming"]["cast"]:
                raise ValueError("Dialogue must name a visible speaker and exact text.")
            if not isinstance(line["text"], str) or not line["text"].strip():
                raise ValueError("Dialogue text cannot be empty.")
        previous = shot
    return copy.deepcopy(value["shots"])


def prompt(task: str, data: Dict[str, Any]) -> str:
    system = (Path(__file__).parent / "prompts/director.md").read_text(encoding="utf-8")
    if task == "analyze":
        contract = {
            "assets": [{"id": "stable_id", "name": "Name", "kind": "character/location/prop/mechanism/style",
                        "description": "Stated facts only", "suggestions": "Optional proposed appearance",
                        "evidence": ["exact source substring"]}],
            "questions": [{"id": "q1", "asset_id": "stable_id or empty string", "text": "Focused clarification?"}],
            "style": "A proposed shared visual treatment, if not supplied",
        }
    elif task == "plan":
        state = {"location_id": "location_id", "cast": ["character_id"], "outfits": {},
                 "positions": {}, "held_props": {}, "mechanisms": {}}
        contract = {"shots": [{"id": "shot_1", "relation": "new_scene/cut/continue", "duration": 4,
                               "asset_ids": ["character_id", "location_id"], "image_prompt": "Detailed shot still",
                               "motion_prompt": "One action and camera movement", "dialogue": [],
                               "incoming": state, "outgoing": state}]}
    else:
        raise ValueError("Unknown planning task.")
    mode_rule = ""
    if task == "plan":
        mode_rule = ("\nMode rule: silent and music productions must have dialogue: [] in every shot. "
                     "In dialogue mode, use only approved speaker/voice IDs. For music, use the supplied rhythm/energy "
                     "measurements to propose cuts; do not invent lyric alignment timestamps. Total planned duration "
                     "must not exceed the supplied music duration. Keep spoken lines comfortably within shot duration. "
                     "Every shot, including the first new_scene, must have a real approved location_id in BOTH incoming and outgoing, "
                     "and that ID must appear in asset_ids. Never use none/null for an opening scene. "
                     "The schema shows one example shot, not a request for only one shot: propose a sequence covering the story's main beats. "
                     "The result is a reviewable draft; do not claim full music coverage if total shot duration is shorter than the track.")
    return system + "\nTASK: " + task + mode_rule + "\nReturn this exact object structure (no other keys):\n" + json.dumps(contract, ensure_ascii=False) + "\nSOURCE DATA:\n" + json.dumps(data, ensure_ascii=False)


def video_review(value: dict) -> dict:
    if set(value) != {"decision", "issues"} or value["decision"] not in {"pass", "repair", "uncertain"}:
        raise ValueError("Video reviewer must return decision and issues.")
    if not isinstance(value["issues"], list) or len(value["issues"]) > 20:
        raise ValueError("Video review issues must be a bounded list.")
    for issue in value["issues"]:
        if set(issue) != {"category", "detail"} or issue["category"] not in {"face", "outfit", "prop", "location", "motion", "boundary", "audio"}:
            raise ValueError("Unknown visual/audio review issue type.")
        if not isinstance(issue["detail"], str) or not issue["detail"].strip() or len(issue["detail"]) > 2000:
            raise ValueError("Review needs a concise evidence-based issue description.")
    if value["decision"] == "repair" and not value["issues"]:
        raise ValueError("A repair decision needs an explanation.")
    return copy.deepcopy(value)
