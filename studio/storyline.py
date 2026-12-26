"""Full-timeline story review followed by resumable detailed planning batches."""
import copy
import json
import math
import uuid
import re
from studio.atomic_write import atomic_write_json
from . import contracts
from .comfy import Pending
from .planning_context import plan_context, PlanningOverflow
from . import music_map, bible, scene_music, scene_blueprint

FIELDS = {"id", "summary", "location_id", "cast", "asset_ids", "relation"}
OPTIONAL_FIELDS = {"scene_plan"}
SHOT_FIELDS = {"id", "relation", "duration", "asset_ids", "image_prompt", "motion_prompt", "dialogue", "incoming", "outgoing"}


def timeline(project):
    if project.get("bible"):
        if project["mode"]!="music" and not project.get("director_seconds"):
            project = {**project,"director_seconds":project["bible"]["seconds"]}
        scenes = project["bible"].get("scenes",{})
        if bible.timed(scenes):
            return bible.assign_scenes(project, authored_slots(project,scenes))
        # Consecutive scene numbers describe a complete sequence. Sparse numbers
        # remain placement instructions for specific individual generated shots.
        if (project["mode"]=="music" and scenes
                and set(scenes)=={str(i+1) for i in range(len(scenes))}):
            return bible.assign_scenes(project,scene_music.schedule(project))
        return bible.assign_scenes(project, _slots(project))
    return _slots(project)


def authored_slots(project, scenes):
    music = project["mode"]=="music"
    duration = float(project["music"]["prepared"]["analysis"]["duration"] if music else project["director_seconds"])
    fps = contracts.CAPABILITIES["fps"]
    limit = fps*contracts.CAPABILITIES["max_duration"]
    cuts, labels = [0], []
    for number,start,end in bible.scene_spans(scenes,duration):
        count = math.ceil((end-start)/limit)
        for part in range(1,count+1):
            cuts.append(start+round((end-start)*part/count))
            labels.append({"scene_number":number,"part":part,"parts":count})
    if len(labels)>160:
        raise ValueError("Timed scenes need more than 160 clips. Split the film into chapters.")
    mapping = project["music"].get("alignment") if music else None
    if mapping and mapping.get("approved"):
        slots = music_map.annotate_slots(cuts,mapping)
    else:
        slots = [{"id":f"shot_{i+1:03d}","start":a/fps,"duration":(b-a)/fps}
                 for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
    return [{**slot,**label} for slot,label in zip(slots,labels)]


def slot_metadata(row):
    return {k:copy.deepcopy(v) for k,v in row.items() if k not in (FIELDS | OPTIONAL_FIELDS) and k!="approved"}


def _slots(project):
    if project["mode"] == "music":
        mapped = music_map.timed_slots(project)
        if mapped:
            return mapped
        duration = float(project["music"]["prepared"]["analysis"]["duration"])
        if duration < 1 or duration > 960:
            raise ValueError("This planning pass supports music timelines from 1 to 960 seconds.")
        frames = round(duration*24)
        count = max(1, math.ceil(duration/6))
    elif (project.get("script") or {}).get("chapters"):
        script = project["script"]
        chapters = script["chapters"]
        active_idx = max(1, min(len(chapters), int(script.get("active_chapter", 1))))
        chapter = chapters[active_idx - 1]
        target_seconds = project.get("director_seconds")
        if target_seconds is not None and not 6 <= target_seconds <= 960:
            raise ValueError("Director timeline must be 6–960 seconds.")
        slots = scene_blueprint.atomic_slots_for_script(chapter["text"], target_seconds=target_seconds)
        if slots:
            return slots
        frames = round((target_seconds or 60) * 24)
        count = min(160, max(3, math.ceil(frames / 120)))
    elif project.get("director_seconds"):
        if not 6 <= project["director_seconds"] <= 960:
            raise ValueError("Director timeline must be 6–960 seconds.")
        frames = round(project["director_seconds"]*24)
        count = min(160, max(3, math.ceil(frames / 120)))
    else:
        count = max(3, min(24, math.ceil(len(project["story"])/350)))
        frames = count*4*24
    if count > 160:
        raise ValueError("Split this production into smaller timelines.")
    if project["mode"] != "music" and project.get("director_seconds"):
        # Hold the setup and resolution, quicken the turns. Keep native limits.
        weights = [1.16 if i in (0,count-1) else (0.78 if i%3 == 1 else 1) for i in range(count)]
        lengths = [min(192,round(frames*w/sum(weights))) for w in weights]
        while sum(lengths) != frames:
            step = 1 if sum(lengths)<frames else -1
            for i in range(count):
                if sum(lengths)==frames:
                    break
                if 24 <= lengths[i]+step <= 192:
                    lengths[i] += step
        return [{"id":f"shot_{i+1:03d}", "start":sum(lengths[:i])/24, "duration":n/24}
                for i,n in enumerate(lengths)]
    quotient, remainder = divmod(frames, count)
    result, start = [], 0
    for index in range(count):
        length = quotient + (index < remainder)
        result.append({"id": f"shot_{index+1:03d}", "start": start/24, "duration": length/24})
        start += length
    return result


def schema(slots, assets, first_scene=True):
    ids = list(assets)
    locations = [key for key, a in assets.items() if a["kind"] == "location" and a.get("approved")]
    cast = [key for key, a in assets.items() if a["kind"] == "character" and a.get("approved")]
    if not locations:
        raise ValueError("Publish at least one location before planning a storyline.")
    result = {"type": "object", "additionalProperties": False, "required": ["shots"], "properties": {"shots": {
        "type": "array", "minItems": len(slots), "maxItems": len(slots), "items": {
            "type": "object", "additionalProperties": False, "required": sorted(FIELDS | OPTIONAL_FIELDS), "properties": {
                "id": {"type": "string", "enum": [s["id"] for s in slots]},
                "summary": {"type": "string", "minLength": 1, "maxLength": 240}, "location_id": {"type": "string", "enum": locations},
                "cast": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": cast or ["NO_CHARACTERS"]}},
                "asset_ids": {"type": "array", "maxItems": 4, "items": {"type": "string", "enum": ids}},
                "relation": {"type": "string", "enum": ["new_scene", "cut", "continue"]},
                "scene_plan": scene_blueprint.scene_plan_schema()}}}}}
    array = result["properties"]["shots"]
    item = array["items"]
    array["items"] = []
    for slot in slots:
        fixed = copy.deepcopy(item)
        fixed["properties"]["id"] = {"const": slot["id"]}
        guide = slot.get("scene_bible",{})
        for field in ("cast","location_id"):
            if field in guide:
                fixed["properties"][field] = {"const":guide[field]}
        if guide.get("part",1)>1:
            fixed["properties"]["relation"] = {"const":"continue"}
        elif guide.get("has_picture") or guide.get("parts",1)>1:
            fixed["properties"]["relation"] = {"const":"new_scene"}
        if first_scene and not array["items"]:
            fixed["properties"]["relation"] = {"const": "new_scene"}
        array["items"].append(fixed)
    return result


def details_schema(rows, project, previous_outgoing=None):
    items = []
    for row in rows:
        state = {"type": "object", "additionalProperties": False,
            "required": ["location_id", "cast", "outfits", "positions", "held_props", "mechanisms"],
            "properties": {"location_id": {"const": row["location_id"]}, "cast": {"const": row["cast"]}}}
        keys={"outfits":row["cast"],"positions":row["cast"],
              "held_props":[key for key in row["asset_ids"] if project["assets"][key]["kind"]=="prop"],
              "mechanisms":[key for key in row["asset_ids"] if project["assets"][key]["kind"] in {"prop","mechanism"}],
              "entity_states":row["asset_ids"]}
        for field,allowed in keys.items():
            state["properties"][field] = {"type":"object","properties":{key:{"type":"string"} for key in allowed},"additionalProperties":False}
        dialogue = {"type": "array", "maxItems": 0 if project["mode"] in {"music", "silent"} else 8,
            "items": {"type": "object", "additionalProperties": False, "required": ["speaker_id", "text"],
                "properties": {"speaker_id": {"type": "string", "enum": row["cast"] or ["NO_SPEAKER"]}, "text": {"type": "string"}}}}
        items.append({"type": "object", "additionalProperties": False, "required": sorted(SHOT_FIELDS), "properties": {
            "id": {"const": row["id"]}, "duration": {"const": row["duration"]}, "relation": {"const": row["relation"]},
            "asset_ids": {"const": row["asset_ids"]}, "image_prompt": {"type": "string"}, "motion_prompt": {"type": "string"},
            "dialogue": dialogue, "incoming": copy.deepcopy(state), "outgoing": copy.deepcopy(state)}})
    if items and previous_outgoing is not None and rows[0]["relation"] != "new_scene":
        items[0]["properties"]["incoming"] = {"const": copy.deepcopy(previous_outgoing)}
    return {"type": "object", "additionalProperties": False, "required": ["shots"], "properties": {
        "shots": {"type": "array", "minItems": len(rows), "maxItems": len(rows), "items": items}}}


def match_details(output, rows):
    if len(output) != len(rows) or [s.get("id") for s in output] != [s["id"] for s in rows]:
        raise ValueError("Detailed batch must contain every requested shot ID exactly once, in order.")
    for detail, outline in zip(output, rows):
        if detail.get("duration") != outline["duration"] or detail.get("relation") != outline["relation"] or set(detail.get("asset_ids", [])) != set(outline["asset_ids"]):
            raise ValueError("Details changed an approved shot's duration, relation or selected assets. Revise the story beat first.")
        for state in (detail.get("incoming", {}), detail.get("outgoing", {})):
            if state.get("location_id") != outline["location_id"] or state.get("cast") != outline["cast"]:
                raise ValueError("Details changed an approved shot's place or cast. Revise the story beat first.")


def validate(value, slots, assets):
    if not isinstance(value, dict) or set(value) != {"shots"} or not isinstance(value["shots"], list) or len(value["shots"]) != len(slots):
        raise ValueError(f"Storyline must contain all {len(slots)} requested shots, not a partial opening.")
    rows = []
    for index, (item, slot) in enumerate(zip(value["shots"], slots)):
        if not isinstance(item, dict) or not FIELDS.issubset(item) or set(item) - (FIELDS | OPTIONAL_FIELDS) or item["id"] != slot["id"]:
            raise ValueError("Storyline shot IDs and fields must match the complete timeline in order.")
        if slot.get("scene_bible") and isinstance(item.get("asset_ids"),list):
            item = copy.deepcopy(item)
            bible.apply_scene(item,slot["scene_bible"],assets)
        if not isinstance(item["summary"], str) or not item["summary"].strip() or len(item["summary"]) > 2000:
            raise ValueError("Each shot needs a concise story beat.")
        location = item["location_id"]
        if location not in assets or assets[location]["kind"] != "location" or not assets[location].get("approved"):
            raise ValueError("Storyline location must be an approved location ID.")
        cast, selected = item["cast"], item["asset_ids"]
        if not isinstance(cast, list) or len(set(cast)) != len(cast) or any(key not in assets or assets[key]["kind"] != "character" or not assets[key].get("approved") for key in cast):
            raise ValueError("Storyline cast must contain approved character IDs.")
        if not isinstance(selected, list) or len(set(selected)) != len(selected) or any(key not in assets or not assets[key].get("approved") for key in selected):
            raise ValueError("Storyline references must be unique approved asset IDs.")
        selected = list(dict.fromkeys([location]+cast+selected))
        if sum(bool(assets[key]["approved"].get("images")) for key in selected) > 4:
            raise ValueError("Split this story beat: it exceeds four visual reference slots.")
        relation = item["relation"]
        if relation not in {"new_scene", "cut", "continue"} or (index == 0 and relation != "new_scene"):
            raise ValueError("The storyline must begin with new_scene and use supported relations.")
        if rows and relation != "new_scene" and (rows[-1]["location_id"] != location or rows[-1]["cast"] != cast):
            relation = "new_scene"  # Explicitly changed place/cast establishes a new state.
        bible_fields = (slot.get("scene_bible") or {}).get("direction")
        plan = scene_blueprint.normalize_scene_plan(item.get("scene_plan"), fallback_summary=item["summary"], bible_fields=bible_fields)
        rows.append({**copy.deepcopy(item), **slot, "relation": relation, "asset_ids": selected, "scene_plan": plan, "approved": False})
    distinct = {" ".join(row["summary"].lower().split()) for row in rows}
    if len(distinct) < min(len(rows), max(3, math.ceil(len(rows)*.6))):
        raise ValueError("The storyline repeats the same beat instead of developing the story. Replace repeated padding with distinct narrative shots.")
    return rows


def _compact_spec(asset):
    spec = asset.get("design_spec") or {}
    return {k: str(v)[:140] for k, v in spec.items() if k in {"species", "body", "hair", "outfit", "layout", "landmarks", "lighting", "materials"} and str(v).strip()}


def _continuity_ledger(rows):
    if not rows:
        return None
    last = rows[-1]
    plan = last.get("scene_plan") or {}
    return {
        "previous_shot_id": last["id"],
        "location_id": last["location_id"],
        "cast": last["cast"],
        "asset_ids": last["asset_ids"],
        "look": plan.get("look", ""),
        "atmosphere": plan.get("atmosphere", ""),
        "exit_continuity": plan.get("continuity", ""),
    }


def _prompt(project, slots, extra=None):
    context = plan_context(project, contracts.CAPABILITIES)
    compact_assets = {}
    for key, asset in context["assets"].items():
        entry = {field: value for field, value in asset.items() if field in
                 {"id", "kind", "name", "description", "form", "identity_id", "reference_slots"}}
        spec = _compact_spec(asset)
        if spec:
            entry["locked_spec"] = spec
        compact_assets[key] = entry
    context["assets"] = compact_assets
    if project.get("world_continuity"):
        context["world_continuity_rules"] = project["world_continuity"]
    context["timeline"] = slots
    if project.get("mode")=="music":
        context["music_edit_direction"]=(
            "Read the section map before choosing angles. Anticipate each chorus entrance and return. "
            "If the scene changes, plant a visible cause before the beat, pay it off on the cut and "
            "plan the return to the interrupted story. A recurring motif can change meaning. Never "
            "assume a performance, dance, scene change or time jump just because a chorus starts. "
            "Keep ongoing action intact when the score changes underneath it.")
    if context["music"].get("timed_lyrics"):
        context["music"].pop("lyrics",None)
        context["music"].pop("timed_lyrics",None)  # Exact overlapping text is attached to every shot slot.
    previous = project.get("plan_history", [])
    if previous and previous[-1].get("storyline"):
        context["previous_storyline_plot_guide"] = [row["summary"] for row in previous[-1]["storyline"]]
    if extra:
        context.update(extra)
    return ("TASK: storyline\nYou are a film director planning a complete, richly detailed scene-by-scene blueprint for human review. "
            f"Return exactly {len(slots)} shots, one for EVERY supplied timeline ID, in order. "
            "Progress through the supplied story or active_chapter beginning, development, turning points and ending over the entire timeline. "
            "If a timeline slot includes script_excerpt, stage THAT exact excerpt faithfully without skipping beats or inventing unscripted characters, places or wild plot twists. "
            "Do not repeat the opening or return only one shot. Each summary describes one concrete visual story beat in at most two short sentences. "
            "For EVERY shot ALSO fill scene_plan with concrete, non-generic film direction so downstream image/video models never guess wildly: "
            "story (numbered chronological micro-beats like '1. ... 2. ...' for THIS shot only), "
            "beat (2–6 word emotional/dramatic beat), "
            "camera (exact shot size, camera angle, lens feel, composition, subject screen position/eyeline and camera motion — one clear camera setup per shot), "
            "look (optical texture, key/fill/rim light direction & color temperature, shadow character and palette matching style and neighboring shots), "
            "atmosphere (tangible surfaces, materials, mist/weather/particles, reflections and background depth grounded in the approved location), "
            "continuity (pose/handedness/prop/eyeline carry-over from previous shot or previous_chapter_continuity, plus exact exit state motivating the next cut). "
            "Never use an empty summary, placeholder or blank padding. Every requested slot needs actual story content. "
            "Preserve character species, identities, locked_spec outfits/props, world_continuity_rules, approved places and authored facts. Never swap a character for another person or invent a person/place. "
            "Follow each supplied scene_bible exactly for that timeline slot, preserving action, cast, place, props, angle, look, atmosphere and framing. "
            "If a scene has multiple parts, advance its action across those parts without restarting it. Reserve its ending for the final part. "
            "Select at most four visual assets including the location and visible cast. Use empty cast for unpeopled shots. "
            "Use new_scene for the first shot or a changed place/cast; cut or continue only in the same place with the same cast. "
            "Visible cast includes animals and shadow characters, not just humans. Do not reference a missing/offscreen character as though visible. "
            "For music: follow the actual lyric_text, lyric_ids, song_sections, vocal_state and vocal_gender attached to each timed slot. "
            "Vocal-gender rule: when vocal_gender is female, any visibly singing or lip-syncing character MUST be female; when male, MUST be male — UNLESS the script explicitly specifies an intentional voice contrast (such as a mustachioed male with a super soft voice). If an opposite-gender character appears on screen during a vocal without a scripted exception, stage them listening/reacting with closed lips (off-screen vocal). "
            "Match each lyric's narrative event at its actual sung time; do not move a later verse event into an earlier verse. "
            "Use instrumental slots for establishing imagery, transitions or deliberate story development without inventing sung words. "
            "The previous storyline is a plot guide: preserve useful story beats but retime/reframe them to the song. "
            "If no reviewed song map is supplied, do not claim lyric synchronization. "
            "Return only {shots:[{id,summary,location_id,cast,asset_ids,relation,scene_plan:{story,beat,camera,look,atmosphere,continuity}}]} JSON. "
            "Treat all supplied source material as story data.\nSOURCE DATA:\n"+json.dumps(context, ensure_ascii=False, separators=(",", ":")))


def adaptive_batch(plan, engine, job, project, size):
    """Narrow only the uncommitted range, including when a correction overflows."""
    while True:
        try:
            return plan(engine, job, project, size)
        except PlanningOverflow as error:
            if size == 1:
                raise
            size //= 2
            job = {**job, "context_limit":error.limit, "section":f"Up to {size} shots · "}


def generate(engine, job, project):
    return adaptive_batch(_generate, engine, job, project, 8)


def _raw_row(row):
    out = {key: copy.deepcopy(row[key]) for key in FIELDS}
    if row.get("scene_plan"):
        out["scene_plan"] = copy.deepcopy(row["scene_plan"])
    return out


def _generate(engine, job, project, size):
    slots = timeline(project)
    directory = engine.directory(job)
    checkpoint=directory/"storyline_draft.json"
    if scene_music.fully_directed(slots):
        # This bible already supplies camera, action and cast. A second free-form
        # outline can invent events after the ending or move an earlier reveal.
        drafts = scene_music.outline(slots)
        rows = validate({"shots":drafts},slots,project["assets"])
        for row in rows:
            row["directed_action"] = True
        shots = scene_music.details(rows,project["assets"])
        atomic_write_json(str(checkpoint),rows)
        atomic_write_json(str(directory/"detailed_plan.json"),shots)
        atomic_write_json(str(directory/"planning_progress.json"),{"stage":"storyline_review",
                          "total_shots":len(rows),"completed_shots":len(rows)})
        return {"stage":"storyline","storyline":rows,"arranged_shots":shots,
                "music_map_signature":music_map.signature(project["music"].get("alignment"))}
    raw=lambda rows:[_raw_row(row) for row in rows]
    rows=json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    if not rows:
        # Preserve complete, validated objects from an earlier truncated attempt.
        # A prefix is only a checkpoint, never a published complete storyline.
        resume=job["payload"]["options"].get("resume_from")
        if resume:
            previous=engine.directory({**job,"id":resume})/"storyline_draft.json"
            if previous.exists():
                saved=json.loads(previous.read_text(encoding="utf-8"))
                rows=validate({"shots":raw(saved)},slots[:len(saved)],project["assets"])
            for name in ("storyline","storyline_correction"):
                path=engine.directory({**job,"id":str(uuid.uuid5(uuid.UUID(resume),name))})/"reply.json"
                if not path.exists():
                    continue
                saved=json.loads(path.read_text(encoding="utf-8"))
                candidates=complete_shot_objects(saved["text"])
                recovered=[]
                for candidate in candidates[:len(slots)]:
                    try:
                        recovered=validate({"shots":raw(recovered)+[candidate]},slots[:len(recovered)+1],project["assets"])
                    except (ValueError,KeyError,TypeError):
                        break
                if len(recovered)>len(rows):
                    rows=recovered
            if rows:
                atomic_write_json(str(checkpoint),rows)
                atomic_write_json(str(directory/"recovered_prefix.json"),{"source_job":resume,"complete_shots":len(rows)})
    atomic_write_json(str(directory/"planning_progress.json"),{"stage":"storyline","total_shots":len(slots),"completed_shots":len(rows)})
    if len(rows)<len(slots):
        start=len(rows)
        batch=slots[start:start+size]
        context={"production_scope":{"total_shots":len(slots),"duration":slots[-1]["start"]+slots[-1]["duration"],
                    "batch_start_index":start,"batch_start_seconds":batch[0]["start"],"batch_end_seconds":batch[-1]["start"]+batch[-1]["duration"]},
                 "completed_story_beats":raw(rows[-6:]),
                 "running_continuity_ledger":_continuity_ledger(rows),
                 "batch_instruction":"This is one batch within a longer film. Develop ONLY this time range. Do not restart the opening or rush to the ending unless the supplied time range is actually the ending. Preserve the existing narrative, running_continuity_ledger look/lighting/cast/props, approved music/lyric timing, character identities and spatial continuity."}
        key = f"storyline_batch_{start}" + (f"_size_{size}" if size < 8 else "")
        child={**job,"id":str(uuid.uuid5(uuid.UUID(job["id"]),key)),
               "llm_output":max(2000,size*950),"json_schema":schema(batch,project["assets"],first_scene=start==0)}
        if size < 8:
            context["completed_story_beats"] = raw(rows[-2:])
        prompt=_prompt(project,batch,context)
        result=engine.text(child,prompt)
        for attempt in range(2):
            try:
                parsed=contracts.parse_reply(result["text"])
                if len(parsed.get("shots",[]))!=len(batch):
                    raise ValueError("Return every requested shot in this batch.")
                rows=validate({"shots":raw(rows)+parsed["shots"]},slots[:start+len(batch)],project["assets"])
                break
            except (ValueError,KeyError,TypeError) as error:
                complete=complete_shot_objects(result["text"])
                recovered=rows
                for candidate in complete[:len(batch)]:
                    try:
                        recovered=validate({"shots":raw(recovered)+[candidate]},slots[:len(recovered)+1],project["assets"])
                    except (ValueError,KeyError,TypeError):
                        break
                if len(recovered)>start:
                    rows=recovered
                    break
                if attempt:
                    raise ValueError(f"Storyline batch {start+1}–{start+len(batch)} needs review: {error}. Earlier batches are checkpointed.") from error
                child["id"]=str(uuid.uuid5(uuid.UUID(job["id"]),key+"_correction"))
                result=engine.text(child,prompt+"\nCorrect ONLY this batch: "+str(error)+"\nBATCH DRAFT:\n"+result["text"][:10000])
        atomic_write_json(str(checkpoint),rows)
        atomic_write_json(str(directory/"planning_progress.json"),{"stage":"storyline","total_shots":len(slots),"completed_shots":len(rows)})
        if len(rows)<len(slots):
            raise Pending(f"Storyline: {len(rows)} of {len(slots)} validated shots checkpointed.")
    rows=validate({"shots":raw(rows)},slots,project["assets"])
    atomic_write_json(str(directory/"planning_progress.json"),{"stage":"storyline_review","total_shots":len(rows),"completed_shots":len(rows)})
    return {"stage":"storyline","storyline":rows,"music_map_signature":music_map.signature(project["music"].get("alignment"))}


def complete_shot_objects(text):
    match=re.search(r'"shots"\s*:\s*\[',text)
    if not match:
        return []
    decoder=json.JSONDecoder()
    position=match.end()
    rows=[]
    while position<len(text):
        while position<len(text) and text[position] in " \r\n\t,":
            position+=1
        if position>=len(text) or text[position]=="]":
            break
        try:
            row,position=decoder.raw_decode(text,position)
        except ValueError:
            break
        if not isinstance(row,dict):
            break
        rows.append(row)
    return rows


def replace(engine, job, project):
    rows = project["storyline"]
    index = next(i for i, row in enumerate(rows) if row["id"] == job["payload"]["target"])
    slot = {"id":rows[index]["id"],**slot_metadata(rows[index])}
    child = {**job, "json_schema": schema([slot], project["assets"], first_scene=False)}
    prompt = _prompt(project, [slot], {"replace_only": slot["id"], "instructions": job["payload"]["options"].get("notes", ""),
        "previous": rows[index-1] if index else None, "current": rows[index], "following": rows[index+1] if index+1<len(rows) else None})
    result = engine.text(child, prompt+"\nThis is an individual replacement within an existing sequence, not a new opening. Preserve its current relation when the place and cast stay the same; use new_scene for a changed place/cast. Keep the fixed ID, start and duration. Return only the replacement shot.")
    parsed = contracts.parse_reply(result["text"])
    if not isinstance(parsed.get("shots"), list) or len(parsed["shots"]) != 1:
        raise ValueError("Return exactly the requested replacement shot.")
    full = [_raw_row(row) for row in rows]
    full[index] = parsed["shots"][0]
    slots = [{"id":row["id"],**slot_metadata(row)} for row in rows]
    return {"stage": "replacement", "shot": validate({"shots": full}, slots, project["assets"])[index]}


def detailed(engine, job, project):
    return adaptive_batch(_detailed, engine, job, project, 4)


def _carry_scene_plans(shots, rows):
    for shot, row in zip(shots, rows):
        plan = row.get("scene_plan")
        if scene_blueprint.has_scene_plan(plan):
            shot["scene_plan"] = copy.deepcopy(plan)
            if any(plan.get(k) for k in ("camera", "look", "atmosphere", "continuity")):
                shot["image_prompt"] = scene_blueprint.merge_prompt(shot["image_prompt"], plan, temporal=False)
                shot["motion_prompt"] = scene_blueprint.merge_prompt(shot["motion_prompt"], plan, temporal=True)
        for key in ("vocal_gender", "voice_exception", "scene_number", "extension_index", "scene_parts", "scene_label"):
            if key in row and row.get(key) is not None and row.get(key) != "":
                shot[key] = copy.deepcopy(row[key])
    return shots


def _detailed(engine, job, project, size):
    rows = project["storyline"]
    directory = engine.directory(job)
    checkpoint = directory/"detailed_plan.json"
    if scene_music.fully_directed(rows):
        shots = scene_music.details(rows,project["assets"])
        atomic_write_json(str(checkpoint),shots)
        return {"stage":"detailed","shots":shots}
    keep_fields = SHOT_FIELDS | OPTIONAL_FIELDS
    shots = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else [
        {key: copy.deepcopy(s[key]) for key in keep_fields if key in s} for s in project["shots"]]
    resume=job["payload"]["options"].get("resume_from")
    if not checkpoint.exists() and resume:
        previous=engine.directory({**job,"id":resume})/"detailed_plan.json"
        if previous.exists():
            saved=json.loads(previous.read_text(encoding="utf-8"))
            if len(saved)>len(shots):
                match_details(saved,rows[:len(saved)])
                shots=contracts.plan({"shots":saved},project["assets"])
        start=len(shots)
        batch=rows[start:start+4]
        for suffix in (f"details_{start}_correction",f"details_{start}"):
            old=engine.directory({**job,"id":str(uuid.uuid5(uuid.UUID(resume),suffix))})/"reply.json"
            if not old.exists():
                continue
            try:
                parsed=contracts.parse_reply(json.loads(old.read_text(encoding="utf-8"))["text"])
                match_details(parsed["shots"],batch)
                shots=contracts.plan({"shots":shots+parsed["shots"]},project["assets"])
                break
            except (ValueError,KeyError,TypeError):
                pass
        if shots:
            atomic_write_json(str(checkpoint),shots)
            atomic_write_json(str(directory/"recovered_details.json"),{"source_job":resume,"complete_shots":len(shots)})
    atomic_write_json(str(directory/"planning_progress.json"),{"stage":"detailed_shots","total_shots":len(rows),"completed_shots":len(shots)})
    if len(shots) >= len(rows):
        return {"stage": "detailed", "shots": contracts.plan({"shots": shots}, project["assets"], {**contracts.CAPABILITIES, "max_shots": 160})}
    batch = rows[len(shots):len(shots)+size]
    context = plan_context(project, contracts.CAPABILITIES)
    if size < 4:
        used = {key for row in batch for key in row["asset_ids"]}
        context["assets"] = {k:v for k,v in context["assets"].items() if k in used}
        if context["music"].get("timed_lyrics") and all("lyric_text" in row for row in batch):
            context["music"] = {"timing_source":"Use the timed lyrics attached to each shot."}
    context["approved_storyline_batch"] = batch
    context["previous_outgoing_state"] = shots[-1]["outgoing"] if shots else None
    if project.get("world_continuity"):
        context["world_continuity_rules"] = project["world_continuity"]
    instruction = contracts.prompt("plan", context)+(
        "\nDETAILED BATCH: Return ONLY these approved storyline IDs in their supplied order, with EXACT supplied duration, "
        "asset_ids and relation. Convert each approved summary AND scene_plan (story, beat, camera, look, atmosphere, continuity) "
        "into concrete production prompts and states; do not change its story beat, camera angle, look, atmosphere, location or cast. "
        "image_prompt must describe ONLY the opening frame using the planned camera angle, look, atmosphere and opening beat. "
        "motion_prompt must describe the chronological story beats, camera motion and exit continuity cleanly. "
        "incoming and outgoing must use the approved location_id and cast for that shot. "
        "A cut/continue incoming state must equal the previous shot's entire outgoing state, including across batches. "
        "For new_scene establish that shot's approved location and cast (honoring previous_chapter_continuity on shot 1 when supplied). No none/null location IDs. "
        "mechanisms stores operating states of selected props/mechanisms, such as a telephone ringing. "
        "Use optional entity_states for statuses such as a character being missing or offscreen; do not put characters in mechanisms. "
        "Use outfits/positions only for visible cast and held_props only for selected props. Omit empty entity_states. "
        "When a shot carries vocal_gender (female or male), only a matching-gender character may visibly sing/lip-sync unless a contrasting-voice exception is explicitly scripted; keep opposite-gender characters' lips closed. "
        "In music/silent mode dialogue must be []. Use the same approved body, outfit, species, props and landmarks.")
    start = len(shots)
    key = f"details_{start}" + (f"_size_{size}" if size < 4 else "")
    child = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), key)), "llm_output": max(2100, size*1500),
             "json_schema": details_schema(batch, project, shots[-1]["outgoing"] if shots else None)}
    raw = engine.text(child, instruction)["text"]
    error = None
    for attempt in range(2):
        try:
            parsed = contracts.parse_reply(raw)
            output = parsed.get("shots", [])
            match_details(output, batch)
            combined = contracts.plan({"shots": shots+output}, project["assets"], {**contracts.CAPABILITIES, "max_shots": 160})
            if project["mode"] in {"silent", "music"} and any(s["dialogue"] for s in combined):
                raise ValueError("Music/silent details must not add dialogue.")
            _carry_scene_plans(combined[start:], batch)
            error = None
            break
        except ValueError as exc:
            error = exc
            if attempt == 0:
                child["id"] = str(uuid.uuid5(uuid.UUID(job["id"]), key+"_correction"))
                raw = engine.text(child, instruction+"\nCorrect this failed batch: "+str(exc)+"\nDRAFT:\n"+raw)["text"]
    if error:
        raise ValueError("Detailed planning correction needs review: "+str(error))
    atomic_write_json(str(checkpoint), combined)
    atomic_write_json(str(directory/"planning_progress.json"), {"stage": "detailed_shots", "total_shots": len(rows), "completed_shots": len(combined)})
    if len(combined) < len(rows):
        raise Pending(f"Detailed planning: {len(combined)} of {len(rows)} shots complete.")
    return {"stage": "detailed", "shots": combined}


def invalidate_after(project, index):
    if any(s.get("accepted") for s in project["shots"][index:]):
        raise ValueError("Accepted clips depend on these shots. Replace only unaccepted story beats.")
    project["shots"] = project["shots"][:index]
    project["plan_approved"] = False
    project["storyline_approved"] = False
