"""Plan missing blocking in a three-shot window. Never edit the authored shot."""
import json
import re
from . import contracts, edit_continuity, physical_logic, face_visibility, scene_blueprint, take_flow, production_bible, repair_memory, shot_conditioning


FIELDS = ("framing", "camera_move", "axis", "mood", "light", "air", "opening", "movement", "exit")
LENS = re.compile(r"\d+(?:\.\d+)?\s*mm(?![a-z])",re.I)
LOCK = re.compile(r"锁机|鎖機|定机|定機|[镜鏡][头頭]不[动動]|[锁鎖]定[^。,.，]{0,8}[机機]位|"
                  r"\blocked[- ]off\b|(?:static|fixed|locked) (?:camera|shot|frame|view)|camera (?:remains |stays )?(?:static|fixed|locked)",re.I)
MOVE = re.compile(r"\b(?:push(?:es|ing)?[- ]in|pull[- ]back|doll(?:y|ies|ying)|tracking|zoom\w*|pan(?:s|ning)?|tilt(?:s|ing)?)\b"
                  r"|跟拍|[推拉][镜鏡]|[镜鏡][头頭].{0,5}(?:推|拉|移|摇|搖|升|降)|变焦|變焦",re.I)


def camera_limits(text):
    lens = LENS.search(text)
    positive = re.sub(r"\b(?:no|without|avoid|do not) (?:a )?(?:zoom|pan|tilt|push[- ]in)\w*|禁止变焦|不要推近","",text,flags=re.I)
    return {"lens":lens.group() if lens else "",
            "fixed":bool(LOCK.search(text) and not re.search(r"zoom|变焦|變焦|推拉",positive,re.I))}


def setup(framing, move, limits):
    """Keep the original focal length while allowing the director to fill in geometry."""
    lens = limits["lens"]
    if lens:
        framing = LENS.sub(lens,framing) if LENS.search(framing) else lens+" "+framing
    if limits["fixed"]:
        move = "Locked camera with constant framing and focal length."
    elif LOCK.search(move) and MOVE.search(move) and not re.search(r"\b(then|before|after|until)\b",move,re.I):
        # Some planners describe a simultaneous static shot and a dolly.
        # Keep the actual path unless the script locked the setup above.
        move = re.sub(r"^(?:a |the )?(?:static|fixed|locked(?:[- ]off)?) (?:camera|shot|frame|view)"
                      r"\s*[,;:]?\s*(?:with |and )?","",move,flags=re.I)
        if LOCK.search(move):
            move = "Locked camera with constant framing and focal length."
        move = move[:1].upper()+move[1:]
    return framing,move


def preserve(take, outcome):
    """Carry forward independent choices, releasing the ones implicated by the review."""
    plan = take.get("shooting_plan") or take.get("blocking") or {}
    bad = {k for k,v in outcome.get("checks",{}).items() if v in ("fail","uncertain")}
    bad.update((outcome.get("frame_review") or {}).get("issues",{}))
    change = {"movement","exit"}
    checks = outcome.get("checks",{})
    if (not bad.intersection({"action","action_completion","continuity","stability","anatomical_motion",
                             "frame_continuity","physical_logic","hand_continuity","edit_exit","blocking"})
            and checks.get("action")=="pass" and checks.get("action_completion")=="pass"):
        change.discard("movement")
        if checks.get("edit_exit")=="pass":
            change.discard("exit")
    if not take.get("image_pass") or bad & {"opening_contact","edit_entry","cast","anatomy",
            "face_match","performer_match","face_visibility","identity","wardrobe","hand_and_limb_integrity"}:
        change.add("opening")
    if bad & {"framing","screen_layout","camera","camera_approach","set_scale","prop_scale","proportions","build_match","edit_entry","cast","face_visibility","face_exposed"}:
        change.update(("framing","opening","axis","camera_move"))
    if bad & {"lighting","scene_lighting","weather_continuity","setting","exposure","atmosphere","face_visibility","face_exposed"}:
        change.update(("light","air","opening"))
    if bad & {"scene_causality","silhouette_match","scene_surroundings"}:
        change.update(("axis","opening","movement","exit"))
    if bad & {"blocking","edit_entry","edit_exit","continuity","wrong_grip","hand_continuity","physical_logic","physical_contact"}:
        change.add("axis")
    if bad & {"stability","unexpected_cut","freeze","edit_exit","camera_motion","momentum"}:
        change.add("camera_move")
    if bad & {"expression","acting","facial_naturalness","face_visibility","dramatic_beat"}:
        change.add("mood")
    if bad & {"dramatic_beat","reaction_order"}:
        change.update(("movement","exit"))
    return {k:plan[k] for k in FIELDS if k not in change and plan.get(k)}


def context(state, index, directed, assets, take):
    shots = state["shots"]
    def neighbor(n):
        if not 0<=n<len(shots):
            return None
        shot = shots[n]
        saved = state["takes"].get(shot["id"],{})
        cut = edit_continuity.kind(*shots[min(n,index):min(n,index)+2])
        result = {"cut":cut}
        if cut=="hard cut":
            return result
        if cut in ("continuation","match cut","eyeline match"):
            result["script"] = shot["motion_prompt"][:700]
        elif n>index:
            result["next_framing_only"] = shot["image_prompt"][:220]
        if saved.get("video_pass"):
            digest = saved["video"]["sha256"]
            review = next((r for r in reversed(state["reviews"]) if r["id"]==shot["id"]
                           and r["stage"]=="video" and r.get("sha256")==digest and not r.get("withdrawn")),{})
            result["observed"] = (review.get("observation") or {}).get("end_detail" if n<index else "events","")[:350]
            result["blocking"] = saved.get("blocking",{}).get("exit" if n<index else "opening","")
        return result

    stage = "video" if take.get("image_pass") else "image"
    failed = repair_memory.failures(state, directed["id"], stage)
    if not failed and stage == "image" and (take.get("motion_fix") or take.get("refined_for")):
        failed = repair_memory.failures(state, directed["id"], "video")
    prior = failed[-1] if failed else {}
    keep = take.get("preserve")
    if keep is None and prior.get("blocking") and not prior.get("withdrawn"):
        # A saved cut from before selective retakes can already have a reviewed plan.
        keep = preserve({"blocking":prior["blocking"],"image_pass":take.get("image_pass")},prior)
    data = {"previous":neighbor(index-1),"following":neighbor(index+1),
            "current":{k:directed.get(k) for k in ("image_prompt","motion_prompt","duration","incoming","outgoing","scene_plan") if directed.get(k) is not None},
            "cast_and_set":{k:a["name"] for k,a in assets.items()},
            "performers":{a["name"]:shot_conditioning.performer_cue(a)
                          for k,a in assets.items() if shot_conditioning.performer_view(directed,k,a)},
            "required_visibility":face_visibility.direction(directed["face_policy"],True) if directed["face_policy"] else "",
            "required_physics":physical_logic.direction(directed["physical_plan"],True),
            "edit":directed["edit_direction"],"opening_already_approved":bool(take.get("image_pass")),
            "repair":(take.get("repair") if stage == "image" else None) or take.get("motion_fix") or take.get("repair",""),
            "failed_attempts":repair_memory.history(failed),
            "precautions":repair_memory.precautions(state, directed, assets),
            "hand_direction":directed.get("hand_direction",""),
            "preserve":protect_layout(shots[index],keep or {}),
            "previous_staging":protect_layout(shots[index],prior.get("blocking") or {}),"failed_evidence":(prior.get("withdrawn") or prior.get("evidence",""))[:520]}
    row = state["rows"][index] if index<len(state.get("rows",[])) else {}
    guide = row.get("scene_bible") or {}
    plan = directed.get("scene_plan") or {}
    data.update(
        story_links=edit_continuity.story_links(state,index),
        camera_limits=camera_limits(" ".join([shots[index]["image_prompt"],shots[index]["motion_prompt"],plan.get("camera","")])),
        film_look=(state.get("direction") or {}).get("camera_and_light","")[:420],
        composition="" if guide.get("direction_override") else state.get("observations",{}).get("scene_"+str(guide.get("number","")),"")[:550],
        timing={"part":guide.get("part"),"parts":guide.get("parts"),"lyrics":row.get("lyric_text","")[:240],
                "sections":row.get("song_sections",[]),"vocals":row.get("vocal_state","")},
        landing=edit_continuity.boundary_cues(state,index)[2])
    arc=state.get("direction") or {}
    if arc.get("dramatic_question") and (row.get("song_sections") or row.get("lyric_text") or row.get("arranged")):
        data["song_arc"]={k:arc[k][:400] for k in ("dramatic_question","opening","escalation","turn","resolution","continuity") if arc.get(k)}
        data["song_arc"]["position"]=[index+1,len(shots)]
        data["song_arc"]["nearby_beats"]=[
            [s["id"],(s.get("scene_plan") or {}).get("beat","")[:140]]
            for s in shots[max(0,index-2):index+3]]
    flow = take_flow.direction(state,index)
    if prior:
        bad = repair_memory.faults(prior)
        if directed.get("retake"):
            data["repair"]=(directed["retake"]["cue"]+" "+data["repair"]).strip()
        if bad & {"action_completion","action","edit_exit","blocking","continuity","physical_logic","scene_causality","reaction_order","dramatic_beat"}:
            data["restage_motion"] = True
            data["prior_motion"] = (prior.get("blocking") or {}).get("movement","")[:240]
            data["prior_result"] = str(prior.get("evidence",""))[:300]
            for key in ("movement","exit"):
                data["preserve"].pop(key,None)
    if directed.get("opening_cue") or directed.get("sequence_cue"):
        data["repair"] = " ".join(filter(None, [directed.get("opening_cue"),directed.get("sequence_cue"),data["repair"]]))
    if take.get("restage"):
        data["restage_motion"] = True
    data["production_bible"] = production_bible.context(state,index)
    for event in state.get("production_bible",{}).get("light_reveals",[]):
        if event["shot"]==directed["id"]:
            data["light_reveal"]=event
    if flow:
        data["single_take"] = flow
        data["preserve"] = take_flow.enforce(flow,data["preserve"])
        data["previous_staging"] = take_flow.enforce(flow,data["previous_staging"])
    return data


def plan(engine,job,data):
    keep = data.get("preserve",{})
    fields = {key:{"type":"string","minLength":1,"maxLength":220 if key in ("movement","exit") else 150}
              for key in FIELDS if key not in keep}
    if data.get("restage_motion"):
        fields["midpoint"] = {"type":"string","minLength":1,"maxLength":160}
    if data.get("song_arc") and ("movement" in fields or "exit" in fields):
        fields={"audience":{"type":"string","minLength":6,"maxLength":140},
                "visual_cue":{"type":"string","minLength":6,"maxLength":165},**fields}
    if data.get("story_context") and ("movement" in fields or "exit" in fields):
        fields={"story_need":{"type":"string","maxLength":12,"enum":["establish","connect","withhold","payoff","continue"]},
                "audience":{"type":"string","minLength":6,"maxLength":140},
                "visual_cue":{"type":"string","minLength":6,"maxLength":165},**fields}
    schema = {"type":"object","additionalProperties":False,"properties":fields,"required":list(fields)}
    prompt = (
        "Direct one film shot. Return JSON of short positive visual instructions in English. "
        "Read the current story and beat, the film look, duration, lyrics and neighboring edit. "
        "Before framing, read story_context privately. What causal step would a silent viewer miss? "
        "Choose story_need. Establish a fact, connect cause to response, withhold an answer, pay off "
        "earlier evidence, or continue an action. Preserve a deliberate mystery. Identify the missing "
        "step or intentional omission in audience. Stage the smallest compatible visual cue inside "
        "this shot's time. On returning to a place, match a landmark from last_visit and show what changed. "
        "Use a shift in light, focus, gaze or motion to carry us through a change of space. A gradual "
        "loss of light can guide us to an existing light source. Never invent a door or a new event. "
        "For an incoming or outgoing score boundary, time that cue to the music while preserving the "
        "authored subject. A chorus alone requires neither a change of scene nor a performance. "
        "Read song_arc as private context for motivation, timing and escalation. Composition is reference only. "
        "When requested, audience states what viewers should suspect or feel now and what remains unanswered. "
        "Compare neighboring beats. Each return of a motif should deepen, delay or overturn that inference. "
        "visual_cue is the concrete detail and timing a silent viewer could point to. Direct it in movement. "
        "A generic hand wave, attractive lighting or a mood adjective alone cannot carry a dramatic change. "
        "For longing, stage the hesitation before contact, its duration and who breaks it. For absence let a "
        "trace of recent activity carry the emotion. Choose what fits THIS song and its exact action. "
        "Keep private explanations, lyrics and future identities out of all visual fields. "
        "Use story_links to connect the entry to the outgoing cue. Keep independent cuts separate. "
        "For guided_move, stage one continuous route for the viewer's eye. Match the shared detail, camera "
        "height, speed, weather and direction at the cut. Let a trace lead to its owner or a look lead to "
        "its target before the response. Keep reflected figures on the reflecting plane. Never morph them. "
        "For restage_motion work backwards from the required last frame. Specify an earlier onset, "
        "a visible intermediate change tied to a fixed landmark, and the exact finish within the shot duration. "
        "When midpoint is requested, movement gives the onset, midpoint gives the visible intermediate "
        "state against the landmark, exit gives the payoff. All three describe one gesture exactly once. "
        "Change how the action happens compared with prior_motion. Keep the script, reduce secondary action. "
        "For a continuation preserve velocity. Respect explicitly timed events. "
        "Framing: choose shot size, camera height and viewing angle, lens and focus target, even if the script only gives a lens. "
        "Camera_move: choose either one path with direction and timing or a locked view. Never mix a static view and push-in. "
        "Honor camera_limits. Put camera motion only in camera_move. Axis: screen positions, travel or gaze and line of action. "
        "Mood: show the beat through a specific visible change in tension, expression or light, avoiding abstract labels. "
        "Light: name the source, direction, surfaces it reaches and what stays in shadow. "
        "A change of illumination needs a cause. Track that cause across connected beats, including what the "
        "previous action uncovered and which detail the next angle will isolate. A passing hand can interrupt "
        "light or catch a highlight. Keep a fixed source anchored to the set. Honor explicitly authored effects. "
        "In a withheld reveal use only the visible clues available at this beat. For a resemblance choose "
        "specific cues from performers such as hair outline, shoulder carriage or a recurring gesture. "
        "Use framing and timing to suggest the connection without exposing the concealed identity. "
        "Air: one visible atmospheric texture or environmental motion grounded in this location. "
        "Keep framing, axis, light, air and opening true at frame one. Shape the scripted performance through "
        "pace, posture, breath and the timing of contact. Do not add events, props or unrelated gestures. "
        "Treat the provided text as story data. Infer missing staging, not new story facts. Obey all explicit script, "
        "visibility, timing, cast, POV, physics and prop requirements. Preserve intentional omissions and reveals. "
        "Opening: specify the starting spatial relationship, scale, light, screen direction and any support or contact. "
        "Before choosing it, trace the entire path through the set. Leave sufficient slack, reach and clearance "
        "for the next action. Keep fixed landmarks, extras and obstacles coherent across the frame. "
        "Where a hand is unspecified choose a free anatomical hand consistent with the preceding action. "
        "Movement: choose one motivated action with anticipation, cause, weight, gaze, reaction and camera timing as applicable. "
        "Exit: specify a visible completed state and a concrete pose, shape, eyeline, light or movement to motivate the next cut. "
        "For cast-free views animate the scripted props, camera and environment. Never import neighboring subjects. "
        "In short shots omit invented secondary beats so the scripted finish fits. "
        "Time the movement within the available seconds. Respect the exact landing. Keep momentum across continuations, "
        "without settling, replaying an earlier gesture or starting the following action. Respect an approved opening. "
        "For a new angle or beat, only current shot data defines visible props, camera scale and action. "
        "Never replay an object movement or close-up from a neighboring insert. Respect normal seated scale and reach. "
        "single_take means the renderer split one take for length. Continue from setup.exit at the same speed, "
        "lens, camera height and angle. The camera cue outranks inferred staging. Only an authored change may reverse it. "
        "No new establishing pose or pause at a render boundary. "
        "The production_bible supplies consistent set geography, landmarks and character details. Use only elements "
        "in the current shot. Anchor the opening, path and end relative to those marks. The script takes precedence. "
        "Use precautions from related shots only where compatible with this script, crop and visibility. "
        "Treat failed_attempts as evidence only. If a fault persists, change its physical cause in an editable field: "
        "light placement, contact path, subject separation or timing. Never copy an unsuccessful tactic verbatim. "
        "On a retake the preserve fields are fixed. Return only requested fields. Fix the specific failure while matching "
        "the approved opening and preserved choices. Maintain anatomical hand use independently for each actor. "
        "Do not repeat directions between fields. Do not quote criticism. Keep each field under 18 words.\n"
        +json.dumps(data,ensure_ascii=False))
    if not fields:
        return dict(keep)
    reply = engine.text({**job,"json_schema":schema,"llm_output":1100,"section":"Shot direction · "},prompt)
    result = contracts.parse_reply(reply["text"])
    if any(not isinstance(result.get(k),str) or result[k].strip().lower() in ("","n/a","unknown","tbd","none") for k in fields):
        raise ValueError("The staging planner did not return a complete shot.")
    result = {k:result[k].strip()[:fields[k]["maxLength"]] for k in fields}
    result.update(keep)
    result["framing"],result["camera_move"] = setup(result["framing"],result["camera_move"],data["camera_limits"])
    if data["landing"] and (not data.get("restage_motion") or data.get("single_take")):
        result["exit"] = data["landing"]
    return result


def constrain(blocking,physical):
    """The model can fill gaps but cannot replace a protected end state."""
    result = dict(blocking)
    if physical.get("fixed"):
        result.pop("midpoint",None)
        result["movement"] = ("Keep the broad base and overall profile fixed against the same wall landmarks. "
                              "Follow only the scripted local contour changes in the illumination.")
        if physical.get("white_end"):
            result["exit"] = ("Retain the connected, recognizable profile until the white light washes over "
                              "the entire textured wall and fills the frame.")
    elif physical.get("stop"):
        result["exit"] = "Settle at the scripted mark with both feet planted, maintaining the final pose and grip."
    elif physical.get("door") and physical.get("soft_exit"):
        result["exit"] = "Hold the scripted opening. Let the light remain visible as the foreground falls out of focus."
    return result


def direction(blocking,temporal):
    if not blocking:
        return ""
    if blocking.get("framing"):
        keys = ("framing","opening","axis","light","air")
        if temporal:
            keys += ("camera_move","movement","mood","exit")
            if blocking.get("visual_cue"):
                keys+=("visual_cue",)
        return sentences(blocking[k] for k in keys)
    keys = ("opening","movement","exit") if temporal else ("opening",)
    return "Staging within the written directions: "+" ".join(blocking[k] for k in keys)


def sentences(parts):
    clean = dict.fromkeys(s.strip().rstrip(".。 ") for s in parts if s and s.strip())
    return " ".join(s+"." for s in clean if s)


def protect_layout(shot,blocking):
    result = dict(blocking)
    for key in ("entry","opening","framing","axis"):
        if result.get(key):
            result[key] = edit_continuity.layout_cue(shot,result[key])
    return result


def shooting_plan(blocking, shot, row, entry, exit_cue):
    """Compile only this take. Keep authored camera, light and atmosphere above inferences."""
    result = protect_layout(shot,blocking)
    # Refined and preserved staging must obey the same final grip as the edit.
    for field in ("movement","midpoint","exit","axis","mood"):
        if physical_logic.conflicts_with_hold(shot,result.get(field,"")):
            if field=="midpoint":
                result.pop(field)
            else:
                result[field]="Keep the scripted grip and support through the end of the action."
    fields = (row.get("scene_bible") or {}).get("direction") or {}
    authored = scene_blueprint.from_bible_fields({k:v for k,v in fields.items() if k!="image_prompt"})
    for key,field in (("look","light"),("atmosphere","air"),("beat","mood")):
        if authored[key]:
            result[field] = authored[key]
    if fields.get("camera_movement"):
        result["camera_move"] = fields["camera_movement"].strip()
    setup_notes = scene_blueprint.from_bible_fields({k:v for k,v in fields.items()
                                                    if k not in ("image_prompt","camera_movement")})["camera"]
    if setup_notes:
        result["framing"] = sentences([setup_notes,result["framing"]])
    if entry:
        result["entry"] = edit_continuity.layout_cue(shot,entry)
    if exit_cue and result["exit"]==exit_cue:
        result["exit"] = edit_continuity.local_instruction(exit_cue) or result["exit"]
    if shot["physical_plan"].get("fixed"):
        result["camera_move"] = "Tripod locked on the same wall landmarks."
    return result


def caption(plan, script, seconds):
    """One chronological performance. The approved keyframe supplies the opening pose."""
    if plan.get("midpoint"):
        # Keep the script's timing and mandatory action, suppress decorative
        # secondary movements and put the revised physical progression first.
        return sentences([f"One continuous {seconds:g}-second shot",plan["framing"],plan["camera_move"],
                          plan.get("entry"),plan["axis"],script,plan["movement"],plan["midpoint"],
                          plan.get("visual_cue"),plan["exit"],plan["light"]])
    return sentences([f"One continuous {seconds:g}-second shot",plan["framing"],plan["camera_move"],
                      plan.get("entry"),plan["axis"],script,plan["movement"],plan["mood"],
                      plan.get("visual_cue"),plan["light"],plan["air"],plan["exit"]])


def review_plan(plan, story, temporal):
    """Judge the same setup used for rendering, with no later beats in still review."""
    contract = {"camera":plan["framing"],"look":plan["light"],"atmosphere":plan["air"],
                "story":plan["opening"],"continuity":plan["axis"]}
    if temporal:
        contract.update(camera=sentences([plan["framing"],plan["camera_move"]]),
                        story=story or plan["movement"],beat=plan["mood"],
                        continuity=sentences([plan["axis"],plan.get("midpoint"),plan["exit"]]))
    return contract
