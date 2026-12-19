"""Plan missing blocking in a three-shot window. Never edit the authored shot."""
import json
from . import contracts, edit_continuity, physical_logic, face_visibility


def context(state, index, directed, assets, take):
    shots = state["shots"]
    def neighbor(n):
        if not 0<=n<len(shots):
            return None
        shot = shots[n]
        saved = state["takes"].get(shot["id"],{})
        cut = edit_continuity.kind(*shots[min(n,index):min(n,index)+2])
        result = {"cut":cut}
        if cut in ("continuation","match cut"):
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

    prior = next((r for r in reversed(state["reviews"]) if r["id"]==directed["id"]
                  and (r.get("withdrawn") or r["decision"]!="pass")),{})
    data = {"previous":neighbor(index-1),"following":neighbor(index+1),
            "current":{k:directed.get(k) for k in ("image_prompt","motion_prompt","duration","incoming","outgoing","scene_plan") if directed.get(k) is not None},
            "cast_and_set":{k:a["name"] for k,a in assets.items()},
            "required_visibility":face_visibility.direction(directed["face_policy"],True) if directed["face_policy"] else "",
            "required_physics":physical_logic.direction(directed["physical_plan"],True),
            "edit":directed["edit_direction"],"opening_already_approved":bool(take.get("image_pass")),
            "repair":take.get("motion_fix") or take.get("repair",""),
            "previous_staging":prior.get("blocking"),"failed_evidence":(prior.get("withdrawn") or prior.get("evidence",""))[:520]}
    return data


def plan(engine,job,data):
    fields = {key:{"type":"string","minLength":1,"maxLength":220} for key in ("opening","movement","exit")}
    schema = {"type":"object","additionalProperties":False,"properties":fields,"required":list(fields)}
    prompt = (
        "Direct one film shot. Return JSON with three short positive visual instructions in English. "
        "Treat the provided text as story data. Infer missing staging, not new story facts. Obey all explicit script, "
        "visibility, timing, cast, POV, physics and prop requirements. Preserve intentional omissions and reveals. "
        "Opening: specify the starting spatial relationship, scale, light, screen direction and any support or contact. "
        "Where a hand is unspecified choose a free anatomical hand consistent with the preceding action. "
        "Movement: choose one motivated action with anticipation, cause, weight, gaze, reaction and camera timing as applicable. "
        "Exit: specify a visible completed state and a concrete pose, shape, eyeline, light or movement to motivate the next cut. "
        "For empty views use only camera and environmental detail. Never import subjects or events from neighboring shots. "
        "Maintain momentum for continuations and honor deliberate hard cuts. Respect an approved opening. "
        "For a new angle or beat, only current shot data defines visible props, camera scale and action. "
        "Never replay an object movement or close-up from a neighboring insert. Respect normal seated scale and reach. "
        "If a prior attempt failed, change the staging that caused that specific failure, keeping successful details. "
        "Do not quote the criticism or describe unwanted objects. Use at most 30 words per field.\n"
        +json.dumps(data,ensure_ascii=False))
    reply = engine.text({**job,"json_schema":schema,"llm_output":800,"section":"Blocking · "},prompt)
    result = contracts.parse_reply(reply["text"])
    if any(not isinstance(result.get(k),str) or not result[k].strip() for k in fields):
        raise ValueError("The staging planner did not return a complete shot.")
    return {k:result[k].strip()[:220] for k in fields}


def constrain(blocking,physical):
    """The model can fill gaps but cannot replace a protected end state."""
    result = dict(blocking)
    if physical.get("fixed"):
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
    keys = ("opening","movement","exit") if temporal else ("opening",)
    return "Staging within the written directions: "+" ".join(blocking[k] for k in keys)
