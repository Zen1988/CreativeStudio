"""One camera path across render segments. Keep chapter and authored edit boundaries."""
import re

from . import camera_motion


OLD = "Continue from the previous ending. Keep the current pose and expression until the next action."
CARRY = "Already in motion at the join. Carry the incoming pose, momentum, lens and light without a restart."
CUT = re.compile(r"\b(?:cut(?:s)? to|hard cut|jump cut|smash cut|match cut|fade (?:out|in)|new chapter|flashback)\b|硬切|骤切|切到|切入|切至|转场|闪回|换景",re.I)
LINK = re.compile(r"一镜到底|一鏡到底|连续跟拍|接上镜|延续上镜|同一机位继续|\b(?:unbroken take|same continuous shot|without a cut|continue the (?:take|shot|tracking|camera))\b",re.I)
STOP = re.compile(r"镜头停|镜头定住|停止后退|停止推进|\b(?:camera|dolly|push|pullback|zoom) (?:comes to a stop|stops|settles|holds)\b",re.I)
PATHS = {
    "back":"Keep dollying backward smoothly. More space enters at both edges as the original landmarks shrink.",
    "forward":"Keep moving forward smoothly on the same axis. The same landmarks grow progressively.",
    "locked":"Keep the camera locked. Hold the same lens, scale, angle and background landmarks.",
    "focus":"Keep the framing stable. Continue shifting the plane of focus without changing camera distance.",
}


def link(a,b):
    """Join compatible neighboring Bible entries. Split segments are linked separately."""
    left,right = a["scene_bible"],b["scene_bible"]
    if (not left.get("location_id") or left["location_id"]!=right.get("location_id")
            or left.get("cast")!=right.get("cast") or left.get("props",[])!=right.get("props",[])
            or right.get("has_picture")):
        return False
    x,y = left["direction"],right["direction"]
    sections = [set(str(v).casefold() for v in slot.get("song_sections",[]) if "candidate" not in str(v).casefold())
                for slot in (a,b)]
    if all(sections) and sections[0].isdisjoint(sections[1]):
        return False
    start,end = y["image_prompt"].strip(),x["motion"].strip()
    if CUT.search(end+" "+start) or re.search(r"黑场|全黑|片名|字幕|片尾|\b(?:credits|title card|blackout)\b",end+" "+start,re.I):
        return False
    explicit = LINK.search(" ".join([end,start,y.get("continuity",""),y["motion"]]))
    return bool(explicit or (start and start==x["image_prompt"].strip()
                and x.get("camera_angle")==y.get("camera_angle")
                and x.get("shot_size")==y.get("shot_size")))


def action(shot):
    return shot.get("motion_prompt","").removeprefix(shot.get("image_prompt","")).replace(OLD,"").replace(CARRY,"").strip()


def path(text):
    if re.search(r"缓慢后退|緩慢後退|镜头后移|拉远|鏡頭後退",text) and not re.search(r"(?:他|她|人|角色)缓慢后退",text):
        return "back"
    return camera_motion.expected({"motion_prompt":text},{})


def direction(state,index):
    shots = state["shots"]
    current = shots[index]
    incoming = bool(index and current.get("relation")=="continue")
    outgoing = index+1<len(shots) and shots[index+1].get("relation")=="continue"
    if not (incoming or outgoing):
        return {}
    rows = state.get("rows") or []
    guide = rows[index].get("scene_bible",{}) if index<len(rows) else {}
    fields = guide.get("direction") or {}
    script = action(current)
    mode = path(script) or path(fields.get("camera_movement",""))
    if STOP.search(script):
        mode = ""
    # A lock at the end of a split description can govern the whole setup.
    if not mode and not STOP.search(script) and path(fields.get("motion",""))=="locked":
        mode = "locked"
    prior = {}
    if incoming:
        left = shots[index-1]
        prior = state.get("takes",{}).get(left["id"],{}).get("shooting_plan") or {}
        if not mode and not STOP.search(script+" "+action(left)) and not re.search(r"转向|摇镜|变焦|换机位|\b(?:pan|tilt|reverse|settle|stop|crane|orbit)\b",script,re.I):
            mode = path(action(left)) or path(prior.get("camera_move",""))
    setup = {k:prior[k] for k in ("framing","axis","camera_move","light","exit") if prior.get(k)}
    if filmed:=current.get("filmed_entry"):
        # Actual movement wins over an earlier plan for a static establishing shot.
        mode=path(script) or ""
        setup={"exit":filmed["landmarks"]+" "+filmed["movement"]}
    return {"incoming":incoming,"outgoing":outgoing,"mode":mode,"setup":setup,
            "stop":bool(STOP.search(script)),
            "cue":PATHS.get(mode,""),"action":script}


def conflict(flow,text):
    mode = flow.get("mode")
    if not mode:
        return False
    other = path(text)
    if other and other!=mode:
        return True
    if mode in ("back","locked","focus") and re.search(
            r"\b(?:glides?|moves?|travels?|tracks?|advances?) (?:forward|toward|closer|inward)|fills? (?:the )?frame|grow[s]? larger|tighten[s]? (?:on|the)",text,re.I):
        return True
    return bool(mode in ("forward","locked","focus") and re.search(
        r"\b(?:retreats?|recedes?|glides? back|widens?|shrinks?)\b",text,re.I))


def boundary(flow,entry,lead,exit_cue):
    if not flow:
        return entry,lead,exit_cue
    if flow["incoming"]:
        entry = CARRY+" "+flow["setup"].get("exit","")
    if flow.get("stop"):
        lead,exit_cue = "",flow["action"]
    elif flow["outgoing"]:
        lead = "Carry the action through this internal join at its existing speed."
        exit_cue = flow["cue"] or "Continue the scripted beat through the join without a terminal pause."
    elif conflict(flow,lead+" "+exit_cue):
        lead,exit_cue = flow["cue"],flow["action"] or flow["cue"]
    return entry,lead,exit_cue


def enforce(flow,plan):
    if not flow or not plan:
        return plan
    result = dict(plan)
    if flow["incoming"]:
        source = flow["setup"]
        if source.get("framing") and "framing" in result:
            result["framing"] = source["framing"]
        if "opening" in result:
            result["opening"] = source.get("exit") or CARRY
    if flow["cue"] and "camera_move" in result:
        result["camera_move"] = flow["cue"]
    for key in ("axis","movement","exit","entry","opening","mood","framing"):
        if result.get(key) and conflict(flow,result[key]):
            result[key] = (flow["action"] if key in ("movement","exit") else "") or flow["cue"]
    if flow["outgoing"] and "exit" in result and not flow.get("stop") and not CUT.search(flow["action"]):
        result["exit"] = (result["exit"] or flow["action"])+" Continue seamlessly across the join."
    return result
