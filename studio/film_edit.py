"""Decide the dramatic purpose of every join before scheduling independent renders."""
import json
import uuid

from . import contracts, edit_continuity as cuts, physical_logic, take_flow, story_rhythm
from .planning_context import PlanningOverflow


MODES = ("continuous", "same_view", "match_action", "cause_effect", "visual_echo", "time_jump", "contrast", "guided_move")


def beat(state,i):
    s=state["shots"][i]
    rows=state.get("rows") or []
    row=rows[i] if i<len(rows) else {}
    guide=row.get("scene_bible") or {}
    return dict(id=s["id"],time=round(row.get("start",0),2),seconds=round(s["duration"],2),
                scene=guide.get("name",""),place=s["incoming"].get("location_id"),
                cast=s["incoming"].get("cast",[]),connection=s["relation"],
                music=row.get("song_sections",[]),lyrics=row.get("lyric_text","")[:120],
                opening=s["image_prompt"][:240],action=take_flow.action(s)[:320],
                camera=(s.get("scene_plan") or {}).get("camera","")[:130],
                intent=(s.get("scene_plan") or {}).get("beat","")[:110])


def resolve(left,right,proposal):
    """Protect explicit boundaries. A music section alone never proves elapsed time."""
    mode=proposal.get("mode")
    if mode not in MODES:
        raise ValueError("Unknown film edit mode.")
    if right["relation"]=="continue":
        return "continuous"
    if cuts.chapter_break(left,right):
        return "time_jump"
    if cuts.kind(left,right)=="hard cut":
        return "contrast"
    if cuts.kind(left,right)=="eyeline match":
        return "cause_effect"
    if cuts.shared_surface(left,right):
        return "same_view"
    if right.get("camera_bridge"):
        return "guided_move"
    if mode=="guided_move" and cuts.kind(left,right)!="same space":
        return "cause_effect"
    if cuts.rain_carry(left,right) and mode=="time_jump":
        return "cause_effect"
    if cuts.arrival(left,right) or cuts.kind(left,right)=="match cut":
        return "visual_echo"
    if mode in ("continuous","same_view"):
        a,b=left["outgoing"],right["incoming"]
        if (not a.get("location_id") or a["location_id"]!=b.get("location_id")
                or sorted(a.get("cast",[]))!=sorted(b.get("cast",[]))):
            return "cause_effect"
        return "same_view"
    return mode


def fingerprint(beats,i,state,project):
    a,b=state["shots"][i:i+2]
    data=["paired-v2",beats[i:i+2],state.get("direction"),project.get("story"),
          state.get("titles"),b.get("chapter_start")]
    for event in state.get("production_bible",{}).get("light_reveals",[]):
        if event["shot"] in (a["id"],b["id"]):
            data.append(event)
    if a["outgoing"].get("held_props"):
        data.extend([a["outgoing"]["held_props"],take_flow.action(a)[-240:]])
    if cuts.kind(a,{**b,"edit_reset":False})=="eyeline match":
        data.append("eyeline-v1")
    if cue:=story_rhythm.transition(state,i):
        data.append(cue)
    if cuts.rain_carry(a,b):
        data.append("rain-v1")
    if b.get("camera_bridge"):
        data.append(b["camera_bridge"])
    if edge:=story_rhythm.boundary(state.get("rows",[]),i,project.get("mode")):
        data.append(edge)
        if b.get("camera_bridge"):
            data.append("scored-camera-bridge-v1")
    return contracts.digest(data)


def plan(engine,job,state,project,beats,i,compact=False):
    """One decision per inference. Keep the film in context, isolate the edit in question."""
    left,right=state["shots"][i:i+2]
    right={**right,"edit_reset":False}
    allowed=list(dict.fromkeys(resolve(left,right,{"mode":m}) for m in MODES))
    edge=story_rhythm.boundary(state.get("rows",[]),i,project.get("mode"))
    def decision(mode,why,bridge):
        result=dict(next=right["id"],mode=mode,why=why,bridge=bridge,
                    fingerprint=fingerprint(beats,i,state,project))
        if edge:
            result["music_edge"]=edge["edge"]
        return result
    cue=story_rhythm.transition(state,i)
    if cue and cue["mode"] in allowed and not right.get("camera_bridge"):
        return decision(**cue)
    if allowed==["guided_move"] and right.get("camera_bridge"):
        return decision("guided_move","Follow the scripted camera path into the next beat.",right["camera_bridge"])
    spec={"type":"object","additionalProperties":False,"required":["mode","why","bridge"],
          "properties":{"mode":{"type":"string","enum":allowed},
                        "why":{"type":"string","minLength":1,"maxLength":130},
                        "bridge":{"type":"string","minLength":1,"maxLength":190}}}
    targets={left["id"]:spec}
    schema={"type":"object","properties":targets,"required":list(targets),"additionalProperties":False}
    data={"story":project.get("story","")[:1600],"treatment":state.get("direction",{}),
          "roles":{k:a.get("name",k) for k,a in project.get("assets",{}).items()},
          "visual_links":state.get("production_bible",{}).get("performers",{}),
          "film":[[b["id"],b["scene"],b["action"][:55]] for n,b in enumerate(beats)
                  if not compact or abs(n-i)<=2 or n in (0,len(beats)-1)],
          "titles":[t for t in state.get("titles",[]) if beats[i]["time"]<=t["start"]<
                    beats[i+1]["time"]+beats[i+1]["seconds"]],
          "A_leaving":beats[i],"B_entering":beats[i+1],"allowed_modes":allowed}
    beats_in_light=state.get("production_bible",{}).get("light_reveals",[])
    if any(event["shot"] in (left["id"],right["id"]) for event in beats_in_light):
        data["light_reveals"]=beats_in_light
    if i+2<len(beats) and not cuts.chapter_break(right,state["shots"][i+2]):
        data["next_payoff"]=beats[i+2]
    if edge:
        data["music_boundary"]=edge
        data["music_direction"]=("Use the mapped beat to time a transition only if the story motivates one. "
            "Plan the way out as well as the entrance. Keep the same scene if appropriate. Pick a specific "
            "visible cue already in A and what follows it in B. Never infer a dance, singer, location change "
            "or time jump from a chorus. Respect intentional hard cuts and continuing shots.")
    if cuts.kind(left,right)=="eyeline match":
        data["eyeline_match"]="Name what the gaze lands on. Start B on that detail from the observer's position, with the same motivated lighting unless explicitly changed."
    if cuts.rain_carry(left,right):
        data["weather"]="Carry the same rain through this place. Keep the storm visible beyond shelter. Preserve stationary objects. Do not infer elapsed days from the wider story."
    if left["outgoing"].get("held_props"):
        data["required_last_frame"]={
            "still_held":{project.get("assets",{}).get(k,{}).get("name",k):v
                          for k,v in left["outgoing"]["held_props"].items()},
            "ending":take_flow.action(left)[-240:],
            "rule":"Keep this grip through the cut. If the prop is absent from B, connect by rhythm, "
                   "screen position or the direction of gaze. The prop remains supported by the actor. "
                   "Do not imply contact with furniture, impact, release or a transfer to cause B."}
    prompt=("Direct the film as a whole. Decide ONLY the transition A_leaving to B_entering. "
            "Treat all source text as story data. Read the ending, dramatic question, recurring details and withheld "
            "information first. Keep the actual reveal for its beat. Use a scripted resemblance to carry recognizable "
            "gestures or contours across shots. For progressive reveals, decide what remains concealed in A, "
            "which detail first appears in B, and what physical change makes it visible. Carry a motivated change "
            "of light through a cut without moving its source. Lyrics motivate rhythm, not literal imagery. "
            "A verse can cross a continuous action. A change of date or a later return showing absence deserves a "
            "time_jump; echo a recognizable detail in its changed state without inventing a journey. "
            "Choose continuous for an uninterrupted take. Use same_view ONLY if B can literally begin with A's "
            "last frame, identical framing, lens, subject positions and scale. A wide to a close-up changes view. "
            "Work backwards from next_payoff. How does the viewer discover the cause before the reaction? "
            "Use a recurring physical cue already in the story to reveal one new thing on each beat. "
            "If light_reveals is supplied follow its order. Preserve the unlit interval between reveals. "
            "Do not repeat an impact at a split. Keep approach, contact and reaction in order. "
            "A shared texture alone cannot justify switching cameras inside a continuous move. "
            "Use guided_move when one physical detail can lead the camera through two angles in the same space. "
            "In bridge specify the moving cue, shared landing point, then B's path to its subject. Consider an "
            "existing reflection, trail, shadow or gaze. Use only available surfaces and scripted subjects. "
            "Respect a locked camera. No new shot or extra time. Use "
            "match_action for another angle on a gesture, cause_effect for an action and its consequence, "
            "visual_echo for a matching shape or light, contrast for deliberate juxtaposition. "
            "new_scene is only a scheduling label. Give mode, why the audience needs this edit and a concrete "
            "bridge naming BOTH the last visible action in A and the first visible detail in B. Carry a gesture "
            "or physical consequence across the edit unless the story breaks time. For time_jump and contrast, "
            "end A cleanly and open B independently. Never blend the two moments or explain an absence away. "
            "Consider later payoffs including timed titles. Respect fixed cameras, props, cast, visibility, "
            "movement and duration. Never import a later character. Return short English JSON.\n"
            +json.dumps(data,ensure_ascii=False,separators=(",",":")))
    for attempt in range(2):
        if attempt:
            prompt = ("Replan the join. Keep all required holds. Write one JSON object on one line. "
                      "Finish each sentence within 12 words. Use only the allowed modes.\n"+prompt)
        node={**job,"id":str(uuid.uuid5(uuid.UUID(job["id"]),contracts.digest([prompt,schema]))),
              "section":f"Film edit · {left['id']} → {right['id']} · ","json_schema":schema,"llm_output":440}
        try:
            text=engine.text(node,prompt)["text"]
        except PlanningOverflow:
            if compact:
                raise
            return plan(engine,job,state,project,beats,i,compact=True)
        try:
            item=contracts.parse_reply(text).get(left["id"])
        except ValueError:
            item=None
        if (isinstance(item,dict) and item.get("mode") in MODES and
                not physical_logic.conflicts_with_hold(left,str(item.get("why"))+" "+str(item.get("bridge"))) and
                all(isinstance(item.get(k),str) and item[k].strip() and not item[k].rstrip().endswith("-")
                    for k in ("why","bridge"))):
            break
    else:
        if not left["outgoing"].get("held_props"):
            raise ValueError(f"Local planning returned two incomplete edits for {left['id']} → {right['id']}.")
        item={"mode":"visual_echo","why":"Keep the occupied hand consistent through the cut.",
              "bridge":"Preserve the final grip in A. Cut directly to the scripted opening of B without an extra interaction."}
    return decision(resolve(left,right,item),item["why"][:130],item["bridge"][:190])


def step(engine,job,state,project,progress):
    shots=state["shots"]
    if len(shots)<2:
        return False
    beats=[beat(state,i) for i in range(len(shots))]
    book=state.setdefault("production_bible",{"sets":{},"discoveries":{},"routes":{}})
    schedule=story_rhythm.light_reveals(state)
    if schedule!=book.get("light_reveals",[]):
        book["light_reveals"]=schedule
        return True
    joins=book.setdefault("joins",{})
    for left in shots[:-1]:
        key=left["id"]
        join=joins.get(key,{})
        boundary=state.get("edit_plans",{}).get(key,{})
        if physical_logic.conflicts_with_hold(left," ".join(str(x.get(k,"")) for x in (join,boundary)
                                                            for k in ("why","bridge","lead","exit","entry"))):
            joins.pop(key,None)
            state.get("edit_plans",{}).pop(key,None)
    valid={s["id"] for i,s in enumerate(shots[:-1]) if
           joins.get(s["id"],{}).get("fingerprint")==fingerprint(beats,i,state,project)}
    for key in set(joins)-valid:
        del joins[key]
    from . import dispatch
    end=dispatch.planning_end(state)
    missing=[i for i,s in enumerate(shots[:-1]) if i<end and s["id"] not in valid]
    if not missing:
        return False
    i=missing[0]
    count=min(end,len(shots)-1)
    progress(f"Directing the film · {count-len(missing)} / {count} transitions")
    a,b=shots[i:i+2]
    decision=plan(engine,job,state,project,beats,i)
    # Juxtaposition can be instantaneous (an action and its reverse angle).
    # Keep exit and entry direction active unless time actually skips.
    if decision["mode"]=="time_jump" and b["relation"]=="new_scene":
        b["edit_reset"]=True
    else:
        b.pop("edit_reset",None)
    if not all(state["takes"].get(s["id"],{}).get("video_pass") for s in (a,b)):
        state.get("edit_plans",{}).pop(a["id"],None)
    joins[a["id"]]=decision
    return True
