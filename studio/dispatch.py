"""Keep compatible renders together within one numbered group. ComfyUI has one GPU queue."""
import copy
import re
from . import edit_continuity


def window(state):
    """Find the first group with unfinished footage or an unresolved internal cut."""
    shots=state["shots"]
    size=state.get("sequence_size")
    if not size or not shots:
        return len(shots),None
    numbers={}
    ordinals=[numbers.setdefault(re.sub(r"(?:_ext\d+)+$","",s["id"]),len(numbers)) for s in shots]
    index=next((i for i,s in enumerate(shots) if not state["takes"].get(s["id"],{}).get("video_pass")),len(shots)-1)
    if state.get("sequence_reviews"):
        # An incoming cut belongs to the group containing its right side.
        pending=next(edit_continuity.pending(state),None)
        if pending:
            index=min(index,pending[0]+1)
    limit=state.get("through_shot")
    stop=next((n for n,s in enumerate(shots) if s["id"]==limit),None) if limit else None
    if limit and stop is None:
        raise ValueError("The end of the requested shot group changed.")
    if stop is not None:
        index=min(index,stop)
    first=ordinals[index]//size*size
    last=min(first+size,len(numbers),ordinals[stop]+1 if stop is not None else len(numbers))
    end=next((i for i,n in enumerate(ordinals) if n>=last),len(shots))
    active=state.get("blocked") or next((k for k in state.get("batch") or []
                                         if not state["takes"].get(k,{}).get("video_pass")),None)
    if active not in {s["id"] for i,s in enumerate(shots[:end]) if ordinals[i]>=first}:
        active=shots[index]["id"]
    return end,dict(first=first+1,last=last,active=active)


def sequence_end(state):
    return window(state)[0]


def sequence_status(state):
    return window(state)[1]


def planning_end(state):
    return sequence_end(state)


def ready(state):
    # An already reviewed immediate predecessor is usable even when a more
    # distant shot is on hold. Its incoming join must still pass before release.
    waiting=False
    for i,shot in enumerate(state["shots"][:sequence_end(state)]):
        if shot["relation"]=="new_scene" and not edit_continuity.waits_for_exit(state,i):
            waiting=False
        take=state["takes"].get(shot["id"],{})
        if take.get("video_pass"):
            if state.get("sequence_size"):
                waiting=False
                if i:
                    left=state["shots"][i-1]["id"]
                    prior=state.get("edits",{}).get(left,{})
                    if prior.get("held") and prior.get("next")==shot["id"] and not edit_continuity.separate_timeline(state,i):
                        waiting=True
            continue
        if waiting:
            continue
        waiting=True
        if not take.get("hold") and not take.get("after_step"):
            yield i,shot,take


def phase(take):
    pool=take.get("opening_pool")
    if pool and len(pool["items"])<pool["size"]:
        return 1
    family = "video" if take.get("image_pass") else "image"
    if take.get(family):
        return 2  # review after the render group
    return 1 if (take.get("blocking") or {}).get("framing") else 0


def group(state,project,recover):
    """Select one model family for a group. Never switch an in-flight graph."""
    candidates = list(ready(state))
    available = {s["id"]:t for _,s,t in candidates if not t.get("deferred")}
    batch = [key for key in state.get("batch",[]) if key in available]
    if not batch:
        active = [key for key,t in available.items() if phase(t)==2]
        if active:
            batch = active[:3]
        else:
            # Preparing a recovery can invalidate an approved image. Preview
            # on a copy so unselected repairs retain their full attempt budget.
            repairs = {}
            for index,shot,take in candidates:
                if not take.get("deferred") or take.get("recovery"):
                    continue
                candidate = copy.deepcopy(take)
                candidate.pop("deferred")
                recover(candidate,shot,project,index)
                repairs[shot["id"]] = candidate
            priority = [k for k,t in available.items() if t.get("priority")]
            normal = [k for k in available if k not in priority]
            # Alternate the lead when older repairs and first-pass work need
            # different models. Give explicit retakes the first seat.
            lead = (priority or (list(repairs) if state.get("repair_turn") else [])
                    or normal or list(repairs))
            if lead:
                pool = {**available,**repairs}
                video = bool(pool[lead[0]].get("image_pass"))
                order = priority+normal[:1]+list(repairs)+normal[1:]
                batch = [k for k in dict.fromkeys([lead[0]]+order) if bool(pool[k].get("image_pass"))==video][:3]
                for key in batch:
                    if key in repairs:
                        state["takes"][key] = repairs[key]
                state["repair_turn"] = bool(priority or lead[0] not in repairs)
    def order(key):
        take = state["takes"].get(key,{})
        # Finish all FLUX renders, then all Qwen edits, then all vision reviews.
        edit=bool((take.get("image") or {}).get("pending_edit") or (take.get("image") or {}).get("pending_repair")
                  or (take.get("video") or {}).get("pending_tail"))
        pool=take.get("opening_pool")
        rendering=pool and len(pool["items"])<pool["size"]
        return not rendering,phase(take),bool(take.get("prepared_flux")),not edit,not take.get("priority")
    state["batch"] = sorted(batch,key=order)
    return state["batch"]


def reviewed(state,target):
    if target in state.get("batch",[]):
        state["batch"].remove(target)
    state["takes"][target].pop("priority",None)
