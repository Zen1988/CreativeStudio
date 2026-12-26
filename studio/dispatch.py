"""Small, restartable groups of independent shots. ComfyUI owns a single GPU queue."""
import copy
from . import edit_continuity


def sequence_end(state):
    """Exclusive end of the released prefix. Only the first unfinished shot may run."""
    shots=state["shots"]
    # A retake requested mid-render must let the submitted step checkpoint once.
    if state.get("sequence_size") and not any(t.get("after_step") for t in state["takes"].values()):
        for i,s in enumerate(shots):
            if not state["takes"].get(s["id"],{}).get("video_pass"):
                return i+1
    return len(shots)


def sequence_status(state):
    """Display numbered groups without counting split extensions as new shot numbers."""
    import re
    size=state.get("sequence_size")
    shots=state.get("shots",[])
    if not size or not shots:
        return None
    roots=list(dict.fromkeys(re.sub(r"(?:_ext\d+)+$","",s["id"]) for s in shots))
    index=sequence_end(state)-1
    if state.get("blocked"):
        index=next((n for n,s in enumerate(shots) if s["id"]==state["blocked"]),index)
    active=shots[index]["id"]
    ordinal=roots.index(re.sub(r"(?:_ext\d+)+$","",active))
    first=ordinal//size*size
    return dict(first=first+1,last=min(first+size,len(roots)),active=active)


def planning_end(state):
    """Plan through the active group's exit, including the cut into the next group."""
    group=sequence_status(state)
    if not group:
        return len(state["shots"])
    import re
    roots=set()
    for i,shot in enumerate(state["shots"]):
        roots.add(re.sub(r"(?:_ext\d+)+$","",shot["id"]))
        if len(roots)>group["last"]:
            return i
    return len(state["shots"])


def ready(state):
    # Only the first unfinished shot in a chain can use its actual predecessor.
    waiting = False
    for i,shot in enumerate(state["shots"][:sequence_end(state)]):
        if shot["relation"]=="new_scene" and not edit_continuity.waits_for_exit(state,i):
            waiting = False
        take = state["takes"].get(shot["id"],{})
        if waiting or take.get("video_pass"):
            continue
        waiting = True
        if not take.get("hold") and not take.get("after_step"):
            yield i,shot,take


def phase(take):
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
        return phase(take),bool(take.get("prepared_flux")),not edit,not take.get("priority")
    state["batch"] = sorted(batch,key=order)
    return state["batch"]


def reviewed(state,target):
    if target in state.get("batch",[]):
        state["batch"].remove(target)
    state["takes"][target].pop("priority",None)
