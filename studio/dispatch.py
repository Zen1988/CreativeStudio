"""Small, restartable groups of independent shots. ComfyUI owns a single GPU queue."""
import copy
from . import edit_continuity


def ready(state):
    # Only the first unfinished shot in a chain can use its actual predecessor.
    waiting = False
    for i,shot in enumerate(state["shots"]):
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
