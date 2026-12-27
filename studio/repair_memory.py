"""Derive bounded retake context from the saved cut, independent of render order."""


def faults(row):
    keys = {k for k, v in (row.get("checks") or {}).items() if v in ("fail", "uncertain")}
    keys.update((row.get("frame_review") or {}).get("issues", {}))
    return keys


def failures(state, shot_id, stage):
    """A pass closes a run. A recheck or duplicate file isn't another failed render."""
    seen, rows = set(), []
    for row in reversed(state.get("reviews", [])):
        if row.get("id") != shot_id or row.get("stage", stage) != stage:
            continue
        if (row.get("superseded_by_split") or row.get("superseded_by_direction") or
                (row.get("decision") == "pass" and not row.get("withdrawn"))):
            break
        digest = row.get("sha256")
        if digest and digest in seen:
            continue
        seen.add(digest)
        rows.append(row)
    return rows[::-1]


def history(rows):
    """Separate what was actually tried from new reviewer suggestions."""
    result = []
    for row in rows[-3:]:
        plan = row.get("blocking") or {}
        result.append({
            "take": row.get("attempt"),
            "faults": sorted(faults(row))[:10],
            "tried": (row.get("render_correction") or "")[:140],
            "staging": (plan.get("opening" if row.get("stage") == "image" else "movement") or "")[:160],
            "suggested_after": (row.get("applied_correction") or "")[:140],
        })
    return result


def rejected_opening(row):
    """A defect verified at the first frame cannot be fixed by later motion."""
    checks=row.get("checks") or {}
    return any(checks.get(k)=="fail" for k in ("opening_contact","edit_entry"))


def repeated_setup(state, key, digest):
    """Count confirmed failures of distinct renders conditioned on this exact still."""
    if not digest:
        return None
    groups = {"face":{"face_continuity","facial_naturalness","face_distortion","face_match","identity_drift","incidental_face"},
              "contact":{"hand_continuity","hand_and_limb_integrity","opening_contact","grip"},
              "action":{"action_completion","blocking","physical_logic"}}
    strikes = []
    for row in failures(state,key,"video"):
        if (row.get("guide_sha256")!=digest or not row.get("sha256") or row.get("withdrawn")
                or row.get("decision")!="repair"):
            continue
        failed = {k for k,v in row.get("checks",{}).items() if v=="fail"}
        issues = {name for name,keys in groups.items() if failed & keys}
        if issues:
            strikes.append((row["sha256"],issues))
    if len(strikes)<2:
        return None
    faults = set.union(*(issues for _,issues in strikes))
    if len(strikes)==2 and not strikes[0][1].intersection(strikes[1][1]):
        return None
    return {"guide":digest, "faults":sorted(faults), "renders":[sha for sha,_ in strikes]}


def late_motion_only(state,key,digest):
    """A repeatable failure after an intact opening calls for new motion, not a new cast."""
    rows=[r for r in failures(state,key,"video") if r.get("guide_sha256")==digest and not r.get("withdrawn")]
    if not rows or failed_guide(state,key,digest):
        return False
    for row in rows:
        scan=row.get("frame_review") or {}
        if (not scan.get("frames") or scan.get("sha256")!=row.get("sha256")
                or scan.get("checked")!=scan["frames"] or scan.get("opening_fault")
                or not scan.get("flagged") or min(scan["flagged"])<=9
                or not set(scan.get("issues",{})) <= {"face_distortion","identity_drift","hand_continuity"}
                or not set(scan.get("issues",{})) & {"face_distortion","identity_drift"}):
            return False
    return True


def failed_guide(state,key,digest):
    if not digest:
        return None
    failed={id(r) for r in failures(state,key,"video") if rejected_opening(r)}
    # Older reviews omitted guide_sha256. Associate only the immediately preceding
    # approved still for this shot, never a still from a different shot or a later retry.
    guide=None
    found=None
    for row in state.get("reviews",[]):
        if row.get("id")!=key:
            continue
        if row.get("stage")=="image":
            guide=row.get("sha256") if row.get("decision")=="pass" else None
        elif id(row) in failed and (row.get("guide_sha256") or guide)==digest:
            found=row
    return found


def treatment(state,shot,stage):
    """Select a bounded change from this shot's distinct recent failures, even after enrichment."""
    from . import shot_conditioning
    rows=failures(state,shot["id"],stage)
    if stage=="image" and not rows and shot.get("relation")!="continue":
        video=failures(state,shot["id"],"video")
        if video and rejected_opening(video[-1]):
            rows=video
    if not rows:
        return {}
    groups={
        "hands":{"hand_continuity","hand_and_limb_integrity"},
        "face":{"face_continuity","facial_naturalness","face_distortion","face_match","identity_drift","incidental_face"},
        "light":{"scene_lighting"},
        "silhouette":{"silhouette_match"},
        "causality":{"scene_causality"},
        "contact":{"physical_evidence","physical_logic","opening_contact","physical_contact","tether","grip"},
        "layout":{"framing","screen_layout","set_scale","proportions","scene_surroundings"},
        "landing":{"action","action_completion","edit_exit","blocking","dramatic_beat"},
        "camera":{"camera_motion","camera_approach","continuity","stability"},
    }
    recent=[faults(row) for row in rows[-4:]]
    focus=next((k for k,v in groups.items() if recent[-1]&v),None)
    if (rows[-1].get("frame_review") or {}).get("motion_uncertain") and rows[-1].get("checks",{}).get("hand_continuity")!="fail":
        focus="face"
    if not focus:
        return {}
    count=sum(bool(keys&groups[focus]) for keys in recent)
    opening=stage=="image"
    transfer=shot_conditioning.handoff(shot) if focus=="hands" and not opening else False
    changes={
        "hands":("Show the scripted wrist entering from its own sleeve, thumb and knuckles clearly separated.",
                 "Rotate the forearm to expose the thumb side and wrist crease against the background. Keep the scripted crop.")
                if opening else
                ("Keep each active wrist connected to its own sleeve throughout contact.",
                 "Stagger reach, contact and release. Keep the receiving wrist visible through the transfer."
                 if transfer else "Separate the wrists in depth. Trace the acting wrist continuously through turns and occlusion."),
        "face":("Light the permitted features evenly within the scripted visibility.",
                "Separate the head outline from foreground objects with background contrast.")
               if opening else
               ("Keep facial proportions steady through movement and occlusion.",
                "Separate head turns from fast gestures. Ease the turn and keep the same jaw and eye spacing on return."),
        "light":("Anchor the source to the set or its scripted emitter. Let the subject interrupt the spill naturally.",
                 "Simplify the light path. Show its falloff on nearby surfaces and keep the requested areas in shadow."),
        "silhouette":("Use the linked body reference for the hair shape, shoulder line and stance under the role's wardrobe.",
                      "Separate the telling contour from the background by subtle contrast. Keep the scripted concealment."),
        "causality":("Make the cause and its immediate response legible in the same action.",
                     "Simplify the action around its physical connection. Preserve any explicitly scripted exception."),
        "contact":("Separate the contact points against a contrasting surface.",
                   "Offset overlapping contours so the support and attachment can be traced independently."),
        "layout":("Separate overlapping silhouettes at the prescribed scale.",
                  "Restage depth around the fixed landmarks and keep the scripted camera axis."),
        "landing":("Begin the required action earlier and carry it through its endpoint.",
                   "Reduce secondary movement. Reach the final transition before the cut and match its momentum."),
        "camera":("Maintain the planned camera axis and a readable landmark.",
                  "Use one smooth camera trajectory through the planned landmarks with steady exposure."),
    }
    cue=changes[focus][int(count>1)]
    if count>=3 and focus!="landing":
        cue+=" Simplify competing background details." if opening else " Reduce secondary movement around the critical beat."
    # A-B-A failures must not lose the earlier safeguard when correcting the latest defect.
    for other in ("hands","face"):
        if other!=focus and any(keys&groups[other] for keys in recent[:-1]):
            cue+=" "+changes[other][0]
    return {"focus":focus,"occurrences":count,"cue":cue}


def precautions(state, shot, assets):
    """Transfer only general techniques. Never copy another shot's pose, side or visibility."""
    shared = set(shot.get("asset_ids", []))
    cast = set(shot.get("incoming", {}).get("cast", [])) | set(shot.get("outgoing", {}).get("cast", []))
    policy = shot.get("face_policy") or {}
    physics = shot.get("physical_plan") or {}
    tips = {}
    for other in state["shots"]:
        key = other["id"]
        common = shared.intersection(other.get("asset_ids", []))
        if key == shot["id"] or not common:
            continue
        people = cast.intersection(common)
        # Splitting resets retry counts, but the original lesson still applies to related setups.
        bad = set()
        for row in state.get("reviews", []):
            if row.get("id") == key and row.get("decision") == "repair":
                bad.update(faults(row))
        if "face_visibility" in bad and any(policy.get(k, {}).get("mode") == "hidden" for k in people):
            tips["face_visibility"] = "Flag the light off the face through turns. Keep rim light on clothing below the jaw."
        if "hand_continuity" in bad and people and shot.get("hand_direction"):
            tips["hand_continuity"] = "Stage the active wrist clear of the other arm and trace its contact path through the motion."
        if any(assets.get(k, {}).get("kind") == "prop" for k in common):
            if "screen_layout" in bad:
                tips["screen_layout"] = "Separate objects in the current composition with clear screen-space gaps."
            if "physical_evidence" in bad and physics.get("tether"):
                tips["tether"] = "Keep both attachments and the complete span visible against a contrasting background."
    return tips
