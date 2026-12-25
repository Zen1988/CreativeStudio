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
