"""Check the actual starting still before investing in motion."""
import re

from . import frame_review, shot_conditioning


def precontact(shot):
    """Only require separation when the reach is still to come."""
    opening = shot["image_prompt"]
    if (shot.get("relation") == "continue" or not shot_conditioning.handoff(shot)
            or re.search(r"already|both (?:hold|grip)|shared grip|mid[- ]?transfer|共同握|同时握|已经|已經",
                         opening, re.I)):
        return False
    return bool(re.search(r"\breach\w*|about to (?:take|grasp)|just short of|伸手|伸出|正要接|尚未接",
                          opening+" "+shot["motion_prompt"], re.I))


def cues(shot, restage=None):
    opening, motion = [], []
    if precontact(shot):
        opening.append("Before contact, the giver alone supports the object. Leave a small visible gap to the receiver's open fingers.")
        motion.append("Reach, secure the grip, then release the giver's fingers before departure.")
    if restage:
        opening.append("Stagger the subjects in depth within the scripted framing. Separate active contours from foreground edges.")
        motion.append("Time the main action first. Stagger gestures and turns, keeping the same screen direction and exit timing.")
        if "face" in restage["faults"]:
            opening.append("Keep each permitted facial outline clear of other heads and moving obstructions.")
            motion.append("Ease head turns separately from foreground crossings.")
        if "contact" in restage["faults"]:
            opening.append("Show distinct supporting hands connected to their own sleeves within the crop.")
            motion.append("Keep the point of contact readable until release.")
    return " ".join(opening), " ".join(motion)


def _enum(*values):
    return {"type":"string", "enum":[*values, "unclear"]}


def _evidence(value):
    return isinstance(value, str) and value.strip().lower() not in ("", "none", "unknown", "n/a", "unclear")


def _portrait(asset):
    pictures = asset.get("images", [])
    for role in ("identity_photo", "face_closeup", "full_body_front", "full_body_three_quarter"):
        for image in pictures:
            if image.get("role") == role:
                return image
    return next((r for r in pictures if r.get("role") not in ("full_body_back", "silhouette_profile")), None)


def check(engine, job, shot, assets, people, spec, image, result):
    """Each comparison has just one reference. A group verdict cannot mask a mismatch."""
    incoming = set(shot["incoming"]["cast"])
    actors = [k for k in people if k in incoming and assets[k]["name"] in spec["face_references"]]
    if spec.get("concealed_face") or (not spec.get("face_policy") and shot_conditioning.rear_view(shot)):
        actors = []
    if not incoming.intersection(people):
        return
    findings = result.setdefault("findings", {})
    checks = result["checks"]
    fixes, slots = [], {}
    text = {"type":"string", "minLength":1}
    for key in actors:
        name = assets[key]["name"]
        portrait = _portrait(assets[key])
        if not portrait:
            continue
        fields = dict(identity=_enum("same","different"), geometry=_enum("natural","distorted"),
                      eyes=text, contour=text)
        if len(actors)>1:
            fields["position"] = _enum(*(str(i+1) for i in range(len(incoming))))
        prompt = (
            f"Find {name} in the opening by their scripted position and clothing, then compare only that person "
            "to the separate Bible portrait. Report candidate eye spacing and shape, jaw and cheek contour. "
            "Allow perspective, gaze and expression. A similar outfit is insufficient. If the wrong person occupies "
            "the role say different. If unreadable say unclear. Where requested give the actor's position counting "
            "people left to right from 1 in the opening only. Opening direction: "+shot["image_prompt"][:900])
        obs = engine.survey_opening(job,prompt,frame_review.obj(fields),
                                    [("Bible portrait of "+name,portrait),("Opening",image)])
        verdict = "uncertain"
        if obs.get("identity")=="different" or obs.get("geometry")=="distorted":
            verdict = "fail"
        elif (obs.get("identity")=="same" and obs.get("geometry")=="natural"
              and all(_evidence(obs.get(k)) for k in ("eyes","contour"))):
            verdict = "pass"
        label = "opening_face_"+key
        findings[label] = f"{name} · {obs.get('identity')}, {obs.get('geometry')}. {obs.get('eyes')} {obs.get('contour')}"
        if len(actors)>1:
            slot = obs.get("position")
            findings[label] += f" Position {slot}."
            if slot in slots or slot not in fields["position"]["enum"][:-1]:
                if slot in slots and checks[slots[slot]]=="pass":
                    checks[slots[slot]] = "uncertain"
                if verdict=="pass":
                    verdict = "uncertain"
            else:
                slots[slot] = label
        checks[label] = verdict
        if verdict!="pass":
            fixes.append(f"Separate {name} clearly in the scripted position and match the Bible eyes, cheeks and jaw.")
    if fixes:
        checks["face_match"] = "fail" if any(checks.get("opening_face_"+k)=="fail" for k in actors) else "uncertain"

    if shot.get("relation")!="continue" and shot.get("motion_prompt","").strip():
        fields = dict(readiness=_enum("ready","blocked"), support=text, path=text,
                      other_faces=_enum("natural","none_readable","distorted"), background_detail=text)
        if precontact(shot):
            fields["possession"] = _enum("giver_only","shared","receiver_only","duplicate")
            fields["receiver_fingers"] = _enum("visible_gap","touching")
        prompt = (
            "Observe the still first. Describe current pose, hand occupancy and physical support, then the available "
            "path and actual screen-facing direction relative to the planned movement. If asked, classify possession "
            "at this instant and inspect the receiver's fingertips separately. Touching includes contact with a handle "
            "even when the giver alone bears the weight. Visible_gap requires open space between fingers and object. "
            "Judge whether the opening permits the scripted action without a reset, teleport, duplicate prop or "
            "unplanned reversal. Allow scripted pivots, static poses and offscreen destinations. Do not require "
            "future movement or parts outside the crop. Inspect background people separately. For other_faces "
            "report the worst readable face outside the main cast, even a small one. Cite its location and "
            "eye, mouth or jaw condition in background_detail. Use none_readable only for no extra people or "
            "no discernible features and no malformed outline. Opening: "+shot["image_prompt"][:850]+
            "\nSubsequent action: "+shot["motion_prompt"][:850])
        obs = engine.survey_opening(job,prompt,frame_review.obj(fields),[("Opening",image)])
        ready = obs.get("readiness")
        verdict = "fail" if ready=="blocked" else "uncertain"
        if ready=="ready" and all(_evidence(obs.get(k)) for k in ("support","path")):
            verdict = "pass"
        if "possession" in fields and (obs.get("possession")!="giver_only" or obs.get("receiver_fingers")!="visible_gap"):
            if obs.get("possession") in ("shared","receiver_only","duplicate") or obs.get("receiver_fingers")=="touching":
                verdict = "fail"
            elif verdict=="pass":
                verdict = "uncertain"
        checks["opening_pose"] = verdict
        findings["opening_pose"] = " ".join(str(obs[k]) for k in ("readiness","support","path","possession","receiver_fingers") if k in obs)
        if verdict!="pass":
            fixes.append((cues(shot)[0]+" Set the initial support, free the acting limb and leave a clear route along the scripted axis.").strip())
        background = obs.get("other_faces")
        if background not in ("natural","none_readable") or (background=="natural" and not _evidence(obs.get("background_detail"))):
            from .face_tracking import EXTRA_FIX
            checks["incidental_face"]="fail" if background=="distorted" else "uncertain"
            findings["incidental_face"]=str(obs.get("background_detail") or "Unresolved background face.")
            fixes.append(EXTRA_FIX)
    if fixes:
        result["decision"] = "repair" if "fail" in checks.values() else "uncertain"
        result["correction"] = " ".join(fixes)
        result["evidence"] = " ".join(v for k,v in findings.items() if (k.startswith("opening_") or k=="incidental_face") and checks.get(k)!="pass")
