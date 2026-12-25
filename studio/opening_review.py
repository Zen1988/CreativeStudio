"""Check the actual starting still before investing in motion."""
import io
import math
import re

from . import frame_review, media, shot_conditioning, wrist_pose


def precontact(shot):
    """Only require separation when the reach is still to come."""
    opening = shot["image_prompt"]
    if (shot.get("relation") == "continue" or not shot_conditioning.handoff(shot)
            or re.search(r"already|both (?:hold|grip)|shared grip|mid[- ]?transfer|共同握|同时握|已经|已經",
                         opening, re.I)):
        return False
    return bool(re.search(r"\breach\w*|about to (?:take|grasp)|just short of|伸手|伸出|正要接|尚未接",
                          opening+" "+shot["motion_prompt"], re.I))


HAND_SCALE = ("Keep both hands in proportion to their owners' wrists, forearms and faces. "
              "Stage the reach across the frame at torso depth, clear of the lens.")
TURN = ("Before reaching, the receiver's torso and shoulders are already angled toward the giver, "
        "elbow relaxed beside the ribs, open hand waiting near the waist. Keep a clear path for the forearm.")
ATTENTION = ("The receiver turns their head toward the giver and focuses both eyes on the offered object "
             "or the giver's face. Follow any specified target. Preserve the eye contours through glasses.")


def exchange(shot):
    """Only fill a missing acting beat. Authored gaze and framing outrank generated blocking."""
    if not precontact(shot) or len(shot.get("incoming",{}).get("cast",[]))<2:
        return []
    source=" ".join(shot.get("original_"+field) or shot[field] for field in ("image_prompt","motion_prompt"))
    if (any(r.get("mode")!="visible" for r in shot.get("face_policy",{}).values())
            or shot_conditioning.rear_view(shot) or re.search(
        r"\b(?:backwards?|behind|facing away|over (?:her |his |their )?shoulder|without turning|"
        r"hidden|unseen|silhouette|insert|pov|hands? only|off[- ]?screen|snatch\w*)\b|"
        r"背对|背對|身后|身後|背影|剪影|手部特写|画外|畫外|抢走|不转身|不轉身",source,re.I)):
        return []
    if re.search(
        r"\b(?:look\w*|glanc\w*|gaz\w*|star(?:e\w*|ing)|watch\w*|eyes?|eyeline|avoid\w*|distracted|"
        r"unaware|blind\w*)\b|目光|视线|視線|看|望|注视|注視|低头|低頭|垂眸|眼",source,re.I):
        return [TURN]
    return [TURN, ATTENTION]


def cues(shot, restage=None):
    opening, motion = [], []
    if precontact(shot):
        opening.append("Before contact, the giver alone supports the object. Leave a small visible gap to the receiver's open fingers.")
        opening.append(HAND_SCALE)
        opening.extend(exchange(shot))
        if TURN in opening:
            motion.append("Start angled toward the giver. Maintain that orientation until the object is secure. Only then pivot for any departure.")
        motion.append("Reach, secure the grip, then release the giver's fingers before departure.")
    if restage:
        opening.append("Stagger the subjects in depth within the scripted framing. Separate active contours from foreground edges.")
        motion.append("Time the main action first. Stagger gestures and turns, keeping the same screen direction and exit timing.")
        if "face" in restage["faults"]:
            opening.append("Keep each permitted facial outline clear of other heads and moving obstructions.")
            opening.append("Use the portrait for likeness only. Relight the face with the neck and hair. Aim both pupils at the scene target.")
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


def eye_details(engine,job,image):
    """Optional local landmarks locate crops only. Never infer a defect from a missed detection."""
    from PIL import Image
    if not hasattr(type(engine),"directory") or not image.get("path"):
        return []
    try:
        detect=wrist_pose.load_people()
    except (ImportError,OSError,RuntimeError):
        return []
    if not detect:
        return []
    with Image.open(media.verify(image)) as source:
        frame=source.convert("RGB")
    boxes=[]
    for body in detect(dict(width=frame.width,height=frame.height),frame.tobytes()):
        a,b=body["points"][1:3]
        distance=math.dist(a,b)
        if min(body["scores"][1:3])<3 or distance<12:
            continue
        x,y=(a[0]+b[0])/2,(a[1]+b[1])/2
        radius=distance*1.65
        boxes.append((max(0,int(x-radius)),max(0,int(y-radius*.6)),
                      min(frame.width,int(x+radius)),min(frame.height,int(y+radius*.6))))
    details=[]
    for i,box in enumerate(sorted(boxes),1):
        detail=frame.crop(box)
        scale=min(4,max(1,560//detail.width))
        buf=io.BytesIO()
        detail.resize((detail.width*scale,detail.height*scale),Image.Resampling.BICUBIC).save(buf,"PNG")
        details.append((f"Detail {i} at x={box[0]}..{box[2]}",media.save_bytes(engine.directory(job),buf.getvalue(),".png",f"eyes_{i}.png")))
    return details


def check_eyes(engine,job,image,result,fixes):
    details=eye_details(engine,job,image)
    if not details:
        return
    pair=frame_review.obj(dict(left=_enum("natural","malformed","obscured"),
                               right=_enum("natural","malformed","obscured"),
                               evidence={"type":"string","minLength":1,"maxLength":200}))
    fields={str(i):pair for i in range(1,len(details)+1)}
    prompt=("Inspect each numbered eye detail independently, left and right as seen on screen. "
            "Trace iris rim, pupil, sclera boundary and lid for each eye. Look for a split or missing pupil, "
            "an iris fused into a corner or an opaque artificial patch. Allow normal side gaze, reflections, "
            "profile, eyelid cover and soft focus. Obscured means no readable eye. Cite the individual features. "
            "Details are magnified from the same opening. Do not judge scale or sharpness from zoom alone.")
    observations=engine.survey_opening(job,prompt,frame_review.obj(fields),details)
    for i,obs in observations.items():
        label="opening_eyes_"+i
        states=(obs.get("left"),obs.get("right"))
        verdict="fail" if "malformed" in states else "pass"
        if verdict=="pass" and ("unclear" in states or not _evidence(obs.get("evidence"))):
            verdict="uncertain"
        result["checks"][label]=verdict
        result["findings"][label]=f"{details[int(i)-1][0]} · left {states[0]}, right {states[1]}. {obs.get('evidence')}"
        if verdict!="pass":
            fixes.append("Keep a clean iris boundary and single pupil in each visible eye. Turn the head toward the target with a relaxed gaze.")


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
    text = {"type":"string", "minLength":1, "maxLength":200}
    for key in actors:
        name = assets[key]["name"]
        portrait = _portrait(assets[key])
        if not portrait:
            continue
        body = next((r for role in ("full_body_front","full_body_three_quarter","full_body_profile")
                     for r in assets[key]["images"] if r.get("role")==role and r!=portrait),None)
        pictures=[("Bible portrait of "+name,portrait)]
        fields = dict(identity=_enum("same","different"), geometry=_enum("natural","distorted"),
                      alignment=_enum("coherent","misaligned","one_visible"),
                      gaze=_enum("motivated","wrong_target","no_target"),target_evidence=text,
                      integration=_enum("natural","composited"),light_evidence=text,
                      age=_enum("consistent","older","younger"),eyes=text,contour=text,age_evidence=text)
        if body:
            pictures.append(("Bible build of the same performer",body))
            fields.update(build=_enum("consistent","different","outside_crop"),build_evidence=text)
        if len(actors)>1:
            fields["position"] = _enum(*(str(i+1) for i in range(len(incoming))))
        prompt = (
            f"Find {name} in the opening by their scripted position and clothing, then compare only that person "
            "to the separate Bible portrait. Report candidate eye spacing and shape, jaw and cheek contour. "
            "Describe each visible eye separately, including iris edges, pupil and lid. Report the actual target "
            "from head direction, both irises, eye whites and eyelids BEFORE comparing "
            "with the intended target. Inspect mismatched pupils, doubled glints and vacant or divergent gaze "
            "even when identity matches. Trace the eyelids and eye contours behind each lens separately. "
            "Report a displaced cheek or warped eye as distorted only if visible beyond plausible refraction, "
            "frame occlusion or glare. A portrait's eyeline is not an acting instruction. During a handoff "
            "the participants normally attend to the object or each other. Honor explicit distractions and camera "
            "looks. Use wrong_target for a visibly unrelated stare, no_target only for unconstrained actors. "
            "Check for a pasted face: compare direction and softness of light, texture and focus across hairline, "
            "jaw, ear and neck. Cite a visible seam or inconsistent shading before calling it composited. "
            "Allow glasses, shadows and intentional stylization. One_visible is for "
            "a true profile or occlusion. Compare apparent age to the portrait and script using several features, "
            "allowing side light, expression and stubble. Where a body reference is supplied compare visible shoulder "
            "width, neck, upper arm and torso relative to head size. Account for foreshortening, reaching and loose "
            "clothes. Outside_crop only if no build is visible. Honor scripted aging and physical changes. "
            "A similar outfit is insufficient. If the wrong person occupies "
            "the role say different. If unreadable say unclear. Where requested give the actor's position counting "
            "people left to right from 1 in the opening only. Bible: "+
            str(spec.get("build_references",{}).get(key,{}))[:450]+" Opening direction: "+shot["image_prompt"][:900])
        if ATTENTION in exchange(shot) and not spec.get("concealed_face"):
            prompt+=" "+ATTENTION
        obs = engine.survey_opening(job,prompt,frame_review.obj(fields),
                                    [*pictures,("Opening",image)])
        verdict = "uncertain"
        if (obs.get("identity")=="different" or obs.get("geometry")=="distorted"
                or obs.get("integration")=="composited" or obs.get("gaze")=="wrong_target"
                or obs.get("alignment")=="misaligned" or obs.get("age") in ("older","younger")
                or obs.get("build")=="different"):
            verdict = "fail"
        elif (obs.get("identity")=="same" and obs.get("geometry")=="natural"
              and obs.get("alignment") in ("coherent","one_visible") and obs.get("age")=="consistent"
              and obs.get("integration")=="natural" and obs.get("gaze") in ("motivated","no_target")
              and all(_evidence(obs.get(k)) for k in ("eyes","contour","age_evidence","target_evidence","light_evidence"))
              and (not body or (obs.get("build") in ("consistent","outside_crop") and _evidence(obs.get("build_evidence"))))):
            verdict = "pass"
        label = "opening_face_"+key
        findings[label] = f"{name} · {obs.get('identity')}, {obs.get('geometry')}. {obs.get('eyes')} {obs.get('contour')}"
        findings[label] += f" Gaze {obs.get('alignment')}. Age {obs.get('age')}. {obs.get('age_evidence')}"
        findings[label] += f" Target {obs.get('gaze')}: {obs.get('target_evidence')}. Lighting {obs.get('integration')}: {obs.get('light_evidence')}."
        if body:
            findings[label] += f" Build {obs.get('build')}. {obs.get('build_evidence')}"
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
            fixes.append(f"Match {name}'s Bible age, eyes, cheeks and jaw. Aim both pupils together along the scripted eyeline.")
            if obs.get("integration")!="natural":
                fixes.append(f"Relight {name}'s face, ears and neck together, with continuous texture and focus across the jaw.")
            if body and obs.get("build") not in ("consistent","outside_crop"):
                fixes.append(f"Restore {name}'s shoulder width and torso proportions from the full-body reference.")
    if fixes:
        checks["face_match"] = "fail" if any(checks.get("opening_face_"+k)=="fail" for k in actors) else "uncertain"
    if actors:
        check_eyes(engine,job,image,result,fixes)

    if shot.get("relation")!="continue" and shot.get("motion_prompt","").strip():
        fields = dict(readiness=_enum("ready","blocked"), support=text, path=text,
                      other_faces=_enum("natural","none_readable","distorted"), background_detail=text)
        grip={}
        if shot_conditioning.handoff(shot):
            # A separate, script-free query prevents the expected pose from becoming the evidence.
            form=dict(hand_pose=_enum("plausible","unnatural","outside_crop"),grip_evidence=text,
                      hand_scale=_enum("proportional","oversized","undersized","outside_crop"),scale_evidence=text)
            directions=[] if spec.get("concealed_face") else exchange(shot)
            if TURN in directions:
                form.update(receiver_body=_enum("oriented","turned_away","arm_only"),body_evidence=text)
            if ATTENTION in directions:
                form.update(receiver_attention=_enum("giver_face","object","elsewhere"),attention_evidence=text)
            if precontact(shot):
                form["possession"]=_enum("shared","receiver_only","giver_only","duplicate")
                form["receiver_fingers"]=_enum("touching","visible_gap")
            question=(
                "Inspect the object being exchanged. Trace sleeves to wrists, thumbs and individual fingertips. "
                "Identify who visibly supports it and who else touches it by position and clothing. Include "
                "contact with its handle, rim, sides or base. Touching includes fingertips overlapping the object "
                "even when somebody else supports the weight. Visible_gap requires a continuous strip of background "
                "between the closest finger and object. If roles or contact are ambiguous use unclear. "
                "Check wrist angle, palm orientation, distinct fingers and a feasible closing path. Flag fused "
                "fingers, a twisted wrist or penetration. Cite precise contact surfaces and digit geometry. "
                "Compare each hand to its own wrist, forearm and head at comparable depth. Allow perspective, "
                "foreshortening and natural variation. Report the worst clear scale mismatch, naming the owner "
                "and comparison in scale_evidence. Never infer size from gender or from the other person's hand.")
            if TURN in directions:
                question+=(" Identify the receiver by sleeve and position. Trace the chest, shoulder line and elbow "
                           "relative to the giver. Oriented includes a natural three-quarter turn. Use arm_only if "
                           "only the arm reaches sideways while the torso still faces front or toward the exit. "
                           "Use unclear if the role or angle is ambiguous.")
            if ATTENTION in directions:
                question+=(" Trace the receiver's head and pupils. Distinguish a downward look along the offered "
                           "object from a stare at the floor. Use unclear if the target cannot be resolved.")
            grip=engine.survey_opening(job,question,frame_review.obj(form),[("Observed frame",image)])
        prompt = (
            "Observe the still first. Describe current pose, hand occupancy and physical support, then the available "
            "path and actual screen-facing direction relative to the planned movement. "
            "Judge whether the opening permits the scripted action without a reset, teleport, duplicate prop or "
            "unplanned reversal. Allow scripted pivots, static poses and offscreen destinations. Do not require "
            "future movement or parts outside the crop. Inspect background people separately. For other_faces "
            "report the worst readable face outside the main cast, even a small one. Cite its location and "
            "eye, mouth or jaw condition in background_detail. Use none_readable only for no extra people or "
            "no discernible features and no malformed outline. Opening: "+shot["image_prompt"][:850]+
            "\nSubsequent action: "+shot["motion_prompt"][:850])
        obs = {**engine.survey_opening(job,prompt,frame_review.obj(fields),[("Opening",image)]),**grip}
        ready = obs.get("readiness")
        verdict = "fail" if ready=="blocked" else "uncertain"
        if ready=="ready" and all(_evidence(obs.get(k)) for k in ("support","path")):
            verdict = "pass"
        if precontact(shot) and (grip.get("possession")!="giver_only" or grip.get("receiver_fingers")!="visible_gap"):
            if obs.get("possession") in ("shared","receiver_only","duplicate") or obs.get("receiver_fingers")=="touching":
                verdict = "fail"
            elif verdict=="pass":
                verdict = "uncertain"
        checks["opening_pose"] = verdict
        findings["opening_pose"] = " ".join(str(obs[k]) for k in ("readiness","support","path","possession","receiver_fingers") if k in obs)
        if verdict!="pass":
            fixes.append((cues(shot)[0]+" Set the initial support, free the acting limb and leave a clear route along the scripted axis.").strip())
        if shot_conditioning.handoff(shot):
            scale=grip.get("hand_scale")
            checks["opening_hand_scale"]=("fail" if scale in ("oversized","undersized") else
                "pass" if scale in ("proportional","outside_crop") and _evidence(grip.get("scale_evidence")) else "uncertain")
            findings["opening_hand_scale"]=f"{scale} · {grip.get('scale_evidence','')}"
            if checks["opening_hand_scale"]!="pass":
                fixes.append(HAND_SCALE)
            if TURN in directions:
                body=grip.get("receiver_body")
                checks["opening_turn"]=("fail" if body in ("turned_away","arm_only") else
                    "pass" if body=="oriented" and _evidence(grip.get("body_evidence")) else "uncertain")
                findings["opening_turn"]=f"{body} · {grip.get('body_evidence','')}"
                if checks["opening_turn"]!="pass":
                    fixes.append(TURN)
            if ATTENTION in directions:
                target=grip.get("receiver_attention")
                checks["opening_attention"]=("fail" if target=="elsewhere" else
                    "pass" if target in ("giver_face","object") and _evidence(grip.get("attention_evidence")) else "uncertain")
                findings["opening_attention"]=f"{target} · {grip.get('attention_evidence','')}"
                if checks["opening_attention"]!="pass":
                    fixes.append(ATTENTION)
            hand=obs.get("hand_pose")
            checks["opening_grip"]=("fail" if hand=="unnatural" else "pass" if hand in ("plausible","outside_crop")
                                    and _evidence(obs.get("grip_evidence")) else "uncertain")
            findings["opening_grip"]=str(obs.get("grip_evidence") or "Unable to verify the receiving hand.")
            if checks["opening_grip"]!="pass":
                fixes.append("Keep the reaching wrist neutral in line with the forearm, thumb opposed to gently curved separate fingers.")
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
