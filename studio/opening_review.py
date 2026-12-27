"""Check the actual starting still before investing in motion."""
import io
import math
import re

from . import evidence_review, face_tracking, frame_review, media, shot_conditioning, wrist_pose


CONTACT = "Allow first fingertip contact while the giver still supports the single object."
TRANSFER = "Continue from the actual hand positions. Close the grip, then let the giver release without resetting the reach."


def directed(shot, notes):
    """Apply creative feedback to a copy. Keep the authored shot and the physical checks intact."""
    notes=notes or ""
    result = dict(shot, shot_direction=notes) if notes else shot
    if (shot.get("relation") == "continue" or not shot.get("image_prompt") or not shot.get("motion_prompt")
            or not shot_conditioning.handoff(shot)):
        return result
    negative = (r"\b(?:not|no|never|avoid|without|don't|doesn't|isn't|cannot|can't|gap|separate)\b|"
                r"不能|不可|不要|不许|不許|间隙|間隙")
    allowed = (r"\b(?:touch(?:ing)?|contact)\b[^.,;!?\n]{0,40}\b(?:fine|ok(?:ay)?|allowed|acceptable|minor|subtle)\b|"
               r"\b(?:allow|permit|can|may|okay to|fine to) (?:\w+ ){0,3}(?:contact|touch(?:ing)?)\b|"
               r"(?:允许|允許|可以).{0,6}(?:碰到|接触|接觸)|(?:碰到|接触|接觸).{0,6}(?:没关系|沒關係|可以)")
    clauses=re.split(r"[,.;!?\n，。；！？]",notes)
    explicit=any(re.search(allowed,c,re.I) and not re.search(negative,c,re.I) for c in clauses)
    # An expanded caption can invent a reach before an authored transfer already in progress.
    original={k:shot.get("original_"+k,"") for k in ("image_prompt","motion_prompt")}
    flexible=(all(original.values()) and shot_conditioning.handoff(original) and precontact(shot)
              and not precontact(original) and not re.search(
                  r"gap|separat|before contact|untouched|empty hand|not yet|未碰|尚未|间隙|間隙|空手",
                  " ".join(original.values()),re.I))
    if (explicit or flexible) and not re.search(
            r"\bgap\b|\b(?:avoid|never|no|not|don't|cannot|can't|without) (?:\w+ ){0,3}(?:touch(?:ing)?|contact)\b|"
            r"\b(?:contact|touching)\b[^.,;!?\n]{0,20}\b(?:not|isn't|forbidden)\b|间隙|間隙|(?:不能|不要|不可).{0,6}(?:碰|接触|接觸)",notes,re.I):
        result = dict(result,allow_contact=True)
        result["motion_prompt"] = TRANSFER+" "+shot["motion_prompt"]
    return result


def precontact(shot):
    """Only require separation when the reach is still to come."""
    opening = shot["image_prompt"]
    if (shot.get("allow_contact") or shot.get("relation") == "continue" or not shot_conditioning.handoff(shot)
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
    if shot.get("allow_contact"):
        opening.extend((CONTACT, HAND_SCALE))
        motion.append(TRANSFER)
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


def hold_reason(outcome,assets):
    """List the actual blockers before the free-form observations, which can start with a pass."""
    groups = []
    for status,title in (("fail","Failed"),("uncertain","Unverified")):
        issues = []
        for key,value in outcome.get("checks",{}).items():
            if value!=status:
                continue
            label=key.removeprefix("opening_")
            for actor,asset in assets.items():
                if label.endswith("_"+actor):
                    label=asset["name"]+" "+label[:-(len(actor)+1)]
                    if key.startswith("opening_face_") and actor in outcome.get("age_mismatches",[]):
                        label+=" (apparent age)"
                    break
            issues.append(label.replace("_"," "))
        if issues:
            groups.append(title+" · "+", ".join(issues)+".")
    if not groups:
        groups.append(outcome.get("evidence","")[:350])
    return "Composition retained. "+" ".join(groups)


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


def eye_views(engine,job,detail):
    """Keep the pair for context and show each side at a readable scale."""
    from PIL import Image
    views=[detail]
    if not detail[1].get("path"):
        return views
    with Image.open(media.verify(detail[1])) as pair:
        w,h=pair.size
        for side,left,right in (("left",0,w//2),("right",w//2,w)):
            crop=pair.crop((left,h//4,right,h*3//4))
            buf=io.BytesIO()
            crop.resize((crop.width*2,crop.height*2),Image.Resampling.BICUBIC).save(buf,"PNG")
            views.append(("Screen "+side,media.save_bytes(engine.directory(job),buf.getvalue(),".png",side+".png")))
    return views


def eye_verdict(obs):
    states=[obs.get(side) for side in ("left","right")]
    if "malformed" in states:
        return "fail"
    if "natural" not in states:
        return "uncertain"
    for side,state in zip(("left","right"),states):
        detail=obs.get(side+"_detail")
        if state not in ("natural","obscured") or not _evidence(detail) or evidence_review.conflict("pass",detail):
            return "uncertain"
        if state=="natural" and re.search(
                r"\b(?:missing|split|absent|no visible|indistinct|obscured) pupil|pupil (?:is )?(?:missing|split|absent|obscured)|"
                r"\b(?:opaque patch|cloudy (?:grey|gray)|(?:grey|gray) smear|fused iris)\b",detail,re.I):
            return "uncertain"
    return "pass"


def profile_visibility(engine,job,crop,detail):
    """Check the physical occluder in a single head crop, without inventing hidden pupils."""
    grade=_enum("visible_normal","visible_defect","behind_rim","behind_nose","closed_lid")
    form=frame_review.obj(dict(screen_left=grade,screen_right=grade,
        visible_tissue=_enum("natural","damaged"),edge={"type":"string","minLength":6,"maxLength":200}))
    prompt=("One person and the same person's eye detail. Trace the nose bridge, spectacle rims, temples "
            "and eyelids. Where is each pupil physically visible? Grade by screen side. Use behind_rim only "
            "for an actual glasses edge covering the pupil, behind_nose for profile occlusion, closed_lid for "
            "a blink or downcast lid. A transparent lens alone cannot hide a pupil. Visible_normal requires "
            "one clear pupil and iris. A grey smear, split pupil, fused lid or displaced iris is visible_defect. "
            "Grade only exposed anatomy for visible_tissue. Use unclear for ambiguous contours. In edge give "
            "a short description of each side's actual landmark and overlap.")
    return engine.survey_opening(job,prompt,form,[("Head angle",crop),detail])


def check_profile(engine,job,crop,detail):
    obs=profile_visibility(engine,job,crop,detail)
    grades=[obs.get("screen_left"),obs.get("screen_right")]
    if ("visible_normal" in grades and obs.get("visible_tissue")=="unclear"
            and all(g in ("visible_normal","behind_rim","behind_nose","closed_lid") for g in grades)):
        # Separate the visible lid and skin boundary from the hidden anatomy.
        fields=frame_review.obj(dict(boundary={"type":"string","minLength":6,"maxLength":180},
                                     visible_tissue=_enum("natural","damaged")))
        prompt=("Inspect the exposed eyelid and skin contours in the magnified eyes. Trace the edges where "
                "they meet glasses or the nose. In boundary describe the eyelid shape, skin edge or rim overlap in one sentence. Natural requires continuous visible "
                "anatomy up to the occluding edge. Damaged includes melted or doubled lids, a smeared iris "
                "or impossible intersections. If the exposed contours cannot be judged choose unclear. "
                "Do not infer what lies behind an obstruction.")
        check=engine.survey_opening(job,prompt,fields,[("Head angle",crop),("Magnified eyes",detail[1])])
        obs=dict(obs,tissue_recheck=check,initial_tissue=obs["visible_tissue"])
        boundary=check.get("boundary","")
        if check.get("visible_tissue")=="damaged" or (_evidence(boundary) and not evidence_review.conflict("pass",boundary)
                and re.search(r"lid|rim|skin|glasses|lash|contour|crease|iris|pupil",boundary,re.I)
                and not re.search(r"smear|split pupil|fused lid|displaced iris|unclear|cannot tell",boundary,re.I)):
            obs["visible_tissue"]=check.get("visible_tissue","unclear")
    return obs


def profile_verdict(obs):
    sides=[obs.get("screen_left"),obs.get("screen_right")]
    if "visible_defect" in sides or obs.get("visible_tissue")=="damaged":
        return "fail"
    edge=obs.get("edge")
    if (obs.get("visible_tissue")!="natural" or not _evidence(edge) or evidence_review.conflict("pass",edge)
            or re.search(r"smear|split pupil|fused lid|displaced iris|unclear|cannot tell",edge,re.I)):
        return "uncertain"
    for side in sides:
        if side=="visible_normal":
            continue
        landmark={"behind_rim":"rim|frame|temple","behind_nose":"nose|bridge|profile","closed_lid":"lid|closed"}.get(side)
        if not landmark or not re.search(landmark,edge,re.I):
            return "uncertain"
    return "pass" if "visible_normal" in sides else "not_applicable"


def check_eyes(engine,job,image,result,fixes):
    details=eye_details(engine,job,image)
    if not details:
        return
    evidence={"type":"string","minLength":6,"maxLength":125}
    grade=_enum("natural","malformed","obscured")
    pair=frame_review.obj(dict(left_detail=evidence,left=grade,right_detail=evidence,right=grade))
    prompt=("One face. Inspect screen left then screen right independently. Describe what occupies the center "
            "of that eye and where the pupil ends. Give one short sentence per side before grading that side. "
            "A missing or split pupil, a cloudy grey smear replacing "
            "a pupil or a fused iris and lid is malformed. A naturally light iris with a defined pupil is natural. "
            "Allow reflections, soft focus and side gaze. Use obscured for actual occlusion by profile, lid, "
            "glare or frames. Use unclear if you cannot distinguish damage from occlusion.")
    # Keep actors separate. In a batch the reviewer can repeat the first pair's finding for every face.
    for index,detail in enumerate(details,1):
        i=str(index)
        obs=engine.survey_opening(job,prompt,frame_review.obj({i:pair}),eye_views(engine,job,detail)).get(i,{})
        label="opening_eyes_"+i
        verdict=eye_verdict(obs)
        if (verdict=="uncertain" and {obs.get("left"),obs.get("right")} <= {"natural","unclear","obscured"}
                and re.search(r"glasses|profile|eyeglass|occlu|obscured|glare|rim",
                              str(obs.get("left_detail"))+" "+str(obs.get("right_detail")),re.I)):
            # Inspect the source face as well as the crops before treating occlusion as a defect.
            again=("Independently inspect this face. Distinguish a rim or eyelid hiding an otherwise "
                   "normal eye from a split pupil, displaced iris, gray smear or fused tissue. Name the "
                   "occluding edge for obscured. Use unclear when the evidence cannot separate the two. "
                   "Grade each screen side. Do not guess hidden anatomy.")
            context=[("Full frame for head angle",image)]
            if image.get("path") and hasattr(type(engine),"directory"):
                crop=evidence_review.head(engine,job,image,len(details),index)
                if crop and "natural" not in (obs.get("left"),obs.get("right")):
                    visibility=check_profile(engine,job,crop,detail)
                    result.setdefault("eye_rechecks",{})[label]={"first":obs,"visibility":visibility}
                    verdict=profile_verdict(visibility)
                    result["checks"][label]=verdict
                    result["findings"][label]=detail[0]+" · "+str(visibility.get("edge",""))
                    if verdict in ("fail","uncertain"):
                        fixes.append("Check visible anatomy at the eyelid and occluding edge. Preserve the profile.")
                    continue
                if crop:
                    context.append(("Face for this pair only",crop))
            second=engine.survey_opening(job,again,pair,[*context,*eye_views(engine,job,detail)])
            result.setdefault("eye_rechecks",{})[label]={"first":obs,"second":second}
            obs=second
            verdict=eye_verdict(obs)
        result["checks"][label]=verdict
        result["findings"][label]=detail[0]+" · "+" ".join(
            f"{side} {obs.get(side,'unclear')}. {obs.get(side+'_detail','')}" for side in ("left","right"))
        if verdict!="pass":
            fixes.append("Keep a clean iris boundary and single pupil in each visible eye. Turn the head toward the target with a relaxed gaze.")


def check(engine, job, shot, assets, people, spec, image, result):
    """Check each actor against their portrait and any established appearance."""
    incoming = set(shot["incoming"]["cast"])
    actors = [k for k in people if k in incoming and assets[k]["name"] in spec["face_references"]]
    if spec.get("concealed_face") or (not spec.get("face_policy") and shot_conditioning.rear_view(shot)):
        actors = []
    if not incoming.intersection(people):
        return
    findings = result.setdefault("findings", {})
    checks = result["checks"]
    fixes, slots = [], {}
    group_match=checks.get("face_match")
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
                      hair_length=_enum("plausible","hidden","changed","scripted"),hair_evidence=text,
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
            "to the separate Bible portrait. Compare eye spacing and shape, nose bridge, jaw and cheek contour "
            "at comparable angles. Require two visible stable landmarks for same. Never infer eye spacing "
            "in profile or call hidden features identical. Hairstyle, hair texture, loose strands, glasses, makeup, expression and gaze "
            "can change. Ignore them for identity. Only report different when stable facial landmarks conflict "
            "after accounting for perspective and lighting. Cite the conflicting landmarks in contour. "
            "Separately check hair_length against the portrait and any body view. Tied, pinned, tucked, "
            "braided or loose hair is plausible when the same length can make that style. Use hidden if ends "
            "are cropped or concealed. A hidden ponytail is not evidence of a haircut. Use changed only for "
            "a clearly incompatible length in either direction. Cite visible length in both views in hair_evidence. "
            "Use scripted only when the scene explicitly calls for a length change. "
            "Judge gaze against the opening direction alone. In target_evidence name the actual object or "
            "direction visible in the opening and the scripted target. Exclude the portrait from that judgment. "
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
        from .portrait_views import references as alternate_views
        angles=alternate_views(shot.get("portrait_views",{}).get(key,{}),portrait)
        if angles:
            pictures.extend(angles)
            prompt+=" Use the supplementary angles for visible contour comparisons. The original Bible portrait controls identity. A similar side profile alone cannot establish a match."
        anchor=shot.get("earlier_faces",{}).get(key)
        if anchor and anchor["portrait"]==portrait.get("sha256") and anchor["sha256"]!=image.get("sha256"):
            caption,instruction,extra=face_tracking.appearance_check(name,anchor)
            pictures.append((caption,anchor))
            fields.update(extra)
            prompt+=instruction
        obs = engine.survey_opening(job,prompt,frame_review.obj(fields),
                                    [*pictures,("Opening",image)])
        obs=evidence_review.face(engine,job,result,key,name,group_match,obs,fields,[*pictures,("Opening",image)],shot)
        # A good likeness can have the wrong eyeline. Preserve it on the retake.
        likeness=obs.get("identity")
        if "continuity" in fields:
            continuity=face_tracking.continuity_result(obs)
            if continuity=="different" or (continuity!="same" and likeness=="same"):
                likeness="different" if continuity=="different" else "unclear"
        if obs.get("age") in ("older","younger"):
            result.setdefault("age_mismatches",[]).append(key)
        if portrait.get("role") in ("identity_photo","face_closeup"):
            result.setdefault("reviewed_portraits",{})[key]=portrait.get("sha256")
        result.setdefault("face_identities",{})[key]=likeness
        if likeness=="different":
            checks["face_match"]="fail"
        elif likeness!="same" and checks.get("face_match")!="fail":
            checks["face_match"]="uncertain"
        if "hair_length" in obs:
            length=obs["hair_length"]
            hair="pass" if length in ("plausible","hidden","scripted") else "uncertain"
            if length=="changed" and _evidence(obs.get("hair_evidence")):
                hair="fail"
            checks["opening_hair_"+key]=hair
            findings["opening_hair_"+key]=f"{name} · {length}. {obs.get('hair_evidence','')}"
            if hair!="pass":
                fixes.append(f"Keep {name}'s established hair length. Use a plausible arrangement of the same hair.")
        gaze=obs.get("gaze")
        alignment=obs.get("alignment")
        gaze_verdict="uncertain"
        if gaze=="wrong_target" or alignment=="misaligned":
            gaze_verdict="fail"
        elif (gaze in ("motivated","no_target") and alignment in ("coherent","one_visible")
              and _evidence(obs.get("target_evidence"))):
            gaze_verdict="pass"
        checks["opening_gaze_"+key]=gaze_verdict
        findings["opening_gaze_"+key]=f"{name} · {alignment}, {gaze}. {obs.get('target_evidence')}"
        if gaze_verdict!="pass":
            keep=" Preserve the matching face." if likeness=="same" and obs.get("geometry")=="natural" else ""
            fixes.append(f"Aim {name}'s visible pupils together at the scripted scene target.{keep}")
        verdict = "uncertain"
        if (likeness=="different" or obs.get("geometry")=="distorted"
                or obs.get("integration")=="composited" or obs.get("age") in ("older","younger")
                or obs.get("build")=="different"):
            verdict = "fail"
        elif (likeness=="same" and obs.get("geometry")=="natural"
              and obs.get("age")=="consistent" and obs.get("integration")=="natural"
              and all(_evidence(obs.get(k)) for k in ("eyes","contour","age_evidence","light_evidence"))
              and (not body or (obs.get("build") in ("consistent","outside_crop") and _evidence(obs.get("build_evidence"))))):
            verdict = "pass"
        label = "opening_face_"+key
        findings[label] = f"{name} · {obs.get('identity')}, {obs.get('geometry')}. {obs.get('eyes')} {obs.get('contour')}"
        if "continuity" in fields:
            findings[label]+=f" Earlier still {continuity}. {obs.get('continuity_evidence','')}"
        findings[label] += f" Age {obs.get('age')}. {obs.get('age_evidence')}"
        findings[label] += f" Lighting {obs.get('integration')}: {obs.get('light_evidence')}."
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
                result.setdefault("face_slots",{})[key]=int(slot)
        # A local repair still requires a fresh pass on geometry and identity.
        if (likeness=="same" and obs.get("geometry")=="distorted" and obs.get("age")=="consistent"
                and obs.get("integration")=="natural" and (not body or obs.get("build") in ("consistent","outside_crop"))
                and all(_evidence(obs.get(k)) for k in ("eyes","contour","age_evidence","light_evidence"))):
            result.setdefault("ocular_only",[]).append(key)
        checks[label] = verdict
        if len(incoming)==1:
            result.setdefault("face_slots",{})[key]=1
        if verdict!="pass":
            fixes.append(f"Match {name}'s Bible age, eyes, cheeks and jaw.")
            if obs.get("integration")!="natural":
                fixes.append(f"Relight {name}'s face, ears and neck together, with continuous texture and focus across the jaw.")
            if body and obs.get("build") not in ("consistent","outside_crop"):
                fixes.append(f"Restore {name}'s shoulder width and torso proportions from the full-body reference.")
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
            if precontact(shot) or shot.get("allow_contact"):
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
            grip=evidence_review.hands(engine,job,result,grip,form,image,shot)
        prompt = (
            "Observe the still first. Describe current pose, hand occupancy and physical support, then the available "
            "path and actual screen-facing direction relative to the planned movement. "
            "Judge whether the opening permits the scripted action without a reset, teleport, duplicate prop or "
            "unplanned reversal. Allow scripted pivots, static poses and offscreen destinations. A receiver may "
            "face the giver, secure the object, then pivot toward a different exit. Do not require "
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
                if obs.get("receiver_fingers")=="touching" and obs.get("possession")!="duplicate":
                    checks["opening_contact"]="fail"
                    findings["opening_contact"]="The receiving fingers already touch the object before the reach."
            elif verdict=="pass":
                verdict = "uncertain"
        if shot.get("allow_contact") and grip.get("possession") not in ("giver_only","shared"):
            if grip.get("possession") in ("duplicate","receiver_only"):
                verdict = "fail"
            elif verdict == "pass":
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
