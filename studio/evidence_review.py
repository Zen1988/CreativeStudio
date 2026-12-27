"""A conflicting review is a reason to look at the pixels again, never an approval."""
import re
from . import frame_review

CLEAR=r"\b(?:no (?:visible |clear |conflicting )?(?:conflict|mismatch|defect|distortion|problem|inconsistenc|deformit|error)|matches? (?:the |her |his )?(?:reference|portrait|script|direction|target)|matching the script|consistent with|meets the|correctly|as (?:requested|required|specified|scripted))|符合要求|一致|没有冲突"
FAULT=r"\b(?:mismatch(?:ed)?|conflicts? with|inconsistent with|does not match|fails? to|wrong (?:target|person|direction)|malformed|extra fingers|misaligned|distorted|deformed|fused fingers)\b|不符合|错位|畸形"


def conflict(verdict,detail):
    text=str(detail or "").casefold()
    if not text:
        return False
    negative=re.sub(r"\b(?:no|without|no evidence of|not)\s+(?:any |visible |clear )?(?:mismatch|conflict|malformed|extra fingers|misaligned|distorted|deformed|fused fingers)\w*","",text)
    if verdict=="pass":
        return bool(re.search(FAULT,negative))
    if verdict=="fail":
        return bool(re.search(CLEAR,text))
    return False


def _record(result,key,before,after):
    result.setdefault("evidence_rechecks",[]).append(dict(subject=key,first=before,second=after))


def group(engine,job,images,description,values,findings,evidence,checks,animal_views=()):
    """Use a different structured question and fresh visual evidence, with the same references."""
    if not hasattr(type(engine),"survey_opening"):
        return
    disputed=[k for k in checks if conflict(values[k],findings.get(k) or (evidence if values[k]=="fail" else ""))]
    animals=description.get("required_animals") or []
    animal_only=len(animals)==1 and not description.get("required_people")
    if (animal_only and "animal_match" in checks and
            any(values.get(k) in ("fail","uncertain") for k in ("identity","animal_match"))):
        refs=animal_views or [(k,v) for k,v in images if k.startswith("Bible reference for "+animals[0]+" · ")]
        candidate=[(k,v) for k,v in images if k=="Candidate image"]
        if refs and candidate:
            sentence={"type":"string","minLength":24,"maxLength":180}
            schema=frame_review.obj(dict(reference_features=sentence,
                candidate_features=sentence,comparison=sentence,
                identity={"type":"string","enum":["same","different","unclear"]}))
            obs=engine.survey_opening(job,
                "All A pictures are approved views of one animal. B is the film still. Compare the same anatomical side "
                "when the animal faces opposite directions. In reference_features describe A's coat, muzzle and each ear. "
                "In candidate_features describe B's coat, muzzle and ears. In comparison describe any visible differences. "
                "Compare breed, base coat under comparable lighting, muzzle pattern, ear shape and build. "
                "A turned or hidden tail, expression and warm highlights are not identity changes. "
                "Use different for a visible incompatible trait, same for matching distinctive features, "
                "unclear for insufficient evidence. Name the decisive traits in comparison.",schema,[(f"A{i+1}",r) for i,(_,r) in enumerate(refs)]+[("B",candidate[0][1])])
            traits=[str(obs.get(k) or "").strip() for k in ("reference_features","candidate_features","comparison")]
            detail=" ".join(traits)
            verdict={"same":"pass","different":"fail"}.get(obs.get("identity"),"uncertain")
            if any(len(x)<16 for x in traits) or conflict(verdict,detail):
                verdict="uncertain"
            original={k:dict(verdict=values[k],detail=findings.get(k) or evidence) for k in ("identity","animal_match")}
            for k in original:
                values[k]=verdict
                findings[k]=detail
            return [dict(subject="animal",first=original,second=obs)]+(_group(engine,job,images,description,values,findings,evidence,
                [k for k in disputed if k not in original]) or [])
    return _group(engine,job,images,description,values,findings,evidence,disputed)


def _group(engine,job,images,description,values,findings,evidence,disputed):
    if not disputed:
        return
    schema=frame_review.obj({"detail":{"type":"string","minLength":6,"maxLength":220},
                             "decision":{"type":"string","enum":["pass","fail","uncertain"]}})
    question=("Independently inspect the candidate still, using labelled references for comparison only. "
              "Give a concrete visual observation before each verdict. Pass means requirement met, fail means a visible violation. "
              "Report uncertain when obscured. Check these requirements "+str(disputed)+
              ". Intended opening "+str(description.get("image_prompt",""))[:950]+". "+
              str(description.get("mandatory_framing",""))[:250])
    second=engine.survey_opening(job,question,frame_review.obj({k:schema for k in disputed}),images)
    log={}
    for key in disputed:
        obs=second.get(key) or {}
        detail=obs.get("detail","")
        decision=obs.get("decision")
        _record(log,key,dict(verdict=values[key],detail=findings.get(key) or evidence),obs)
        values[key]=(decision if decision in ("pass","fail") and len(detail.strip())>=6
                     and not conflict(decision,detail) else "uncertain")
        findings[key]=detail
    return log["evidence_rechecks"]


def age_conflict(obs):
    return obs.get("age")=="consistent" and bool(re.search(
        r"\b(?:looks?|appears?|seems?|visibly|noticeably) (?:slightly |much |a bit )?(?:older|younger)\b",
        str(obs.get("age_evidence","")),re.I))


def disputed_face(obs,group_match):
    mismatched=obs.get("identity")=="different"
    wrong=obs.get("gaze")=="wrong_target"
    return (age_conflict(obs) or mismatched and group_match=="pass" or obs.get("alignment")=="misaligned" or
            obs.get("hair_length") in ("unclear","changed") or
            conflict("fail" if mismatched else "pass",obs.get("contour")) or
            conflict("fail" if wrong else "pass",obs.get("target_evidence")) or
            any(obs.get(k)=="unclear" for k in ("identity","geometry","gaze","integration","alignment","age","build"))
            or (wrong and re.search(r"\b(?:actual|directed|looking|focused)\b",str(obs.get("target_evidence")),re.I)))


def head(engine,job,image,count,slot):
    """Never assign a crop when the count, ordering or source is ambiguous."""
    import io
    from PIL import Image
    from . import local_repair,media
    detected=local_repair.landmarks(image,count)
    if not detected or not 1<=slot<=count:
        return None
    (width,height),people=detected
    person=people[slot-1]
    (x,y),(u,v)=person["eyes"]
    # In profile the projected eye span shrinks, but the jaw does not.
    radius=max(42,person["span"]*2.5,abs(person["nose"][1]-(y+v)/2)*3.4)
    cx,cy=(x+u)/2,(y+v)/2
    if any(i!=slot and any(abs(px-cx)<radius for px,_ in other["eyes"]) for i,other in enumerate(people,1)):
        return None
    bounds=(max(0,int(cx-radius)),max(0,int(cy-radius)),min(width,int(cx+radius)),min(height,int(cy+radius*1.24)))
    with Image.open(media.verify(image)) as original:
        detail=original.crop(bounds)
        detail=detail.resize((detail.width*3,detail.height*3),Image.Resampling.BICUBIC)
        buf=io.BytesIO()
        detail.save(buf,"PNG")
    return media.save_bytes(engine.directory(job),buf.getvalue(),".png",f"actor-{slot}.png")


def close_review(engine,job,key,name,first,fields,pictures,shot):
    cast=shot.get("incoming",{}).get("cast",[])
    pos=first.get("position","1" if len(cast)==1 else "")
    if not cast or not str(pos).isdigit() or not hasattr(type(engine),"directory"):
        return None
    crop=head(engine,job,pictures[-1][1],len(cast),int(pos))
    if not crop:
        return None
    def ask(keys,prompt,images):
        return engine.survey_opening(job,prompt,frame_review.obj({k:fields[k] for k in keys}),images)
    identity=ask(("contour","eyes","identity","geometry"),
        f"Two closeups. A is the approved portrait of {name}. B is the enlarged face at position {pos} in this frame. "
        "In contour compare only visible nose profile and chin shape at equivalent angles. In eyes compare lid shape. "
        "Use one short sentence each. Never measure eye spacing across different head turns or in profile. "
        "Ignore hair, glasses, expression, zoom and foreshortening. identity=same requires two visibly matching landmarks, "
        "different requires an incompatible landmark beyond viewpoint, unclear if insufficient. "
        "Judge geometry in B alone. natural includes ordinary perspective. distorted requires a visible anatomical "
        "defect within B, independent of likeness. Name the defect.",
        [("A portrait",pictures[0][1]),("B candidate",crop)])
    gaze=ask(("target_evidence","alignment","gaze"),
        f"Observe the eyes of {name} in the magnified detail from position {pos}, counting from screen left. "
        "From the visible pupils and head direction describe their actual target, then compare to the script. "
        "Alignment compares the pupils WITH EACH OTHER only. coherent includes a sideways glance with the head "
        "turned the other way. misaligned requires visibly divergent pupil directions. Describe both directions. "
        "Use one_visible for profile or occlusion. motivated means looking at the intended target. "
        "If direction is unreadable say unclear. Opening "+shot["image_prompt"][:900],
        [pictures[-1],("Eye detail of "+name,crop)])
    extra=[]
    for verdict,detail in (("age","age_evidence"),("integration","light_evidence"),("hair_length","hair_evidence"),("build","build_evidence")):
        if verdict in fields and ((verdict=="age" and age_conflict(first)) or first.get(verdict) in (None,"unclear","composited","older","younger","changed","different")
                                 or str(first.get(detail,"")).strip().lower() in ("","n/a","none","unknown","unclear")):
            extra.extend((detail,verdict))
    compare_age="age" in extra
    if compare_age:
        extra.remove("age")
        extra.remove("age_evidence")
    other=ask(extra,f"Inspect only {name} at position {pos} from screen left. Describe each visible comparison "
             "before deciding. Check light across the jaw and neck and requested physical details. "
             "If angle or lighting prevents comparison use unclear. "
             "hair_length=plausible when tied or tucked at a compatible length, hidden where ends are concealed, "
             "changed only for clearly incompatible lengths. For integration describe the cheek and neck light. "
             "Use unclear if you cannot tell.",[*pictures,("Subject detail",crop)]) if extra else {}
    if compare_age:
        # A close-up of the reference often reveals more pores than the wider film image.
        age=ask(("age","age_evidence"),
                "A is the approved portrait. B is the film face. Grade ONLY B relative to A. "
                "Consistent means the same apparent age range. Fine lines, skin detail, light, stubble and "
                "expression can vary. Older or younger requires a clear age range change in B supported by "
                "structural differences in cheek volume or jaw. If obscured use unclear. Give one short reason "
                "starting with B.",[("A portrait",pictures[0][1]),("B film",crop)])
        other.update(age)
    return {**first,**identity,**gaze,**other}


def divergent_pupils(detail):
    """Sharing an eyeline is compatible with looking away from the head's direction."""
    text=str(detail).casefold()
    if re.search(r"only one (?:visible )?eye|(?:other|left|right) eye is (?:fully )?(?:obscured|hidden)|"
                 r"\b(?:no|without|not) (?:signs? of |visible )?diverg|same direction|both (?:eyes|pupils) (?:look|point) (?:to the )?(?:left|right)",text):
        return False
    return bool(re.search(r"diverg|cross[- ]?ey|different directions|opposite directions|"
                          r"one .{0,24}(?:left|up).{0,24}other .{0,24}(?:right|down)|"
                          r"one .{0,24}(?:right|down).{0,24}other .{0,24}(?:left|up)|斜视|斜視|不一致",text))


def face(engine,job,result,key,name,group_match,first,fields,pictures,shot):
    if not hasattr(type(engine),"survey_opening") or not disputed_face(first,group_match):
        return first
    # Evidence comes first in the output grammar. Never feed the earlier conclusions back.
    order=("position","contour","eyes","target_evidence","light_evidence","age_evidence","build_evidence","hair_evidence")
    schema={k:fields[k] for k in order if k in fields}
    schema.update(fields)
    prompt=(f"Independent visual check of {name}. Locate that actor in the opening and count people from screen left. "
            "Compare the jaw, nose, eye spacing and cheek shape with the individual portrait accounting for angle and expression. "
            "Describe stable landmarks first. Same requires two visible matches. Never infer eye spacing in profile. "
            "Different requires a specific incompatible feature. "
            "Judge age, visible body proportions, hair length and integration separately. A ponytail may hide length. "
            "Describe where the opening eyes point, then compare with the written target. Never copy the portrait gaze. "
            "Use motivated for the requested target, wrong_target for a different visible target and no_target if unspecified. "
            "One visible eye is allowed when the other is obscured. If there is no visual basis choose unclear. "
            "Check your choices agree with your descriptions. Opening direction "+shot["image_prompt"][:970])
    if "continuity" in fields:
        from . import face_tracking
        prompt+=face_tracking.appearance_check(name,shot["earlier_faces"][key])[1]
    second=close_review(engine,job,key,name,first,fields,pictures,shot)
    if second is None:
        second=engine.survey_opening(job,prompt,frame_review.obj(schema),pictures)
    _record(result,"opening_face_"+key,first,second)
    obs={k:second.get(k,"unclear") for k in fields}
    if age_conflict(obs):
        obs["age"]="unclear"
    if obs.get("alignment")=="misaligned" and not divergent_pupils(obs.get("target_evidence")):
        obs["alignment"]="unclear"
    if "position" in fields and first.get("position") not in (None,"unclear",obs["position"]):
        obs["position"]="unclear"
    for field,bad,detail in (("identity","different","contour"),("gaze","wrong_target","target_evidence")):
        if (str(obs[detail]).lower() in {"same","different","motivated","wrong_target","no_target","pass","fail","unclear"}
                or conflict("fail" if obs[field]==bad else "pass",obs.get(detail))):
            obs[field]="unclear"
    if group_match=="pass" and (obs.get("identity")=="different" or obs.get("geometry")=="distorted"):
        # An apparent difference explicitly attributed to the camera cannot justify repainting a face.
        detail=" ".join(str(obs.get(k,"")) for k in ("eyes","contour"))
        if (re.search(r"(?:due to|caused by|explained by|from) (?:the )?(?:perspective|foreshortening|crop|camera angle|head turn)",detail,re.I)
                and not re.search(r"\b(?:despite|beyond|even after|incompatible|cannot be explained|not explained)\b",detail,re.I)):
            if obs.get("identity")=="different":
                obs["identity"]="unclear"
            if obs.get("geometry")=="distorted":
                obs["geometry"]="unclear"
    return obs


def hands(engine,job,result,first,form,image,shot=None):
    if not hasattr(type(engine),"survey_opening") or not ("unclear" in first.values() or
            (first.get("possession") in ("receiver_only","shared") and first.get("receiver_fingers")=="visible_gap")
            or conflict("fail" if first.get("hand_pose")=="unnatural" else "pass",first.get("grip_evidence"))):
        return first
    evidence={k:v for k,v in form.items() if k.endswith("_evidence")}
    question=("Independent handoff inspection. First trace the sleeve, wrist, finger ends and object edge. "
              "Judge finger geometry and scale against the same person's wrist. Identify the receiving hand by its reach. "
              "Touching includes any finger on the rim, wall or base. Visible_gap requires visible space next to every "
              "receiving fingertip. A shared object may have only one person supporting its weight. "
              "hand_pose=plausible for relaxed separated fingers, unnatural for fused, rigid or twisted digits. "
              "hand_scale=proportional for a palm that fits its own forearm. possession=giver_only if the giver "
              "alone holds the object. receiver_fingers=visible_gap for an air gap, touching for contact. "
              "Report what you see even when the grasp is not complete. Use unclear if hidden.")
    if shot:
        question+=" Use this to identify only who receives and who gives. Do not infer actual contact from the script. "+shot["motion_prompt"][:500]
    second={}
    for pair in (("hand_pose","grip_evidence","hand_scale","scale_evidence"),("possession","receiver_fingers"),
                 ("receiver_body","body_evidence","receiver_attention","attention_evidence")):
        names=[k for k in pair if k in form]
        if not names:
            continue
        if not any(first.get(k)=="unclear" for k in names) and pair[0]=="receiver_body":
            second.update({k:first[k] for k in names if k in first})
            continue
        schema={k:form[k] for k in sorted(names,key=lambda k:k not in evidence)}
        second.update(engine.survey_opening(job,question+" Judge only "+", ".join(names)+".",
                                          frame_review.obj(schema),[("Starting image",image)]))
    _record(result,"opening_grip",first,second)
    obs={k:second.get(k,"unclear") for k in form}
    if obs.get("possession") in ("receiver_only","shared") and obs.get("receiver_fingers")=="visible_gap":
        obs["receiver_fingers"]="unclear"
    return obs
