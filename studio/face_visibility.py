"""Resolve authored visibility per performer before prompting or looking at a take."""
import re

CONCEALED = {"hidden", "out", "insert", "mouth"}
DIRECTION = {
    "hidden": "Keep the face unreadable throughout turns and reflections. Use natural occlusion or deep shadow shared with hair, neck and clothing. Let faint reflected light fall off smoothly across the silhouette. Preserve the scene's lighting and texture.",
    "out": "Keep the entire face outside the crop throughout. Lock the camera boundary during movement.",
    "insert": "Locked macro of only the scripted hand, wrist and sleeve. Keep the entire head outside every edge throughout, even during movement. Hold the crop.",
    "mouth": "Isolate the scripted lip detail only, teeth only on cue. Crop above the mouth. Keep eyes, nose and the rest of the face completely concealed.",
    "visible": "Clearly show the scripted face with the original portrait's features. Preserve identity through movement.",
    "reveal": "Begin with the face completely unreadable. Only on the scripted reveal bring the original face clearly into view.",
}
ALLOWED = {
    "hidden": {"absent", "obscured"}, "out": {"absent"}, "insert": {"absent"},
    "mouth": {"mouth_only"}, "visible": {"clear"}, "reveal": {"clear"},
}


def cue(text):
    if re.search(r"hands? only|only (?:the |her |his )?hands?|手部特[写寫]|只[拍見见].{0,3}手部", text, re.I):
        return "insert"
    if re.search(r"face.{0,16}(?:off[- ]?screen|out (?:of )?(?:the )?frame|outside (?:the )?(?:frame|crop))|"
                 r"[脸臉].{0,4}[画畫]外|[镜鏡][头頭]不找[脸臉]", text, re.I):
        return "out"
    if re.search(r"(?:only|just) (?:the |her |his )?(?:lips|mouth)|(?:lips|mouth) only|只[拍露見见有]?[双雙]?[唇嘴](?!角)|唇[缘緣]只有", text, re.I):
        return "mouth"
    if re.search(r"(?:hide|conceal|obscure|(?:never|do not|don't) (?:show|reveal)).{0,16}face|"
                 r"no (?:visible |readable )?face|face.{0,22}(?:hidden|concealed|unreadable|obscured|in (?:deep )?(?:shadow|darkness)|(?:never|not) visible)|"
                 r"(?:遮|藏|看不到|不露|不[见見]|暗)[脸臉]|[脸臉].{0,6}(?:沉黑|藏|[隐隱]|暗[处處]|[阴陰]影|遮住)|只[见見].{0,8}[后後][脑腦]", text, re.I):
        return "hidden"
    if re.search(r"\breveals?\b.{0,18}\bface\b|揭面|[显顯]面|露出.{0,5}(?:[脸臉]|眉眼)", text, re.I):
        return "reveal"
    if re.search(r"face (?:is )?(?:clearly )?visible|show (?:the |her |his )?face|看清.{0,6}[脸臉]", text, re.I):
        return "visible"


def scoped(text, key, assets, people, defaults):
    """Unattributed restrictions in a group may refine a single concealed role."""
    result = []
    for clause in re.split(r"[，。；,;.!?\n]", text):
        named = [k for k in people if assets[k]["name"].casefold() in clause.casefold()]
        if len(people)>1 and re.match(r"\s*露出.+的眉眼",clause):
            # A borrowed likeness is the object of the reveal, not the performer.
            named = [k for k in people if defaults[k]=="reveal"]
        if key in named or len(people)==1:
            result.append(clause)
        elif not named and defaults.get(key) in CONCEALED and sum(v in CONCEALED for v in defaults.values())==1:
            if cue(clause) in CONCEALED:
                result.append(clause)
    return " ".join(result)


def resolve(shot, assets, people, scene, project=None, index=0):
    fields = scene.get("fields", {})
    defaults = {}
    for key in people:
        a = assets[key]
        authored = a.get("description","").split(" Visible reference details")[0]+"\n"+(a.get("design_notes") or "")
        defaults[key] = cue(authored)
        explicit = re.search(r"(?im)^face visibility:\s*(hidden|out|mouth|visible|insert)\s*$",authored)
        if explicit:
            defaults[key] = explicit[1].lower()
    image = shot["image_prompt"]
    action = shot["motion_prompt"].removeprefix(image)
    original = " ".join(str(fields.get(k,"")) for k in ("image_prompt","motion","direction","camera","lighting","notes"))
    rows = (project or {}).get("storyline") or []
    guide = rows[index].get("scene_bible",{}) if index<len(rows) else {}
    part, parts = guide.get("part",1), guide.get("parts",1)
    result = {}
    for key in people:
        a = assets[key]
        name = a["name"]
        def local(text):
            return cue(scoped(text,key,assets,people,defaults))
        opening, move, source = (local(t) for t in (image,action,original))
        scripted_move = local(fields.get("motion",""))
        # Restrictions survive subdivision. A reveal in a later part cannot
        # authorize a portrait in this part, even if the planner adds one.
        mode = defaults[key]
        if mode == "reveal":
            mode = "visible"
        if source in CONCEALED:
            mode = source
        if opening in CONCEALED or opening and not mode:
            mode = opening
        if move in CONCEALED and mode not in {"out","insert","mouth"}:
            mode = move
        if opening in {"visible","reveal"} and local(fields.get("image_prompt","")) in {"visible","reveal"}:
            mode = "visible"
        transition = (scripted_move=="reveal" and opening not in {"visible","reveal"}) or (
            not original.strip() and move=="reveal" and mode not in CONCEALED)
        if re.search(r"(?:两|兩|二)人都是.{0,10}[脸臉]|both faces (?:are )?(?:clearly )?visible", image, re.I):
            mode = "visible"
        if mode=="out" and re.search(r"手背|袖口|wrist|hand|袖[边邊]",image,re.I):
            mode = "insert"
        for entry in re.split(r"[;；\n]",str(fields.get("face_visibility",""))):
            subject, _, value = entry.partition("=")
            if subject.strip().casefold()==name.casefold() and value.strip().lower() in DIRECTION:
                mode = value.strip().lower()
                transition = mode=="reveal"
        if transition:
            # Follow the action in its own subdivision. When the action was
            # paraphrased away, reserve the release for the last part.
            prior = (project or {}).get("shots",[])[max(0,index-part+1):index]
            if any(local(s["motion_prompt"].removeprefix(s["image_prompt"]))=="reveal" for s in prior):
                mode = "visible"
            elif move=="reveal" or part==parts:
                mode = "reveal"
            else:
                mode = "hidden"
        if mode:
            spec = a.get("design_spec") or {}
            result[key] = {"name":name, "mode":mode,
                           "appearance":" ".join(str(spec.get(k,"")) for k in ("hair","outfit")).strip()[:180]}
    return result


def direction(policy, temporal):
    return " ".join(rule["name"]+" — "+DIRECTION[stage(rule,temporal)] for rule in policy.values())


def stage(rule, temporal):
    return "hidden" if rule["mode"]=="reveal" and not temporal else rule["mode"]


def survey(policy, solo):
    # Neither target visibility nor the reference pictures go into this pass.
    subjects = {k:("any person anywhere in frame" if solo else rule["appearance"] or rule["name"])
                for k,rule in policy.items()}
    prompt = ("Inspect only these candidate images, including both edges, dim areas, reflections and partial profiles. "
              "For each subject report the FIRST image and the MOST exposed facial detail anywhere in the sequence. "
              "absent = face completely outside the image or entirely turned away. obscured = head visible but "
              "no readable facial detail. A silhouette with rim light only on the outer outline "
              "(including a side contour of the chin or nose) is obscured. Soft shadow gradients alone "
              "do not reveal features. Inspect INSIDE the contour. "
              "mouth_only = isolated lips or teeth. features = even one eye, nose, cheek or partly lit facial "
              "surface discernible inside the outline. clear = recognizable fully readable face. If unsure use uncertain. "
              "Cite frame number, location and specific visible detail. Never infer hidden features. Subjects: "+str(subjects))
    level = {"type":"string","enum":["absent","obscured","mouth_only","features","clear","uncertain"]}
    item = {"type":"object","additionalProperties":False,"required":["evidence","first","most_visible"],
            "properties":{"evidence":{"type":"string","minLength":1,"maxLength":250},"first":level,"most_visible":level}}
    return prompt, {"type":"object","additionalProperties":False,"required":list(policy),
                    "properties":{k:item for k in policy}}


def verify(policy, observed, temporal):
    verdict = "pass"
    details = []
    for key, rule in policy.items():
        entry = observed.get(key) if isinstance(observed,dict) else None
        entry = entry if isinstance(entry,dict) else {}
        first, peak = entry.get("first"), entry.get("most_visible")
        evidence = entry.get("evidence")
        mode = stage(rule,temporal)
        details.append(f"{rule['name']} ({mode}), first {first}, most visible {peak}. {evidence}")
        known = {"absent","obscured","mouth_only","features","clear"}
        if not all(isinstance(x,str) and x in known for x in (first,peak)) or not isinstance(evidence,str) or evidence.strip().lower() in {"","pass","n/a","none"}:
            if verdict!="fail":
                verdict = "uncertain"
        elif peak not in ALLOWED[mode] or first not in (ALLOWED["hidden"] if mode=="reveal" else ALLOWED[mode]):
            verdict = "fail"
    return verdict, " ".join(details)
