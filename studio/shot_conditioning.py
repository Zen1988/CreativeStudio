"""Separate reusable identity from the appearance requested by one shot."""
import json
import re
from . import face_visibility, physical_logic, scene_blueprint, scene_expansion, voice_gender


def empty_cast(shot):
    return ("cast" in shot.get("incoming", {}) and not shot["incoming"]["cast"]
            and not shot.get("outgoing", {}).get("cast"))


def camera_only(shot):
    if not empty_cast(shot):
        return False
    return bool(re.search(r"first.person|\bPOV\b|第一人[称稱]", shot["image_prompt"]+" "+shot["motion_prompt"], re.I))


def forward_move(text):
    return bool(re.search(r"向[内內前]走|走[进進入]|往[里裡前]走|前[进進推]|推[进進]|(?:walk|move|dolly|push)\w* (?:forward|in|into)|steps? forward",text,re.I))


def camera_approach(text):
    return bool(re.search(r"镜头.{0,6}(?:推近|推入|推进|拉近|俯冲|降入)|攝影機.{0,6}(?:推近|推進)|"
                          r"变焦拉近|緩慢推近|缓慢推近|慢慢推近|\bzoom(?:s|ing)? (?:in|into)\b|"
                          r"\b(?:dolly|dollies|dollying) (?:in|forward)\b|\bcamera (?:slowly )?(?:pushes in|descends)\b",text,re.I)
                and not re.search(r"no zoom|do not zoom|without zoom|禁止变焦|不要推近",text,re.I))


def empty_motion(shot):
    """Describe optical motion positively. LTX can animate subjects in a negated caption."""
    text = shot["motion_prompt"]
    if camera_only(shot):
        text = re.sub(r"第一人[称稱]", "摄影机视角", text)
        text = re.sub(r"(?:向[内內前]|往[里裡前])走[一二两兩三几幾\d]*步?|走[进進入]", "摄影机平稳向前推进一小段", text)
        text = re.sub(r"呼吸(?:带来|帶來)?", "镜头带有",text)
        text = re.sub(r"视线|視線", "镜头焦点",text)
        text = re.sub(r"向左[转轉]", "镜头向左摇",text)
        text = re.sub(r"向右[转轉]", "镜头向右摇",text)
        text = re.sub(r"first.person(?: view)?|\bPOV\b", "camera perspective", text, flags=re.I)
        text = re.sub(r"(?:walk\w*|mov\w*) (?:forward|into)|(?:take\w* )?(?:two |a few )?steps? forward",
                      "a slow forward camera dolly with natural parallax ", text, flags=re.I)
        text = re.sub(r"breathing|footsteps?", "gentle camera sway ",text,flags=re.I)
        text = re.sub(r"gaze", "camera focus ",text,flags=re.I)
    text = re.sub(r"无人|無人|没有人|沒有人", "空旷寂静",text)
    text = re.sub(r"no (?:people|persons?|humans?|figures?)\b", "empty",text,flags=re.I)
    # A cast-free shot can still require moving objects, changing light or
    # uninterrupted camera travel. Do not add a competing retry trajectory.
    if shot.get("prop_insert"):
        return "The scripted objects remain in view in an unoccupied setting.\n"+text
    if shot.get("shooting_plan"):
        return "One unoccupied setting throughout.\n"+text
    level = shot.get("motion_retry",0)
    strategies = [
        "One uninterrupted view of the empty setting. Keep the open space clear throughout.",
        "Environmental detail study. The original surfaces fill the entire view from start to finish. The space stays completely deserted.",
        "A single precise camera setup on the vacant location. Stable geometry, unobstructed sight lines and restrained continuous motion.",
        "Preserve the opening composition as an empty architectural plate. Very gradual movement with a gentle stop.",
        "Minimal continuous changes in light and texture across the original empty setting. Smooth, steady exposure."
    ]
    caption = strategies[min(level,len(strategies)-1)]
    if camera_only(shot):
        caption += " A slow forward camera dolly creates natural parallax and eases to a stop." if forward_move(shot["motion_prompt"]) else " The camera controls the viewpoint."
    return caption+"\n"+text


def video_prompt(shot, assets):
    plan = shot.get("scene_plan")
    base_motion = shot.get("caption") or shot["motion_prompt"]
    if not shot.get("caption") and scene_blueprint.has_scene_plan(plan) and any(plan.get(k) for k in ("camera","look","atmosphere","continuity")):
        base_motion = scene_blueprint.merge_prompt(base_motion, plan, temporal=True)
    if shot.get("director_motion") and empty_cast(shot) and not projected(shot,assets) and not any(a.get("form")=="shadow" for a in assets.values()):
        prompt = empty_motion({**shot, "motion_prompt": base_motion,
                               "prop_insert":any(a.get("kind")=="prop" for a in assets.values())})
        if shot.get("edit_direction"):
            prompt += "\n"+shot["edit_direction"]
    else:
        prompt = base_motion + "\n" + constraints(shot,assets,temporal=True)
    if shot.get("hand_direction"):
        prompt += "\n"+shot["hand_direction"]
    if shot.get("repair_notes"):
        prompt += "\nCorrection from preceding review: " + shot["repair_notes"]
    if shot.get("reveal_guide"):
        prompt+="\nCarry the incoming camera momentum around the post. Reach the guide by 0.75 seconds, then play the reaction."
    if shot.get("landing_guide"):
        if shot["landing_guide"].get("source")=="post_approach":
            from .handoff import POST_MOVE
            if handoff(shot):
                prompt+="\nOne transfer only. The receiver keeps the single object, the giver stays behind."
            prompt+="\n"+POST_MOVE
        prompt+=("\nTravel continuously to the destination image. Reach its framing and subject placement "
                 "on the final displayed frame, preserving natural motion throughout the approach.")
    return prompt


def rear_view(shot):
    return bool(re.search(r'from behind|rear view|back (?:to|towards?) (?:the )?camera|背影|背面|从背后|從背後',
                          shot['image_prompt'], re.I))


def visible_characters(shot, assets):
    cast = set(shot["incoming"]["cast"]) | set(shot["outgoing"]["cast"])
    pov = re.search(r'first.person|\bPOV\b|第一人稱|第一人称', shot['image_prompt']+' '+shot['motion_prompt'],re.I)
    return [key for key,a in assets.items() if key in cast and a['kind']=='character'
            and a.get('form')!='shadow' and (not pov or a['name'].casefold() in shot['image_prompt'].casefold())]


def nonhuman(asset):
    species = str((asset.get("design_spec") or {}).get("species") or "").strip().lower()
    if species in {"human","person","人","人类","人類"}:
        return False
    return bool(re.search(r'\b(dog|canine|cat|feline|wolf|animal|horse|bird|robot|monster|creature)\b|狗|犬|猫|貓|狼|兽|獸|馬|马|鸟|鳥',
                          species or asset.get("description",""),re.I))


def required_people(shot, assets):
    return [k for k in visible_characters(shot,assets) if not nonhuman(assets[k])]


def build_profiles(shot, assets):
    """Use published facts, excluding the director's generated scene observations."""
    profiles = {}
    for key in required_people(shot,assets):
        asset = assets[key]
        body = (asset.get("design_spec") or {}).get("body","").strip()
        if not body:
            # Older imports kept separate Word fields only in design_notes.
            body = " ".join(line.strip() for line in asset.get("design_notes","").splitlines()
                           if re.match(r"\s*(age|height|stature|build|proportions|body)\s*[:：]",line,re.I))
        description = asset.get("description","").split(" Visible reference details (written direction takes priority):")[0]
        profiles[key] = {"name":asset["name"],"body":body[:600],"description":description[:500]}
    return profiles


def height_cm(asset):
    """Use published stature only. Do not turn a prop measurement into a height."""
    design=asset.get("design_spec") or {}
    fields=[design.get("height_cm"),design.get("height"),design.get("body"),
            asset.get("design_notes"),asset.get("description","").split(" Visible reference details")[0]]
    for i,source in enumerate(fields):
        text=str(source or "").strip()
        if i<2 and re.fullmatch(r"\d{2,3}",text):
            text+=" cm"
        for part in re.split(r"[,，。;\n；]",text):
            part=part.strip().rstrip(".")
            value=re.search(r"(?<![\d.])(\d{2,3}(?:\.\d+)?|[012]\.\d+)\s*(cm\b|厘米|公分|米|m\b)",part,re.I)
            if not value:
                continue
            if not (re.search(r"身高|\bheight\b|\btall\b",part,re.I) or
                    re.fullmatch(r"(?:约|約|about|approximately|~|≈)?\s*",part[:value.start()],re.I)
                    and not part[value.end():].strip()):
                continue
            cm=float(value[1])*(100 if value[2].lower() in ("m","米") else 1)
            if 30<=cm<=270:
                return round(cm,1)


def relative_height(shot,assets):
    cast=[]
    for k in required_people(shot,assets):
        if shot.get("face_policy",{}).get(k,{}).get("mode") in ("insert","mouth","out"):
            continue
        height=height_cm(assets[k])
        if height:
            cast.append((height,assets[k]["name"]))
    if len(cast)<2:
        return ""
    cast.sort()
    line=", ".join(f"{name} {height:g} cm" for height,name in cast)
    if len(cast)==2:
        line+=f" (difference {cast[1][0]-cast[0][0]:g} cm)"
    return ("Bible standing heights at equal depth on level ground: "+line+". Maintain relative scale "
            "through movement. Allow perspective, pose, footwear and elevation. Keep the scripted crop.")


def build_direction(shot, assets):
    profiles = build_profiles(shot,assets)
    if not profiles:
        return ""
    # Keep story events and reference expressions out of the motion caption.
    facts = []
    for profile in profiles.values():
        traits = [s for s in re.split(r"[。；;\n]|(?<!\d)\.(?!\d)",profile["description"])
                  if re.search(r"\d\s*(?:cm|m\b|ft|years?|岁|歲|厘米|公分|米)|\badult\b|stature|dwarfism|"
                               r"\b(?:tall|short|lean|stocky|slender|child|teenager|elderly|long[- ]?leg\w*)\b|"
                               r"成年|成人|儿童|兒童|少年|矮|侏儒|高大|清瘦|健壮|纤细|微驼|长腿|長腿",s,re.I)]
        details = " ".join([profile["body"]," ".join(traits)[:180]]).strip()
        facts.append(profile["name"]+" — "+(details or "published appearance"))
    return ("Match each character's published age, stature, head-to-shoulder scale, torso length and full leg-to-torso proportions. "
            "Preserve individual builds and relative heights at equal depth throughout movement; keep long legs long and never compress limbs unless perspective is required by a scripted special angle. "
            "Adults retain mature skeletal proportions at their specified height. Keep visible human hands strictly to five natural separated fingers (one thumb and four fingers) and keep both eyes symmetrical, crisp and aligned to the scripted gaze. "
            "Allow perspective and bent joints without shortening bones. "+" | ".join(facts))


def animal_direction(shot, assets):
    people = set(required_people(shot, assets))
    animals = [k for k in visible_characters(shot, assets) if k not in people]
    if not animals:
        return ""
    facts = []
    for key in animals:
        asset = assets[key]
        spec = asset.get("design_spec") or {}
        parts = [str(spec.get(f) or "").strip() for f in ("species", "hair", "face", "body", "outfit") if str(spec.get(f) or "").strip()]
        desc = asset.get("description", "").split(" Visible reference details (written direction takes priority):")[0].strip()
        detail = "; ".join(parts)[:240] or desc[:240]
        facts.append(f"{asset['name']} — {detail}")
    return ("ANIMAL CONTINUITY: preserve each animal's exact species, breed, coat/fur/feather BASE COLOR (never let warm or cool lighting shift coat color, e.g. black fur stays black and never turns yellow/brown), "
            "markings, ear/muzzle/tail shape, natural limb/paw count and attached accessories. " + " | ".join(facts))


def surface_insert(shot):
    text = shot.get("image_prompt","")
    return bool(re.search(r"wall|plaster|stucco|墙|牆|灰泥|壁",text,re.I) and
                re.search(r"close.up|detail|fill[s ]+.*frame|insert shot|近景|特写|特寫|占满|佔滿",text,re.I))


def projected(shot,assets):
    text = shot["image_prompt"]+" "+shot["motion_prompt"]
    if not re.search(r"\bwall\b|牆|墙|壁",text,re.I):
        return False
    return any(a.get("form")=="shadow" for a in assets.values()) or bool(re.search(
        r"cast shadow|shadow (?:falls |cast )?(?:on|across) (?:the |a )?wall|wall shadow|"
        r"墙[面上].{0,8}影子|牆[面上].{0,8}影子|扁平投影|投[射在].{0,4}[墙牆]",text,re.I))


def locked_projection(shot,assets):
    return projected(shot,assets) and bool(re.search(
        r"定机|定機|锁机|鎖機|镜头不动|locked.off|fixed camera|static camera",shot["motion_prompt"],re.I))


def handoff(shot):
    text = shot["image_prompt"]+" "+shot["motion_prompt"]
    return physical_logic.transfer(text)


def direction_rules(shot,assets,temporal=True):
    rules = []
    if surface_insert(shot):
        rules.append("Frame the requested surface detail. The scene picture defines composition. The wider location supplies materials and light only. Keep off-frame landmarks outside the view.")
    if locked_projection(shot,assets):
        rules.append("Tripod locked. Pin the base of the shadow to the same cracks in plaster. Preserve wall texture under it. Only the scripted contour edges stretch within the wall plane. Keep the mass still and finish the requested lighting cue.")
    if handoff(shot) and not temporal:
        rules.append("Show only the opening instant of the exchange. Keep one object and the scripted starting grip.")
    elif handoff(shot):
        rules.append("Complete the handoff before the departure. Track one object through contact and release. It stays with the recipient. Preserve each visible face, accessories and wardrobe before and after occlusion. Only the scripted subjects leave.")
    return " ".join(rules)


def check_framing(shot, assets):
    text = shot["image_prompt"]+" "+shot["motion_prompt"]
    if (re.search(r'first.person|\bPOV\b|第一人稱|第一人称',text,re.I)
            and re.search(r'follow(?:s|ing)? (?:a |the )?(?:man|woman|person)|跟随一|跟隨一',text,re.I)
            and not visible_characters(shot,assets)):
        raise ValueError("The camera is first-person but also follows an unnamed figure. Name the visible character in the image prompt or remove the figure.")


def solo(shot, assets):
    text = shot['image_prompt']+' '+shot['motion_prompt']
    if re.search(r'\b(crowd|extras|passers.by|pedestrians|bystanders|onlookers|mirror|reflection of|audience|disappears?|leaves the frame|enters the frame|hand only|insert shot)\b|人群|路人|群众|鏡|镜|消失|走出画面|手部特写|微距|侧脸局部|第一人称|第一人稱',text,re.I):
        return False
    visible = required_people(shot,assets)
    if len(visible)!=1 or shot["incoming"]["cast"]!=shot["outgoing"]["cast"]:
        return False
    return len(visible_characters(shot,assets))==1


def performer_cue(asset):
    actor = asset["performer"]
    if actor.get("resemblance"):
        return (f"{asset['name']} echoes the reference's outer head and jaw contour, neck, shoulders, build, hair silhouette and movement. "
                "Keep this role's own identity, wardrobe, crop and lighting. "+actor.get("direction","")).strip()
    return (f"{asset['name']} is performed by {actor['name']}. One person. Match the performer's build, "
            "hair silhouette and proportions under the role's wardrobe and scripted lighting. "
            "Keep the role's face visibility and crop. "+actor.get("direction","")).strip()


def reference_name(picture, assets):
    for asset in assets.values():
        actor = asset.get("performer")
        if actor and picture in actor["images"]:
            if actor.get("resemblance"):
                return actor["name"]+" (silhouette reference only for "+asset["name"]+")"
            return actor["name"]+" performing "+asset["name"]+" (identity and proportions only)"
    return next(a["name"] for a in assets.values() if picture in a["images"])


def performer_view(shot, key, asset):
    actor = asset.get("performer")
    mode = shot.get("face_policy",{}).get(key,{}).get("mode")
    if not actor or mode in ("insert","mouth"):
        return None
    roles = ["full_body_profile","full_body_three_quarter","full_body_back","full_body_front"]
    if rear_view(shot):
        roles.insert(0,"full_body_back")
    elif not actor.get("resemblance") and mode not in face_visibility.CONCEALED and mode != "reveal":
        roles = ["identity_photo","face_closeup"] + roles
    fallback = None if actor.get("resemblance") else actor["images"][0]
    return next((i for role in roles for i in actor["images"] if i.get("role")==role),fallback)


def constraints(shot, assets, temporal=False):
    policy = shot.get("face_policy",{})
    text = shot['image_prompt']+' '+shot['motion_prompt']
    positive = re.sub(r'\b(?:no|not|without|avoid)\s+(?:a\s+)?(?:smil\w*|grin\w*|laugh\w*)', '', text, flags=re.I)
    smile = bool(re.search(r'\b(?:smil\w*|grin\w*|laugh\w*)\b|微笑|邪笑|獰笑|狞笑|笑意', positive, re.I))
    special = direction_rules(shot,assets,temporal)
    rules = [special] if special else []
    scale = scene_expansion.scale_cue(shot,assets)
    if scale:
        rules.append(scale)
    if shot.get("physical_plan"):
        rules.insert(0,physical_logic.direction(shot["physical_plan"],temporal))
    if temporal and shot.get("edit_direction"):
        rules.append(shot["edit_direction"])
    if re.search(r'镜前空无一人|仅在玻璃内|镜外没有身体|reflection only|only (?:the |his |her )?reflection',text,re.I):
        rules.append("Only the reflection is visible within the glass. Keep the space outside the mirror empty, including the foreground. Preserve the exact mirror framing.")
    elif re.search(r'真人静止|only the reflection smiles',text,re.I):
        rules.append("Keep the real person motionless. Only the reflected face changes expression.")
    people = required_people(shot,assets)
    if temporal and (len(people)>1 or re.search(
            r"遮挡|遮擋|掠过|掠過|经过|經過|\b(?:occlu\w+|behind|foreground|passes by|reappears?)\b",text,re.I)):
        visible = [assets[k]["name"] for k in people if assets[k].get("form")!="shadow"
                   and policy.get(k,{}).get("mode") not in face_visibility.CONCEALED]
        if visible and not rear_view(shot):
            rules.append("Keep distinct identities for "+", ".join(visible)+
                         ". Whenever visible, each face keeps its own eye spacing, cheekbones and jawline. "
                         "Resume the same features after any foreground crossing.")
    for key in people:
        if performer_view(shot,key,assets[key]):
            rules.append(performer_cue(assets[key]))
    if len(people)==1 and policy.get(people[0],{}).get("mode") in {"mouth","insert"}:
        rules.append("Stay tight on the specified detail. Maintain natural local anatomy, exact five-finger hand structure and natural proportions.")
    elif people and all(policy.get(k,{}).get("mode") in ("hidden","out") for k in people):
        rules.append("Keep the approved build, hair outline, proportions and wardrobe throughout the movement.")
    elif people:
        if temporal and shot.get("shooting_plan"):
            rules.append("Keep the approved age, stature, body proportions, clothing, natural eyes and five-finger hands throughout.")
        else:
            rules.append(build_direction(shot,assets))
    animal_lock = animal_direction(shot, assets)
    if animal_lock and not projected(shot, assets):
        rules.append(animal_lock)
    if solo(shot, assets):
        rules.append("Only one person in the entire frame. The foreground and distant background remain otherwise deserted throughout.")
    if empty_cast(shot):
        rules.append("Unpopulated shot. Keep the setting empty throughout. No people or animals enter the frame.")
    elif not people and projected(shot,assets):
        pass  # A shadow has no human expression or wardrobe.
    elif not people and visible_characters(shot,assets):
        rules.append("Keep the referenced species, exact coat color, markings, proportions and attached accessories. Follow the scripted animal movement in order.")
    elif policy:
        rules.append(face_visibility.direction(policy,temporal))
    elif rear_view(shot):
        rules.append("REAR VIEW: follow behind the subject. Match the approved back view, hair, build, wardrobe and footwear. Keep the face out of view.")
    elif shot.get("relation")=="continue" and not smile:
        rules.append("Keep the expression from the previous ending unless this action changes it. Preserve differences between a person and a reflection.")
    elif not smile and temporal and shot.get("shooting_plan"):
        rules.append("Preserve the opening expression unless the scripted action changes it.")
    elif not smile:
        rules.append('EXPRESSION FOR THIS SHOT: neutral or serious, relaxed closed lips, level mouth corners, natural unposed face. No smile, grin, laughter or exposed teeth. A smile described elsewhere in the story belongs only to that later shot; never inherit expressions from reference images.')
    else:
        rules.append('EXPRESSION FOR THIS SHOT: apply the scripted expression only to the subject explicitly named in this shot. A smiling reflection does not make the real person smile.')
    if temporal:
        vocal_lock = voice_gender.conditioning_rule(shot, assets)
        if vocal_lock:
            rules.append(vocal_lock)
    if not projected(shot,assets) and re.search(r'first.person|\bPOV\b|第一人稱|第一人称', text, re.I):
        rules.append('CAMERA: first-person viewpoint through the observer\'s eyes. The observer is behind the camera, not a person walking toward it. No visible observer face or full body.')
    shadow = [a for a in assets.values() if a.get('form') == 'shadow']
    if shadow and re.search(r'wall|牆|墙|壁', text, re.I):
        rules.append('WALL SHADOW: the visible subject is the WALL SURFACE with an area of blocked light on it. The horned outline is a flat two-dimensional projected shadow attached to that wall. Plaster texture, cracks and rain streaks continue visibly through its dark interior. The shadow follows the wall perspective and ends at wall edges. Use shadow references ONLY for the outer contour. There is no physical animal in the scene: no volumetric body, fur surface, face, eyes, teeth, specular highlights, paws standing on the ground, or separate creature in front of the wall. Keep the camera focused on the textured wall. During motion only the projected dark contour moves across the wall; no animal materializes.')
    return '\n'.join(rules)


def restage_body(shot, assets):
    """A rejected pose must not displace the published body view on a rebuild."""
    if not shot.get("body_restage") or shot.get("relation")=="continue":
        return False
    people = required_people(shot,assets)
    return any((i.get("role") or "").startswith("full_body_") for k in people for i in assets[k]["images"])


def image_inputs(shot, assets, style, reserve=0):
    restage = restage_body(shot,assets)
    text = shot['image_prompt']+' '+shot['motion_prompt']
    pov = bool(re.search(r'first.person|\bPOV\b|第一人稱|第一人称', text, re.I))
    visible = set(shot['incoming']['cast']) | set(shot['outgoing']['cast'])
    references, labels, secondary, performers = [], [], [], []
    for key, asset in assets.items():
        rule = shot.get("face_policy",{}).get(key)
        concealed = rule and face_visibility.stage(rule,False) in face_visibility.CONCEALED
        if reserve and asset["kind"]=="location" and surface_insert(shot):
            # Do not condition a close-up on a competing wide establishing image.
            continue
        projected = asset.get('form') == 'shadow' and bool(re.search(r'shadow|silhouette|影',text,re.I))
        observer = pov and asset['name'].casefold() not in shot['image_prompt'].casefold()
        if not asset.get('images') or (asset['kind']=='character' and not projected and (key not in visible or observer)):
            continue
        if asset.get('form') == 'shadow':
            if shot.get("composition_reference") and not shot.get("surface_parent") and shot.get("physical_plan",{}).get("wall"):
                continue  # The supplied wall study already includes the contour in place.
            item = next((i for i in asset['images'] if i.get('role')=='silhouette_profile'), asset['images'][0])
            label = f"{asset['name']}: OUTLINE REFERENCE ONLY. Project just the specified contour onto the wall, retaining the surface grain and perspective."
        else:
            if asset['kind']=='character':
                source = performer_view(shot,key,asset)
                if source:
                    performers.append((source,asset,len(references)+1))
                close = bool(re.search(r'close.up|portrait|特寫|特写',text,re.I))
                roles = ('identity_photo','face_closeup','full_body_front','full_body_three_quarter') if close else ('identity_photo','full_body_front','full_body_three_quarter','face_closeup')
                if concealed:
                    roles = ("silhouette_profile","full_body_back","full_body_profile","full_body_three_quarter","full_body_front")
                elif rear_view(shot):
                    roles = ('full_body_back', *roles)
                elif re.search(r'\bprofile\b|侧面|側面',shot["image_prompt"],re.I):
                    roles = ('full_body_profile', *roles)
            elif asset['kind']=='location':
                roles = ('establishing_wide','reverse_view')
            else:
                roles = ()
            item = next((image for role in roles for image in asset['images'] if image.get('role')==role),asset['images'][0])
            description=asset["description"]
            if shot.get("director_opening"):
                # Generated observations often copy the portrait's gaze and framing.
                description=description.split(" Visible reference details (written direction takes priority):")[0]
            label = f"{asset['name']}: {description}; {asset.get('design_notes','')}"
            if asset["kind"]=="location" and shot.get("arrival_entry"):
                label += " Reference for architecture and materials only. Recompose from farther outside to reveal the entrance and the open approach."
            if asset['kind']=='character':
                if re.search(r'\bmirror\b|镜|鏡',text,re.I):
                    extra = ('identity_photo','face_closeup','full_body_back','full_body_front')
                elif rear_view(shot):
                    extra = ('full_body_profile','full_body_three_quarter')
                elif item.get("role") in ("face_closeup","identity_photo"):
                    extra = ('full_body_front','full_body_three_quarter','full_body_profile')
                else:
                    extra = ('identity_photo','face_closeup','full_body_three_quarter','full_body_front')
                if concealed and source and asset["performer"].get("resemblance"):
                    label = f"{asset['name']}: Wardrobe only. Take the silhouette from the linked performer. Follow the scripted lighting."
                elif concealed:
                    label = f"{asset['name']}: Use only for clothing, proportions and silhouette. Preserve the scripted crop and concealment."
                elif restage and not nonhuman(asset):
                    # Pair the primary identity with a scale reference, keeping
                    # each other pictured asset's slot.
                    if item.get("role") in ("face_closeup","identity_photo"):
                        extra = ("full_body_front","full_body_three_quarter","full_body_profile","full_body_back")
                    elif (item.get("role") or "").startswith("full_body_"):
                        extra = ("identity_photo","face_closeup")
                    secondary.insert(0,(asset,extra,len(references)+1))
                elif not shot.get("simplify_cast"):
                    secondary.append((asset,extra,len(references)+1))
                if shot.get("director_opening") and not concealed and not nonhuman(asset):
                    label += " Match this person's likeness only. Follow the opening pose and eyeline."
                elif not concealed and item.get('role')=='identity_photo' and not nonhuman(asset):
                    label += " Original identity photograph. Match visible facial bone structure, eye shape, nose bridge, skin tone, proportions, hairline and distinctive features; never substitute a stranger or foreign face. Use the specified wardrobe and setting for this scene."
                if nonhuman(asset):
                    label += " Preserve this animal's exact species, breed, coat/fur/feather base color (never shift coat color under scene lighting), markings, body proportions, natural limb count and accessories."
                elif not concealed and not shot.get("director_opening"):
                    label += ' ONE individual only. Preserve this exact person\'s own face, heritage features, hair and clothing from this reference. Do not swap in another person\'s face or transfer their clothing or features to another person.'
        references.append(item)
        labels.append(f'Reference {len(references)}: {label}')
    # Reserve the scene guide and every primary asset before filling spare slots.
    from .contracts import CAPABILITIES
    for source, role, primary in performers:
        if source in references:
            continue
        label = (f"Body, head contour and hair reference for {role['name']} only. Use the costume of reference "
                 f"{primary}. Follow the shot's framing, lighting and gesture. Render this role once.")
        if len(references) < CAPABILITIES["image_references"]-reserve:
            references.append(source)
            labels.append(f"Reference {len(references)}: {label}")
        else:
            references[primary-1] = source
            labels[primary-1] = (f"Reference {primary}: {role['name']} body and hair only. "
                                 "Use the role's wardrobe. "+str((role.get("design_spec") or {}).get("outfit","")))
    for asset, roles, primary in secondary:
        if len(references) >= CAPABILITIES["image_references"]-reserve:
            break
        other = next((r for role in roles for r in asset['images'] if r.get('role')==role
                      and all((r.get("sha256") or r["path"]) != (x.get("sha256") or x["path"]) for x in references)), None)
        if other:
            references.append(other)
            labels.append(f"Reference {len(references)}: alternate {other['role'].replace('_',' ')} of the SAME {asset['name']} as reference {primary}. Use for appearance only. Show that subject once, in the requested pose.")
    # Clarification answers may describe events at a different point in the story.
    # They inform planning, but must not be pasted into every character appearance.
    # A directed keyframe already contains the camera setup and opening light.
    # Never merge the final pose or a later reveal into this still.
    plan = None if shot.get("shooting_plan") else shot.get("scene_plan")
    base_image_prompt = (
        scene_blueprint.merge_prompt(shot["image_prompt"], plan, temporal=False)
        if scene_blueprint.has_scene_plan(plan) and any(plan.get(k) for k in ("camera", "look", "atmosphere", "continuity"))
        else shot["image_prompt"]
    )
    prompt = f"{base_image_prompt}\n{constraints(shot,assets)}\nShared style: {style}\n"+'\n'.join(labels)
    if shot.get("hand_direction"):
        prompt += "\n"+shot["hand_direction"]
    prompt += '\nIncoming scene state: '+json.dumps(shot['incoming'],ensure_ascii=False)
    people = [assets[key]['name'] for key in required_people(shot, assets)]
    if people:
        prompt += '\nNAMED CAST: '+', '.join(people)+'. Show exactly ONE of each named individual.'
        if restage:
            prompt += ('\nUse the full-body view for skeletal scale, shoulder width, torso length and long bone lengths. '
                       'Match the character’s age and build. Use the portrait for facial features only. '
                       'Preserve the scripted pose in perspective with distinct, readable joint positions.')
            if len(people)==1 and re.search(r"蹲|crouch|squat",shot["image_prompt"],re.I):
                prompt += (' Show the crouch with staggered legs, one knee forward, hips lifted clear of the heels, '
                           'and the chest lifted clear of the thighs. Keep the head aligned above the shoulders.')
        if solo(shot,assets):
            prompt += ' One solitary subject. Keep the entire background empty.'
        else:
            prompt += ' Preserve each person’s own anatomy, visible features and clothing.'
    if empty_cast(shot) and any(a.get("kind")=="prop" for a in assets.values()):
        prompt += '\nUnoccupied setting. Preserve the scripted props, their size, placement and contact with the supporting surfaces.'
    elif empty_cast(shot) and surface_insert(shot):
        prompt += '\nUnoccupied surface insert. Retain the requested crop without widening the view.'
    elif empty_cast(shot):
        prompt += '\nEmpty establishing view. Use only the architecture, setting and light from the references. Keep the entire frame unoccupied.'
    else:
        prompt += '\nPreserve identity and spatial landmarks. Reference sheets depict ONE individual, not multiple subjects. Render only this shot\'s requested camera view, never a reference-sheet layout. Scene appearance and expression override reference poses and expressions.'
    return prompt, references
