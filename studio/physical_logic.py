"""Translate authored prop handling into evidence requirements for each candidate."""
import re


def grip(text):
    side = re.search(r"(left|right|both)[ -]?(hand|arm)s?\b|([左右双雙])(手|臂)",text,re.I)
    if side:
        if side[1]:
            return side[1].lower()+"_"+side[2].lower()
        return {"左":"left","右":"right","双":"both","雙":"both"}[side[3]]+("_hand" if side[4]=="手" else "_arm")
    if re.search(r"(?:['’]s hand\b)|\b(?:carry|carries|carrying|holds?|held|holding|grips?|gripping|grasps?|in .*?hands?|between .*?fingers)\b|"
                 r"指[间間]|手[中里裡握持提执執]|握[住着著紧緊]|提[着著]|[执執]|夹在|夾在",text,re.I):
        return "hand"


def conflicts_with_hold(shot,text):
    """Do not insert a release that contradicts the recorded final grip."""
    held=shot.get("outgoing",{}).get("held_props",{})
    if not any(grip(str(v)) for v in held.values()):
        return False
    # A generated transition must not infer an impact from an adjacent
    # moving object. A scripted tap while retaining a grip is legitimate.
    contact = re.compile(
        r"\b(?:impact|collision|slams?|strikes?|hits?|thumps?|knocks?)\b|"
        r"\b(?:meets?|touches?|contacts?|lands? on|comes? to rest on|against)\s+(?:the |a )?"
        r"(?:wooden |polished )?(?:desk|table|counter|floor|ground|surface)\w*\b|"
        r"(?:碰到|撞到|撞击|砸在|触及|落在|搁到).{0,6}(?:桌|台面|地面)|撞擊|衝擊",re.I)
    if contact.search(text) and not contact.search(shot.get("motion_prompt","")):
        return True
    return bool(re.search(
        r"\b(?:sets?|puts?|places?|lays?|slams?)\b[^.;/]{0,65}\b(?:down|onto|on (?:a |the )?(?:desk|table|floor|ground))\b"
        r"|\b(?:drops?|releases?|lets? go of|hands? over)\s+(?:the |his |her |their |it\b)(?!(?:gaze|eyes|head|chin|voice|focus)\b)"
        r"|放下|放到|搁在|擱在|脱手|脫手|松开手|鬆開手",text,re.I))


def transfer(text):
    """Distinguish a hand moving toward a body part from giving away a prop."""
    return bool(re.search(
        r"递给|遞給|接过|接過|转交|轉交|手[里裡]接|接热饮|接熱飲|"
        r"\b(?:hand[- ]?off|receiv(?:es?|ed|ing)|hands? over (?!the (?:nose|mouth|face))|"
        r"hand(?:s|ed|ing)? (?:the |an? |his |her |their )?[\w-]+(?: [\w-]+){0,3} to (?!the (?:left|right))|"
        r"passes? (?:the |an? )[\w-]+(?: [\w-]+){0,3} to )\b",
        re.sub(r"\bhands? to (?:her |his |their |the )?(?:face|ear|temple|mouth|eyes?|nose|glasses|head)\b",
               "gesture",text,flags=re.I),re.I))


def worn_accessory(name,text):
    accessory=r"眼鏡|眼镜|墨镜|護目鏡|帽子|耳环|耳環|围巾|圍巾|领带|領帶|手表|手錶|\b(?:glasses|spectacles|eyeglasses|sunglasses|goggles|hat|earrings?|scarf|necktie|watch)\b"
    return bool(re.search(accessory,name,re.I)
                and re.search(r"佩戴|戴着|戴著|扶镜|扶鏡|扶.{0,4}眼[镜鏡]|调整|調整|\b(?:wears?|wearing|worn|adjust\w*|straighten\w*|push\w* up)\b",text,re.I)
                and not re.search(r"摘下|取下|拿下|脱下|脫下|\b(?:remov\w*|takes? off|takes? .{0,24} off|picks? up)\b",text,re.I))


def stop_required(action):
    # A camera, gaze or moving object coming to rest is a different instruction.
    travel = re.search(r"步行|缓步|緩步|前行|走[向到进進出上过過]|踏上|跑[向到]|"
                       r"\b(?:walk|run|stride|approach|step)(?:s|ing|ed)?\b",action,re.I)
    if not travel:
        return False
    end = action[travel.start():]
    end = re.sub(r"(?:镜头|鏡頭|视线|視線|焦点|焦點|目光|camera|focus|gaze)[^，,。.；;]*","",end,flags=re.I)
    return bool(re.search(r"停[下在住步]|止步|\b(?:stops?|halts?|comes? to a stop)\b",end,re.I)
                and not re.search(r"不停|不要停|without stopping|never stops?|does not stop|继续走|繼續走|walks? on|resumes? walking",end,re.I))


def tether_rule(text,assets,actors):
    """An active collar tether has different requirements from a later empty or broken chain."""
    if not actors or re.search(r"断链|断开|挣脱|脱落|垂链|末端落地|没有犬|off.leash|broken chain|unclip|detached|untethered|breaks free",text,re.I):
        return {}
    for asset in assets.values():
        if asset.get("kind")!="prop":
            continue
        name = asset["name"]
        facts = " ".join([text,name,asset.get("description","").split(" Visible reference details")[0]])
        if (re.search(r"链|鏈|牵引绳|拴绳|\b(chain|tether|leash|rope)\b",facts,re.I)
                and re.search(r"颈圈|頸圈|项圈|項圈|胸背|collar|harness",facts,re.I)
                and re.search(r"柱|铁环|鐵環|桩|樁|\b(post|pillar|stake|anchor|hitch)\b",facts,re.I)):
            side = ("right" if re.search(r"右柱|right (?:post|pillar)",facts,re.I) else
                    "left" if re.search(r"左柱|left (?:post|pillar)",facts,re.I) else "fixed")
            return {"name":name,"side":side,"taut":bool(re.search(r"绷直|绷紧|繃直|繃緊|taut|tightens",text,re.I))}
    return {}


def needs_slack(shot,fields):
    """A change of tension needs room to move. A shot already under tension is different."""
    opening=(shot.get("filmed_entry",{}).get("reveal_prompt") or shot.get("original_image_prompt")
             or fields.get("image_prompt") or shot["image_prompt"])
    action=(shot.get("original_motion_prompt") or fields.get("motion") or shot["motion_prompt"]).removeprefix(opening)
    if re.search(r"\b(?:no|without|zero) (?:any )?slack\b|没有余量|沒有餘量",opening,re.I):
        return False
    if re.search(r"\bslack\b|hangs? (?:loosely|in a (?:deep )?U)|松弛|鬆弛|松垂|鬆垂",opening,re.I):
        return True
    if (shot.get("relation")=="continue" or re.search(r"\b(?:taut|under tension|stretched tight)\b|绷[紧直]|繃[緊直]",opening,re.I)
            or re.search(r"(?:already|remains?|stays?|starts?|keeps?) (?:pulled )?taut|(?:始终|一直|保持|已经|已經|全程)[绷繃]",action,re.I)):
        return False
    return bool(re.search(r"绷[紧直]|繃[緊直]|tightens?|takes? up (?:the )?slack|"
                          r"(?:pull\w*|go\w*|becom\w*|grow\w*|draw\w*|snap\w*) (?:it |the chain )?taut",action,re.I))


def resolve(shot, assets, scene):
    """Read the original text even for saved cuts with empty held_props maps."""
    fields = scene.get("fields",{})
    image = shot["image_prompt"]
    action = shot["motion_prompt"].removeprefix(image)
    cast = list(dict.fromkeys(shot["incoming"]["cast"]+shot["outgoing"]["cast"]))
    actors = {k:assets[k]["name"] for k in cast if k in assets and assets[k].get("form")!="shadow"}
    props = {k:a for k,a in assets.items() if a["kind"]=="prop"}
    rules, worn = {}, {}
    tether = tether_rule(image+" "+action,assets,actors)
    for key, asset in props.items():
        name = asset["name"]
        def relevant(text):
            if len(props)==1:
                return text
            return " ".join(part for part in re.split("[，。；,.;]",text) if name.casefold() in part.casefold())
        start = shot["incoming"].get("held_props",{}).get(key,"")
        end = shot["outgoing"].get("held_props",{}).get(key,"")
        opening = relevant(image)
        beat = relevant(action)
        source = relevant(fields.get("image_prompt","")+" "+fields.get("motion",""))
        design = asset.get("description","").split(" Visible reference details")[0]
        if not actors and not (start or end):
            continue
        def owner(text):
            matches = [k for k,n in actors.items() if n.casefold() in text.casefold() or k in text]
            if len(matches)==1:
                return matches[0]
            return next(iter(actors)) if len(actors)==1 else ""
        # A tether lifting under tension is not a hand pickup by its wearer.
        handling_beat=re.sub(r"\b(?:head|ears?|tail|neck|body|gaze|posture)\s+(?:is\s+)?held\b","",beat,flags=re.I)
        if (tether and name==tether["name"] and not (start or end or grip(handling_beat))
                and not re.search(r"\bpicks? up\b|拿起|捡起|撿起|拾起|抓起",beat,re.I)):
            continue
        transition = "hold"
        if not (start or end) and worn_accessory(name," ".join((image,action,source,design))) and not transfer(beat):
            worn[key]={"name":name,"wearer":owner(design) or owner(opening) or owner(beat)}
            continue
        if transfer(beat):
            transition = "transfer"
        elif re.search(r"拿起|捡起|撿起|拾起|抓起|\b(?:picks? up|lifts? from)\b",beat,re.I):
            transition = "pickup"
        elif re.search(r"放下(?!手|双手|雙手)|松开(?!手)|鬆開(?!手)|扔掉|\b(?:drops?|releases?|sets? down|puts? down)\b",beat,re.I):
            transition = "release"
        elif start and end and start!=end:
            if grip(start) and grip(end) and owner(start)!=owner(end):
                transition = "transfer"
            elif bool(grip(start))!=bool(grip(end)):
                transition = "release" if grip(start) else "pickup"
            elif grip(start)!=grip(end):
                transition = "switch"
        # Prop descriptions may specify the hand even if the action uses an alias.
        # Do not infer a hold just because a hand and a tabletop prop coexist.
        handling = " ".join((beat,opening,source,design))
        handling = re.sub(r"\b(?:desk|table|shelf|counter|rack|tray|surface) holds?\b","",handling,flags=re.I)
        if not (start or end) and re.search(r"\b(?:empty[- ]handed|not holding|does not hold)\b|双手空空|不持|不拿",handling,re.I):
            continue
        if transition=="hold" and not (start or end or re.search(
                r"指[间間]|手[中里裡握持提执執拿]|(?:[执執握拿夹夾]|(?<![保维維支坚堅])持|提[起着著])[^。，, ]{1,5}|"
                r"\b(?:holding|held|holds?|carry|carries|carrying|grips?|gripping|grasps?|between .*?fingers|in (?:the |his |her )?(?:left|right) hand)\b",
                handling,re.I)):
            continue
        if start and end and not grip(start) and not grip(end) and transition=="hold":
            continue
        common = grip(handling) or ("hand" if re.search(r"提|握|拿|[执執]",handling) else None)
        if not common and not (grip(start) or grip(end)) and transition=="hold":
            continue
        first = grip(start) or common or "hand"
        last = grip(end) or (first if transition=="hold" else grip(beat) or "hand")
        holder = owner(start) or owner(opening) or owner(beat) or owner(design)
        recipient = owner(end) or (holder if transition!="transfer" else "")
        rules[key] = {"name":name,"mode":transition,"first":first,"last":last,
                      "holder":holder,"recipient":recipient}
        if (transition=="hold" and re.search(r"umbrella|parasol|伞|傘",name,re.I)
                and re.search(r"伞沿|傘沿|伞面|傘面|canopy|open umbrella|撑伞|撐傘",handling,re.I)
                and not re.search(r"收[起拢攏]?[伞傘]|开伞|開傘|closed|folded|opens? (?:the |an )?umbrella",handling,re.I)):
            rules[key]["canopy"] = True
    stop = bool(actors and stop_required(action))
    door = bool(re.search(r"门|門|\bdoor\b",image+action,re.I) and re.search(
        r"(?:门|門).{0,5}(?:推开|打开|開|开)|推[开開]?[门門]|(?:opens?|push(?:es|ing)?).{0,18}\bdoor\b|"
        r"\bpress(?:es|ing)?\b.{0,20}\bdoor\b.{0,18}\b(?:inwards?|open|outwards?)\b",action,re.I))
    if not rules and not stop and not door and not tether and not worn:
        return {}
    plan = {"props":rules,"actors":actors,"stop":stop,"door":door}
    if worn:
        plan["worn"]=worn
    if tether:
        if needs_slack(shot,fields):
            tether["opening_slack"]=True
        if shot.get("filmed_entry",{}).get("post_reveal") and shot.get("relation")=="continue":
            tether["reveal_by"]=19  # First full view at 0.75 seconds, counted from frame one at 24 fps.
        plan["tether"] = tether
    return plan


def bind_holds(shot, plan):
    """Fill only persistent holds. Preserve authored transfers and existing state."""
    for key,rule in plan.get("props",{}).items():
        if rule["mode"]!="hold" or not rule["holder"]:
            continue
        actor = plan["actors"][rule["holder"]]
        for edge in ("incoming","outgoing"):
            state = shot[edge]
            if rule["holder"] in state["cast"]:
                state.setdefault("held_props",{}).setdefault(key,actor+"'s "+rule["first"].replace("_"," "))


def direction(plan, temporal):
    parts = []
    for rule in plan.get("worn",{}).values():
        who=plan["actors"].get(rule["wearer"],"The wearer")
        parts.append(f"{who} wears {rule['name']} in its normal position. It stays on the same wearer during any adjustment.")
    if plan.get("tether"):
        tether = plan["tether"]
        parts.append(f"Frame the full length of {tether['name']} side-on. Show the fastener on the collar or harness, "
                     f"an uninterrupted span, and the far end secured to the {tether['side']} post. "
                     "Keep both attachment points separated and visible. Keep the post anchor stationary.")
        if tether.get("opening_slack"):
            parts.append("At rest the long tether hangs in a deep loose U below both ends. Give the animal "
                         "room to step. The collar sits comfortably, with no pull on the neck.")
        if temporal and tether["taut"]:
            parts.append("Keep the length constant. The animal steps forward, taking up the slack gradually "
                         "until the tether is just straight. It stops on its own feet without a jerk.")
    for rule in plan.get("props",{}).values():
        name, mode = rule["name"], rule["mode"]
        who = plan["actors"].get(rule["holder"],"The scripted holder")
        if mode=="pickup":
            parts.append(f"Begin with {name} resting on its support before pickup.")
        else:
            limb = ("one consistent hand" if rule["first"]=="hand"
                    else "the anatomical "+rule["first"].replace("_"," "))
            parts.append(f"From the opening frame {who} already supports {name} with {limb}. "
                         "Show the contact point and supporting limb clearly. Keep one connected object. "
                         "Use any written side even if the picture differs. "
                         "Frame slightly off axis if needed, respecting the requested viewpoint. Keep unused hands empty.")
            if rule.get("canopy"):
                parts.append("Open canopy overhead from frame one. Show the bent elbow, fingers wrapped around the handle "
                             "near shoulder height and an uninterrupted shaft from the grip to the canopy. "
                             "Keep the handle below the same fist. The canopy, shaft and handle move as one rigid unit.")
        if temporal:
            if mode=="hold":
                parts.append("Maintain that grip continuously. The object follows the hand with natural weight and inertia.")
            elif mode=="release":
                parts.append("Show the grip release before separation and a physically continuous path to the destination.")
            else:
                recipient = plan["actors"].get(rule["recipient"],"the recipient")
                parts.append(f"Show the {mode} through contact. End with {recipient} supporting {name} with "
                             f"the {rule['last'].replace('_',' ')}.")
    if temporal and plan.get("stop"):
        parts.append("Decelerate at the scripted mark. Plant both feet and hold the stopped position for the final half second.")
    if temporal and plan.get("door"):
        parts.append("The door moves on its hinge under the applied force. Reach the specified opening before the cut and hold it.")
        if plan.get("soft_exit"):
            parts.append("Finish the physical opening before the last half second. The foreground falls out of focus as the light becomes the visual link.")
    if plan.get("wall"):
        if temporal and plan.get("forming"):
            parts.append("Begin on the same bare wall. Shade spreads visibly from its anchored edge immediately. "
                         "Build the silhouette in place over the first third, then stretch its contour.")
        parts.append("Side light grazes the wall. The cast shadow is a reduction of light on the same material. "
                     "Keep surface grain, cracks and highlights traceable across the boundary. "
                     "A soft penumbra follows the uneven surface. Reflected fill light reveals detail inside the shadow. "
                     "The shadow stays on the wall and stops at the wall boundary. Empty air in front.")
        if plan.get("fixed"):
            parts.append("A broad connected base merges into existing shade at the edge of the frame. "
                         "Anchor it to the same mortar joints throughout. Only the scripted edge details deform.")
        if temporal and plan.get("white_end"):
            parts.append("Finish with a burst of white light washing out the wall through the last frame.")
    return " ".join(parts)


def repair(plan, response, temporal):
    """Turn the failed observations into a positive change to the next take."""
    changes = []
    for source in ("opening","physical"):
        report = response.get(source)
        if not isinstance(report,dict):
            continue
        wall = report.get("wall")
        if isinstance(wall,dict):
            if wall.get("light")!="cast_light" or wall.get("texture")!="continuous":
                changes.append("Raise reflected fill until the shaded surface is midtone. Show one continuous groove crossing the soft light boundary, with tiny relief highlights on both sides.")
            if plan.get("fixed") and (wall.get("base")!="connected" or wall.get("anchor") in ("sliding","flying")):
                changes.append("Reframe close enough for the broad base to extend beyond the frame. Pin its junction to one fixed surface landmark. Reduce motion to the outermost tips.")
        if isinstance(report.get("edge_motion"),dict) and report["edge_motion"].get("change")!="relit":
            changes.append("Sweep only the scripted edge across a single visible crack, progressively dimming that patch while leaving its geometry fixed.")
        if isinstance(report.get("door"),dict) and report["door"].get("gap")!="widened":
            changes.append("Begin hinge movement with the first push. Reach the written gap by mid-shot and sustain the light through the opening.")
        if isinstance(report.get("ending"),dict) and report["ending"].get("feet")!="planted":
            changes.append("Shorten the approach. Complete the last step by three quarters of the clip and settle weight on both feet.")
    if plan.get("props") or plan.get("tether") or plan.get("worn"):
        changes.append(direction(plan,temporal))
    return " ".join(dict.fromkeys(changes)) or str(response.get("correction") or direction(plan,temporal))


def survey(plan, count, temporal):
    """Ask about what is supported without giving the model the expected answer."""
    fields = {}
    targets = {k:v["name"] for k,v in plan["props"].items()}
    def obj(properties):
        return {"type":"object","additionalProperties":False,"required":list(properties),"properties":properties}
    def choice(*values):
        return {"type":"string","enum":list(values)}
    evidence = {"type":"string","minLength":1,"maxLength":140}
    if plan.get("tether"):
        sample = obj({"evidence":evidence,"near":choice("fastened","loose","hidden","unclear"),
                      "span":choice("continuous","gap","floating","hidden","unclear"),
                      "far":choice("left_post","right_post","fixed_post","other","free","offscreen","unclear")})
        fields["tether"] = obj({f"frame_{i+1}":sample for i in range(count)})
        if plan["tether"].get("opening_slack"):
            fields["opening_curve"]=choice("slack","straight","strained","unclear")
        if temporal:
            fields["anchor_motion"] = choice("fixed","slips","switches","unclear")
            fields["tension"] = choice("taut","slack","unclear")
    for key in targets:
        sample = obj({"evidence":evidence,
                      "support":choice("left_hand","right_hand","both_hands","left_arm","right_arm","both_arms",
                                       "resting","absent","unsupported","occluded","unclear"),
                      "holder":choice(*plan["actors"],"none","unclear")})
        observations = {f"frame_{i+1}":sample for i in range(count)}
        if temporal:
            observations["path"] = choice("continuous","pickup","release","transfer","switch","appeared","vanished",
                                          "floating","duplicated","unclear")
        fields[key] = obj(observations)
    if temporal and plan["stop"]:
        fields["ending"] = obj({"evidence":evidence,"feet":choice("planted","moving","unclear")})
    if temporal and plan.get("door"):
        fields["door"] = obj({"evidence":evidence,"gap":choice("widened","unchanged","closed","unclear"),
                              "foreground":choice("soft","sharp","unclear")})
    if plan.get("wall"):
        fields["wall"] = obj({"evidence":evidence,
                              "boundary_evidence":evidence,
                              "light":choice("cast_light","paint","cutout","black_fill","unclear"),
                              "surface":choice("flat_on_wall","solid","detached","missing","unclear"),
                              "texture":choice("continuous","opaque","unclear"),
                              "base":choice("connected","isolated","unclear")})
        if temporal:
            fields["wall"] = obj({**fields["wall"]["properties"],
                                  "anchor":choice("registered","sliding","flying","unclear"),
                                  "camera":choice("locked","moving","unclear"),
                                  "ending":choice("white_light","other","unclear")})
        if temporal and plan.get("deform"):
            fields["edge_motion"] = obj({"evidence":evidence,"change":choice("relit","static","moved_material","unclear")})
    question = (
        f"Examine only these {count} chronological images. Track these objects {targets}. Actor labels {plan['actors']}. "
        "For every image report what each hand is doing, tracing the object to actual load-bearing contact. "
        "Use anatomical left/right. In rear view the subject's left is screen left. Identify holder by actor ID. "
        "For any hand or arm support, identify its owner or mark unclear. Use none only for no holder. "
        "An object overhead or touching a silhouette does not prove grip. If hands hang free or hold other things "
        "and an object floats use unsupported. If missing use absent. Never invent an unseen grip. "
        "Use occluded only for a contact point temporarily hidden by something. Describe changes in support "
        "from visible evidence only. A new object with no source is appeared. "
        "For ending compare feet, stride and position relative to the ground across the final samples. "
        "A lifted foot or ongoing step means moving. Require a settled stance for planted. "
        "For a door compare the actual gap between its edges from first to last. Report final sharpness of foreground hand and wood. ")
    if not targets:
        question = f"Inspect these {count} images in order. "
        if temporal and plan["stop"]:
            question += "Compare feet and ground landmarks. Require a settled stance for planted. "
        if temporal and plan.get("door"):
            question += "Compare the actual door gap and report final foreground sharpness. "
    for key,rule in plan.get("worn",{}).items():
        actor = rule["wearer"]
        question += f" Inspect the wearable {rule['name']} ({key}). "
        if actor:
            question += (f" Track only {actor} ({plan['actors'].get(actor,'')}) "
                         f"by hair and outfit: {plan.get('appearance',{}).get(actor,{})}. "
                         "Other actors may already wear separate similar items. Their own items provide no "
                         "evidence of a handoff. If this person exits, judge through the last visible moment. "
                         "Cite the visible wearer, appearance and contact. Mark missing if the target lacks the item.")
        else:
            question += f" Identify the wearer in this cast: {plan['actors']}. "
        fields[key]=obj({"evidence":evidence,"wearer":choice(*plan["actors"],"none","unclear"),
                         "support":choice("worn","removed","transferred","missing","unclear")})
        question += (f" For {key} ({rule['name']}) identify the wearer and trace support on the body. "
                     "A brief adjustment is still worn. Judge only while the wearer is in view. "
                     "Look for a real removal or change of wearer. Cite visual evidence.")
    if plan.get("wall"):
        question = (f"Study these {count} candidate images in order. " + (question if targets or plan.get("worn") or plan.get("door") or plan.get("stop") else "") +
        "For wall imagery track the dark shape against fixed cracks or stains. Inspect texture inside it and where its base meets "
        "the wall. Cite one landmark. A flat pattern of light or pigment on a wall is flat_on_wall. Only a three-dimensional "
        "object with its own volume is solid. A shape separated from the wall is detached. "
        "Connected means a broad shadow base merging into surrounding shade or extending out of frame. "
        "An isolated head or sticker is isolated even if dark. Continuous texture requires actual masonry details "
        "visible through the shadow. "
        "In boundary_evidence trace a specific feature from light into shade. What changes across the edge? "
        "Surface texture alone also occurs on paint. Look for reduced direct light, retained bounce light and a penumbra "
        "following relief (cast_light). Pigment stains or brush outlines indicate paint. Distinguish pasted cutouts and "
        "uniform black fill. Darkness alone is inconclusive. Use unclear without positive lighting evidence.")
        if temporal:
            question += (" Cite the most displaced frame. Use flying for an independently drifting head, sliding for "
                         "whole-shape translation. Local edge deformation with fixed base is registered. Judge before any final flash. "
                         "If asked about edge motion identify a fixed feature that becomes shaded or lit as the contour "
                         "changes before the flash. Global fading is static.")
    if plan.get("tether"):
        question = (question if targets or plan.get("worn") or plan.get("door") or plan.get("wall") or plan.get("stop") else "")
        question += (" Trace the chain or leash in each candidate separately. Name the visible fastener at the animal, "
                     "follow every link across the gap and locate the final link and its support. Give both screen positions. "
                     "A hanging span fastened at both ends is supported, even above ground. Floating means detached. "
                     "A line crossing a post or trailing offscreen is not attached. Use offscreen if it leaves the frame. "
                     "Only report a post if you see the junction. Use left_post or right_post for a clearly sided anchor. "
                     "Report whether the same anchor stays fixed and whether the span pulls taut during the action. ")
        if plan["tether"].get("opening_slack"):
            question+=("In frame one locate the lowest link relative to BOTH ends. Slack means a clear hanging "
                       "curve with room to step. A straight diagonal is straight. A collar digging in or a neck "
                       "pulled toward the anchor is strained. Describe the shape in frame_1 evidence. "
                       "Judge opening_curve independently of later movement.")
    return question, obj(fields)


def recheck_tether(engine,job,images,plan,report):
    """Reassess the tether alone. A freely hanging span is supported at its ends."""
    if not plan.get("tether") or len(images)!=1:
        return None
    from . import frame_review
    enum=lambda *v: {"type":"string","enum":[*v,"unclear"]}
    text={"type":"string","minLength":8,"maxLength":210}
    # Collect the observations before any free text can exhaust the response budget.
    fields=frame_review.obj(dict(near=enum("fastened","loose","hidden"),
        far=enum("left_post","right_post","fixed_post","other","free","offscreen"),
        span=enum("continuous","gap","floating","hidden"),curve=enum("slack","straight","strained"),
        collar_detail=text,post_detail=text,span_detail=text,curve_detail=text))
    question=("Inspect only the animal tether in this opening still. Trace from collar fastener to post. "
              "Choose fastened if a link visibly joins the collar ring, left_post or right_post by which side "
              "of the image the fastening is on, continuous for an unbroken series of links between both. "
              "Name the visible link and contact at each end and identify the side of the post. "
              "Loose means unfastened at the collar, not slack. A hanging chain secured at both ends is "
              "supported even above ground. Floating means a detached section with no physical support. "
              "Trace any apparent intersection with a leg. Visible links passing in FRONT of fur are ordinary "
              "occlusion. A visible break is a gap. Describe the low point relative to both endpoints. "
              "Slack requires a clear hanging curve with room to step. A straight diagonal is straight. "
              "Use strained for a pulled neck. Use unclear for any unverified feature.")
    obs=engine.survey_opening(job,question,fields,images)
    sample={k:obs.get(k,"unclear") for k in ("near","span","far")}
    curve=obs.get("curve","unclear")
    details=[]
    for key,field in (("near","collar"),("far","post"),("span","span"),("curve","curve")):
        detail=str(obs.get(field+"_detail") or "").strip()
        if len(detail)>=8 and len(detail.split())>=2:
            details.append(detail)
        elif key=="curve":
            curve="unclear"
        else:
            sample[key]="unclear"
    sample["evidence"]=" ".join(details)
    # An inconclusive answer about a different endpoint does not erase a
    # documented contact. Never replace a new gap, loose link or hidden end.
    prior=(report.get("tether") or {}).get("frame_1") or {}
    if isinstance(prior,dict) and len(str(prior.get("evidence") or "").strip())>=8:
        retained=[k for k,valid in (("near",{"fastened"}),("far",{"left_post","right_post","fixed_post"}))
                  if sample[k]=="unclear" and prior.get(k) in valid]
        if retained:
            sample.update({k:prior[k] for k in retained})
            sample["evidence"]+=" Prior observation ("+", ".join(retained)+"): "+prior["evidence"]
    # A hanging span and a detached span have different physical evidence.
    # Ask for geometry without showing either earlier verdict or the script.
    attached=sample["near"]=="fastened" and sample["far"] in {"left_post","right_post","fixed_post"}
    if attached and (sample["span"] in ("unclear","floating") or
                     (plan["tether"].get("opening_slack") and curve=="unclear")):
        trace=engine.survey_opening(job,
            "Study this single image. Starting at the collar, follow each link to the post ring. "
            "Is there one continuous path, a visible break, or a hidden segment? A suspended U can be connected. "
            "Compare the lowest point with both attachment heights. Use below_both for a clearly sagging arc, "
            "direct for a straight line. Does the collar visibly pull on the neck? "
            "Describe the path, its lowest point and any break in one short sentence. Do not infer hidden links.",
            frame_review.obj(dict(path=enum("connected","broken","hidden"),low=enum("below_both","direct"),
                                  neck=enum("relaxed","pulled"),observation=text)),images)
        proof=str(trace.get("observation") or "").strip()
        if len(proof.split())>=4:
            sample["evidence"]=(proof+" "+sample["evidence"]).strip()
            if trace.get("path")=="broken":
                sample["span"]="gap"
            elif trace.get("path")=="connected" and sample["span"] in ("unclear","floating"):
                sample["span"]="continuous"
            if curve=="unclear":
                if trace.get("neck")=="pulled":
                    curve="strained"
                elif trace.get("low")=="direct":
                    curve="straight"
                elif trace.get("low")=="below_both" and trace.get("neck")=="relaxed":
                    curve="slack"
    return {**report,"tether":{**(report.get("tether") or {}),"frame_1":sample},"opening_curve":curve}


def verify(plan, report, count, temporal):
    """An unproven contact, transition or final stop cannot receive a pass."""
    failures, unknown, notes = [], [], []
    report = report if isinstance(report,dict) else {}
    def detail(value):
        return isinstance(value,str) and value.strip().lower() not in {"","none","pass","n/a","unclear"}
    for key,rule in plan.get("worn",{}).items():
        info=report.get(key) or {}
        if (not isinstance(info,dict) or not detail(info.get("evidence"))
                or info.get("support") in (None,"unclear") or info.get("wearer") in (None,"unclear")):
            unknown.append("Unverified wearer of "+rule["name"])
        elif (info["support"]!="worn" or info["wearer"] not in plan["actors"]
              or (rule["wearer"] and info["wearer"]!=rule["wearer"])):
            failures.append(rule["name"]+" "+info["evidence"])
        else:
            notes.append(rule["name"]+" "+info["evidence"])
    if plan.get("tether"):
        item = report.get("tether")
        rule = plan["tether"]
        if rule.get("opening_slack"):
            curve=report.get("opening_curve")
            if curve in ("straight","strained"):
                failures.append("Opening tether is "+curve+" before the animal moves.")
            elif curve!="slack":
                unknown.append("Unverified opening tether slack.")
        for i in range(count):
            frame = item.get(f"frame_{i+1}") if isinstance(item,dict) else None
            if not isinstance(frame,dict) or not detail(frame.get("evidence")):
                unknown.append(f"Frame {i+1} lacks tether evidence.")
                continue
            notes.append(frame["evidence"])
            for k,expected in (("near",{"fastened"}),("span",{"continuous"}),
                               ("far",{rule["side"]+"_post"} if rule["side"]!="fixed" else {"fixed_post","left_post","right_post"})):
                if frame.get(k) in (None,"unclear","hidden"):
                    unknown.append(f"Frame {i+1} cannot verify tether {k}.")
                elif frame[k] not in expected:
                    failures.append(f"Frame {i+1} tether {k} was {frame[k]}. "+frame["evidence"])
        if temporal:
            for key,expected in (("anchor_motion","fixed"),("tension","taut")):
                if key=="tension" and not rule["taut"]:
                    continue
                if report.get(key) in (None,"unclear"):
                    unknown.append("Cannot verify "+key)
                elif report[key]!=expected:
                    failures.append(f"Tether {key} was {report[key]}.")
    for key, rule in plan["props"].items():
        item = report.get(key)
        name, mode = rule["name"], rule["mode"]
        if not isinstance(item,dict) or count<1:
            unknown.append(f"{name} missing support observations")
            continue
        if temporal:
            path = item.get("path")
            if path in ("appeared","vanished","floating","duplicated"):
                failures.append(f"{name} {path}")
            elif path in ("continuous","pickup","release","transfer","switch"):
                if path!=("continuous" if mode=="hold" else mode):
                    failures.append(f"{name} unexpected {path} for {mode}")
            else:
                unknown.append(f"{name} trajectory unproven")
        previous_contact = None
        for i in range(count):
            sample = item.get(f"frame_{i+1}")
            label = f"{name} frame {i+1}"
            if not isinstance(sample,dict) or not detail(sample.get("evidence")):
                unknown.append(f"{label} missing physical evidence")
                continue
            support, holder = sample.get("support"),sample.get("holder")
            note = f"{label} {support} ({holder}) {sample['evidence'][:140]}"
            notes.append(note)
            if support in ("unsupported","absent"):
                failures.append(note)
                continue
            if support=="occluded" and 0<i<count-1 and item.get("path")=="continuous":
                continue
            if support not in ("left_hand","right_hand","both_hands","left_arm","right_arm","both_arms","resting"):
                unknown.append(note)
                continue
            final = temporal and i==count-1
            if (mode=="pickup" and i==0) or (mode=="release" and final):
                if support!="resting" or holder!="none":
                    failures.append(note)
                continue
            if mode!="hold" and 0<i<count-1:
                continue
            expected = rule["last" if final else "first"]
            who = rule["recipient" if final else "holder"]
            if support=="resting" or (support!=expected and not (
                    expected=="hand" and support in ("left_hand","right_hand","both_hands"))):
                failures.append(note)
            elif not isinstance(holder,str) or holder not in plan["actors"]:
                unknown.append(note)
            elif who and who!=holder:
                failures.append(note)
            elif mode=="hold":
                # Two hands may briefly share the load. A later single hand
                # must still be the original one unless a switch was scripted.
                if support=="both_hands" and expected=="hand":
                    if previous_contact and previous_contact[0]!=holder:
                        failures.append("Unexpected change of holder. "+note)
                    continue
                if previous_contact and previous_contact!=(holder,support):
                    failures.append("Unscripted change of grip. "+note)
                previous_contact = (holder,support)
    if temporal and plan["stop"]:
        ending = report.get("ending")
        if not isinstance(ending,dict) or not detail(ending.get("evidence")) or ending.get("feet") not in ("planted","moving"):
            unknown.append("Unproven final stop")
        elif ending["feet"]=="moving":
            failures.append("Still moving at the scripted stop. "+ending["evidence"])
        else:
            notes.append("Stop. "+ending["evidence"])
    if temporal and plan.get("door"):
        door = report.get("door")
        if not isinstance(door,dict) or not detail(door.get("evidence")):
            unknown.append("Missing door evidence")
        else:
            for key,expected in [("gap","widened"),("foreground","soft")]:
                if key=="foreground" and not plan.get("soft_exit"):
                    continue
                if door.get(key) in (None,"unclear"):
                    unknown.append(f"Door {key} unclear")
                elif door[key]!=expected:
                    failures.append(f"Door {key} was {door[key]}. "+door["evidence"])
            notes.append(door["evidence"])
    if plan.get("wall"):
        wall = report.get("wall")
        if not isinstance(wall,dict) or not detail(wall.get("evidence")):
            unknown.append("Missing wall attachment evidence")
        else:
            expected = {"surface":"flat_on_wall","texture":"continuous","light":"cast_light"}
            if not detail(wall.get("boundary_evidence")):
                unknown.append("Missing evidence of light falloff across the shadow boundary")
            else:
                notes.append(wall["boundary_evidence"])
            if temporal and plan.get("deform"):
                edge = report.get("edge_motion")
                if not isinstance(edge,dict) or not detail(edge.get("evidence")) or edge.get("change") in (None,"unclear"):
                    unknown.append("Unverified change of illumination under moving contour")
                elif edge["change"]!="relit":
                    failures.append("Shadow edge was "+str(edge["change"])+". "+edge["evidence"])
                else:
                    notes.append(edge["evidence"])
            if plan.get("fixed"):
                expected["base"] = "connected"
            if temporal and plan.get("fixed"):
                expected.update(anchor="registered",camera="locked")
            if temporal and plan.get("white_end"):
                expected["ending"] = "white_light"
            for k,value in expected.items():
                if wall.get(k) in (None,"unclear"):
                    unknown.append(f"Unverified projection {k}")
                elif wall[k]!=value:
                    failures.append(f"Projection {k} was {wall[k]}. "+wall["evidence"])
            if temporal and wall.get("anchor")=="flying" and not plan.get("fixed"):
                failures.append("Projection moved off the wall. "+wall["evidence"])
            notes.append(wall["evidence"])
    if failures:
        return "fail", " | ".join(failures+unknown)
    if unknown or not notes:
        return "uncertain", " | ".join(unknown) or "Missing physical evidence"
    return "pass", " | ".join(notes)
