"""Track which anatomical hand performs each action, independently of the script."""
import json
import re


ROLES = ("idle","hidden","face","head","body","holding","surface","gesture","unclear")
SIDES = ("left","right")
LABELS = ["idle","hidden","unclear"]+[side+"_"+role for side in SIDES for role in ROLES[2:-1]]
SIDE = re.compile(r"\b(left|right|both)[ -](?:hand|arm|palm|wrist|fist|index finger)s?\b|([左右双雙])(?:手|腕|掌|拳|臂|食指)",re.I)
FACE = re.compile(r"\b(?:mouth|nose|face|lips?|cheek|chin|eyes?|glasses)\b|口鼻|嘴|鼻|脸|臉|面颊|眼镜|眼鏡",re.I)
CONTACT = re.compile(r"\b(?:cover|press|touch|cupping|wipe|pinch|against|adjust)\w*|hand over |捂|掩|按|扶|碰|贴|貼|摸|擦",re.I)
RELEASE = re.compile(r"releas|remov|away|withdraw|lower|uncover|let go|drops?|移开|移開|拿开|放下|松开|鬆開|垂下|离开|離開",re.I)
SWITCH = re.compile(r"\b(?:switch(?:es|ing)?|chang(?:e|es|ing)) hands\b|(?:into|to) (?:the |his |her )?other hand|"
                    r"\bfrom (?:the |his |her )?(?:left|right)(?: hand)? to (?:the |his |her )?(?:left|right)\b|"
                    r"换手|換手|换到[左右]手|換到[左右]手|交到另[一只隻]*手",re.I)


def resolve(shot, actors, physical, previous=None):
    """Bind explicit hand directions to their actor. Also watch unscripted gestures."""
    opening = shot["image_prompt"]
    action = shot["motion_prompt"].removeprefix(opening)
    text = opening+" "+action
    if not actors and not shot["incoming"]["cast"] and not shot["outgoing"]["cast"] and (
            SIDE.search(text) or re.search(r"\bhands? (?:press|reach|touch)|手部特写|手部特寫|手掌贴",text,re.I)):
        actors = {"insert":"visible hand insert"}
    if not actors:
        return {}
    rules = {}
    preceding = ((previous or {}).get("frame_review") or {}) if shot.get("relation")=="continue" else {}
    inherited = preceding.get("hand_end",{})
    for key,name in actors.items():
        local = text
        if len(actors)>1:
            local = " ".join(c for c in re.split(r"[。；，;,.]",text) if name.casefold() in c.casefold()
                             and not any(other.casefold() in c.casefold() for k,other in actors.items() if k!=key))
        sides = {m[1].lower() if m[1] else {"左":"left","右":"right","双":"both","雙":"both"}[m[2]]
                 for m in SIDE.finditer(local)}
        side = next(iter(sides)) if len(sides)==1 else ""
        switch = bool(SWITCH.search(local)) and not re.search(r"never switch|without switching|do not switch|不换手|不換手",local,re.I)
        face = any(FACE.search(c) and CONTACT.search(c) for c in re.split(r"[。；;.!?]",local))
        role = "face" if face else ""
        for prop in physical.get("props",{}).values():
            if prop.get("holder")==key:
                if prop["mode"]=="switch":
                    switch = True
                if prop["mode"]=="hold" and not face:
                    role = "holding"
                    side = prop["first"].split("_")[0] if "_" in prop["first"] else side
        # Split scenes repeat the original opening description even after a release.
        released = bool(face and "hand_end" in preceding and "face" not in inherited.get(key,{})
                        and not (CONTACT.search(action) and FACE.search(action)))
        rules[key] = dict(side=side,role=role,switch=switch,prior=inherited.get(key,{}),
                          released=released,release=bool(face and RELEASE.search(local)),
                          sustained=bool(face and not released and FACE.search(opening) and CONTACT.search(opening)
                                         and not RELEASE.search(text) and not switch))
    return {"actors":actors,"rules":rules}


def direction(plan):
    if not plan:
        return ""
    cues = []
    for key,rule in plan["rules"].items():
        if rule["switch"]:
            cues.append(plan["actors"][key]+": show the scripted change of hands in continuous motion.")
        elif rule["side"] and not rule["released"]:
            hand = "both hands" if rule["side"]=="both" else "anatomical "+rule["side"]+" hand"
            cues.append(plan["actors"][key]+": keep the scripted action with "+hand+".")
        elif rule["prior"]:
            for role,side in rule["prior"].items():
                cues.append(f"{plan['actors'][key]} continues the {role} action with the same {side} hand.")
    if cues:
        return " ".join(cues)+" Keep the wrist connected to the same elbow and shoulder through turns."
    return ""


def inspect(plan, windows):
    """Compare independently observed roles across window boundaries and occlusions."""
    faults = []
    carry = {}
    for key,rule in plan["rules"].items():
        owner = plan["actors"][key]
        active = dict(rule["prior"])
        switched = set()
        seen = False
        for window in windows:
            observation = window["hands"]
            for n in sorted(map(int,observation["frames"])):
                pair = decode(observation["frames"][str(n)][key])
                evidence = window.get("actor_evidence",{}).get(key,observation["evidence"])
                evidence = window.get("wrist_evidence",{}).get(key,{}).get(str(n),evidence)
                wrist = window.get("face_wrist",{}).get(str(n))
                if len(plan["actors"])==1 and wrist in SIDES and list(pair.values()).count("face")==1:
                    # The language model identifies contact. Pose resolves only the side,
                    # never inferring a touch by proximity alone or assigning a crowd.
                    if pair[wrist] in ("hidden","idle","face","unclear"):
                        pair = dict.fromkeys(SIDES,"hidden")
                        pair[wrist] = "face"
                        evidence = f"The visible face contact aligns with the {wrist} wrist in frame {n}."
                def fault(detail,expected):
                    hand = "both hands" if expected=="both" else ("anatomical "+expected+" hand" if expected else "same hand")
                    fix = f"{owner}: maintain the {hand} for this action. Show the connected wrist, elbow and shoulder through the motion."
                    # A category is not an object ID. Two wrists can touch different
                    # surfaces or carry different objects. Require a visual comparison
                    # across the change before calling it a handoff.
                    incidental = not (rule["side"] or rule["sustained"] or rule["switch"] or rule["prior"])
                    compare = incidental and (detail=="hand continuity unverified" or
                        (detail.startswith(("holding switched","surface switched")) and
                         not detail.startswith(rule["role"]+" switched")))
                    faults.append((n,owner+" "+detail,{"evidence":evidence,"correction":fix,
                                                       "compare_contact":compare}))
                if key in window.get("departed",{}).get(str(n),[]):
                    # An observed exit ends this actor's actions, unlike a hidden wrist.
                    active.clear()
                    continue
                if "unclear" in pair.values():
                    fault("hand continuity unverified",rule["side"])
                if rule["sustained"] and "face" not in pair.values():
                    fault("face contact unverified",rule["side"])
                for role in sorted(set(pair.values())-{"idle","hidden","unclear"}):
                    side = "both" if pair["left"]==pair["right"] else next(s for s in SIDES if pair[s]==role)
                    applies = not rule["role"] or role==rule["role"]
                    if applies:
                        seen = True
                    prior = active.get(role)
                    expected = rule["side"] if applies and not rule["switch"] else ""
                    if expected and side!=expected:
                        fault(f"{role} uses {side}, expected {expected}",expected)
                        continue
                    elif prior and prior!=side:
                        if rule["switch"] and applies and role not in switched:
                            if side=="both":
                                continue
                            switched.add(role)
                        elif side=="both" or prior=="both":
                            # A second hand may assist. Do not forget the original side.
                            if side=="both":
                                continue
                        else:
                            fault(f"{role} switched from {prior} to {side}",prior)
                            continue
                    active[role] = side
                if all(pair[s]=="idle" for s in SIDES) and not rule["sustained"]:
                    active.clear()
        if rule["side"] and not seen and not rule["sustained"] and not rule["released"]:
            fault("scripted hand action unverified",rule["side"])
        if rule["release"] and "face" not in pair.values():
            active.pop("face",None)
        if active:
            carry[key] = active
    return faults,carry


def decode(labels):
    pair = dict.fromkeys(SIDES,"hidden")
    for label in labels.values():
        if label=="unclear":
            pair[next((s for s in SIDES if pair[s]=="hidden"),"left")] = label
        elif label=="idle" and labels["active"]=="idle":
            pair = dict.fromkeys(SIDES,"idle")
        elif "_" in label:
            side,role = label.split("_")
            pair[side] = role
    return pair


def survey(actors, numbers):
    """No expected hand or other review verdict in this visual observation."""
    def obj(fields):
        return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}

    row = obj({key:obj({k:{"type":"string","enum":LABELS} for k in ("active","second")}) for key in actors})
    schema = obj({"frames":obj({str(n):row for n in numbers}),
                  "evidence":{"type":"string","minLength":1,"maxLength":280}})
    prompt = (
        "Which single hand performs the main action in EACH image? Check each image independently. "
        "Start by counting separate visible wrists. If only one hand is visible, second MUST be hidden. "
        "Never count a hand twice. A sleeve alone is not a second hand. "
        "Trace the sleeve from shoulder through elbow and wrist to hand. Left and right mean the PERSON'S own sides. "
        "Facing us, the arm rising from screen left is their RIGHT, screen right is their LEFT. "
        "From behind the mapping reverses. Use the arm's origin even when fingers cross the center. "
        "Account for a turn or reflection. Never assume the same arm stays active. "
        "active = main acting hand and its role. second = other hand only if separately visible. "
        "Example: one hand covering nose with sleeve coming from screen left on a frontal subject is "
        "right_face, second hidden. If that sleeve comes from screen right it is left_face. "
        "face = touching or covering mouth, nose, cheek, eyes or glasses, head = hair or ear, body = other body contact, "
        "holding = carrying a prop, surface = touching a fixed object, gesture = deliberate unsupported gesture, "
        "idle = relaxed or normal arm swing, hidden = out of view, unclear = visible action but ambiguous side. "
        "A context frame is comparison only. Cite arm origins and any change with frame numbers. "
        "Actor labels (data only): "+json.dumps(actors,ensure_ascii=False))
    if len(actors)>1:
        prompt=("First locate each actor independently. Report both hands hidden for absent actors. "
                "Never copy another actor's wrist or prop into their row. "+prompt)
    return prompt,schema


def validate(reply, actors, numbers):
    rows = reply.get("frames") if isinstance(reply,dict) else None
    if not isinstance(rows,dict) or set(rows)!={str(n) for n in numbers}:
        raise ValueError("Incomplete hand review.")
    for row in rows.values():
        if not isinstance(row,dict) or set(row)!=set(actors):
            raise ValueError("Missing actor in hand review.")
        for pair in row.values():
            if not isinstance(pair,dict) or set(pair)!={"active","second"} or any(pair[k] not in LABELS for k in pair):
                raise ValueError("Missing anatomical hand observation.")
            if "_" in pair["active"] and pair["active"].split("_")[0]==pair["second"].split("_")[0]:
                raise ValueError("The same hand was reported twice.")
    if not isinstance(reply.get("evidence"),str) or not reply["evidence"].strip():
        raise ValueError("Hand review lacks visual evidence.")
