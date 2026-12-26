"""Evidence required for a director verdict, independent of the renderer's prompt."""
import re

from . import shot_conditioning


SPECIAL_ANGLE_PATTERN = re.compile(
    r"\b(?:bird'?s[- ]?eye|worm'?s[- ]?eye|top[- ]?down|overhead(?: shot| view| angle)?|"
    r"extreme (?:high|low)[- ]?angle|(?:steep|dramatic) (?:high|low)[- ]?angle|"
    r"fisheye|ultra[- ]?wide|forced perspective|extreme foreshortening|looking straight (?:down|up))\b|"
    r"顶拍|頂拍|极[高低]角度|極[高低]角度|大俯拍|大仰拍|鱼眼|魚眼|超广角|超廣角|极端透视|極端透視",
    re.I,
)


def special_angle(shot):
    """Return the scripted special-angle cue if extreme perspective foreshortening is intentional."""
    plan = shot.get("scene_plan") or {}
    text = " ".join(str(v or "") for v in (
        shot.get("image_prompt", ""),
        shot.get("motion_prompt", ""),
        plan.get("camera", ""),
    ))
    match = SPECIAL_ANGLE_PATTERN.search(text)
    return match.group(0) if match else ""


def animal_profiles(shot, assets):
    """Extract locked species, coat color, markings and build facts for visible animals/creatures."""
    profiles = {}
    people = set(shot_conditioning.required_people(shot, assets))
    for key in shot_conditioning.visible_characters(shot, assets):
        if key in people:
            continue
        asset = assets[key]
        spec = asset.get("design_spec") or {}
        description = asset.get("description", "").split(" Visible reference details (written direction takes priority):")[0]
        profiles[key] = {
            "name": asset["name"],
            "species": str(spec.get("species") or "").strip()[:160],
            "coat_and_markings": str(spec.get("hair") or "").strip()[:300],
            "face": str(spec.get("face") or "").strip()[:240],
            "body": str(spec.get("body") or "").strip()[:240],
            "accessories": str(spec.get("outfit") or "").strip()[:240],
            "description": description[:450],
        }
    return profiles


def human_references(shot, assets, people, references):
    """The reviewer's evidence is independent of the renderer's reference limit."""
    result = list(references)
    faces = []
    for key in people:
        asset = assets[key]
        pictures = asset["images"]
        source = shot_conditioning.performer_view(shot,key,asset)
        if source:
            for ref in (source, pictures[0] if pictures else None):
                if ref and ref not in result:
                    result.append(ref)
        found_face = False
        for roles in (("identity_photo", "face_closeup"),
                      ("full_body_back", "full_body_three_quarter", "full_body_front") if shot_conditioning.rear_view(shot)
                      else ("full_body_front", "full_body_three_quarter", "full_body_profile", "full_body_back")):
            ref = next((r for role in roles for r in pictures if r.get("role")==role), None)
            if ref:
                if ref not in result:
                    result.append(ref)
                if ref.get("role") in ("identity_photo","face_closeup"):
                    faces.append(asset["name"])
                    found_face = True
        if not found_face and pictures and not shot_conditioning.rear_view(shot):
            # Even if a character only has a front/three-quarter/main reference, still verify face identity.
            fallback = next((r for r in pictures if r.get("role") not in ("full_body_back", "silhouette_profile")), None)
            if fallback:
                if fallback not in result:
                    result.append(fallback)
                faces.append(asset["name"])
    return result, faces


def hidden_face(shot):
    return shot_conditioning.rear_view(shot) or bool(re.search(
        r"hands? only|hand close.?up|face (?:hidden|out of frame)|no visible face|手部特[写寫]|"
        r"只有[^。，]{0,10}(?:手|腕)|看不到[脸臉]|[脸臉](?:始终沉黑|藏|在画外|在畫外)",
        shot["image_prompt"]+" "+shot["motion_prompt"], re.I))


def prop_context(state,index,assets):
    """Use the last view of a recurring prop in use as a scale reference for an empty insert."""
    shot=state["shots"][index]
    if not shot_conditioning.empty_cast(shot):
        return {}
    result={}
    for key in shot.get("asset_ids",[]):
        asset=assets.get(key,{})
        if asset.get("kind")!="prop":
            continue
        for earlier in reversed(state["shots"][:index]):
            if key not in earlier.get("asset_ids",[]) or not earlier.get("incoming",{}).get("cast"):
                continue
            take=state["takes"].get(earlier["id"],{})
            guide=take.get("image") if take.get("image_pass") else None
            if guide:
                result[key]=guide
                break
        if key not in result and key in state.get("prop_scale_guides",{}):
            result[key]=state["prop_scale_guides"][key]
    return result


def reaction_order(shot):
    if shot.get("reaction_order"):
        return shot["reaction_order"]
    action=shot.get("original_motion_prompt") or shot.get("motion_prompt","")
    if re.search(r"follows? (?:his|her|their) gaze|only then|after (?:seeing|noticing|hearing)|"
                 r"[顺順]着[他她]的目光|[看听聞闻聽][到见見].{0,20}(?:才|随后|隨後)",action,re.I):
        return "Follow the order in the authored action."
    return ""


def instructions(spec, temporal):
    rules = {}
    if spec.get("prop_scale"):
        rules["prop_scale"]=("Compare the same prop in use with the candidate. Cite a nearby physical scale cue "
            "in each view, accounting for lens, depth and crop. Check dimensions and construction, including "
            "link gauge against collar hardware, paving or bricks. Allow a closer view and scripted changes of "
            "state. Trace any required end fitting into the last link. Check that the end is in frame and "
            "attached when directed. Reject an implausibly enlarged substitute or a closed coil hiding a required loose end. "
            "Do not import the earlier cast. If scale cannot be established, report uncertain.")
    if spec.get("rain_carry"):
        rules["weather_continuity"]=("Locate visible falling rain, splashes or runoff beyond any shelter. Check "
            "the required intensity against the previous view. Wet tiles or blue grading alone cannot establish "
            "ongoing heavy rain. Allow dry people under cover and respect the crop. Cite visible evidence.")
    if temporal and spec.get("reaction_order"):
        rules["reaction_order"]=("Identify the initiating cue and subsequent reaction in separate numbered samples. "
            "Reject an already completed reaction in the opening or simultaneous action when a delayed response "
            "is required. If the order is not visible report uncertain. "+spec["reaction_order"])
    if spec.get("performers"):
        rules["performer_match"] = (
            "Compare the role to the linked body reference by visible proportions, hair shape and "
            "silhouette through motion. Check wardrobe against the role reference separately. "
            "For resemblance only, name specific matching or conflicting visible cues in the linked reference, "
            "including any comparable head and jaw contour, hair gathering, loose strands, neck and shoulder line. "
            "Generic labels like slender or long hair alone are insufficient. Never require the other person's face or exact identity. "
            "Respect the exact visibility policy and crop. Do not require hidden features, source clothing or accessories. "
            "Fail a clear substitution. Cite the visible matching or conflicting traits.")
    if temporal and spec.get("single_take"):
        flow = spec["single_take"]
        rules["momentum"] = (
            "This is part of one uninterrupted take. Track the same landmarks, actor and screen direction at the start, "
            "middle AND end. Cite their changing positions and sizes. Fail a second establishing pose, unexplained pause, "
            "late zoom, speed reset or reversal. Honor scripted stops or changes only. "+flow["cue"])
    if spec.get("screen_layout"):
        rules["screen_layout"] = ("Locate each required person and object in the opening. Screen sides are the viewer's. "
                                  "Use torso center, not gaze direction, a hand or a held prop, to place a person. "
                                  "Check for a duplicated subject or object separately. Fail a reversed placement. "
                                  "Follow the current composition: "+spec["screen_layout"])
    if temporal and spec.get("compare_frames"):
        compare = spec["compare_frames"]
        questions = {
            "physical_contact":"Trace the same object and load-bearing wrist before and after every marked frame. Cite the actor, object, primary grip and any assisting hand. Fail disappearance, unsupported contact, wrong scripted hand or a real switch. Occluded or inconsistent evidence is uncertain.",
            "identity_drift":"Compare visible identity to the Bible through the shot. For concealed faces judge only silhouette, costume and hair. Edge light changes alone are normal.",
            "lighting":"Trace the source, direction and spill against fixed landmarks. Check flicker and light attached to a moving body or prop. Allow intentional effects only at the scripted source and time.",
            "freeze":"Check actual progression over the shot. A short hold or locked camera is legitimate. Fail a stalled required action.",
            "unclear":"Verify required details across the shot. A scripted absence, stillness or occlusion is legitimate. Missing required evidence is uncertain.",
            "hand_continuity":"Compare wrists immediately before and at each marked contact. Trace the same actor and object. Identify who remains in view. Never attribute another person's hands to an actor who has left the frame. Distinct resting contacts or intentionally hidden idle hands are fine. Fail an unmotivated switch. Unresolved required contact is uncertain."}
        for key,n in compare["issues"].items():
            frames = compare["contacts"] if key in ("hand_continuity","physical_contact") else [n]
            positions = [compare["source"].index(f)+1 for f in frames]
            rules["confirm_"+key] = (f"Inspect candidate sample(s) {positions} in context. "+questions[key]+
                                    " Cite visible evidence. Pass only if consistent.")
    if temporal and spec.get("camera_approach"):
        rules["camera_progress"] = "Track a landmark across early, middle and late samples. Require gradual enlargement before the cut."
    if spec.get("edit_entry"):
        rules["edit_entry"] = ("Judge the first candidate only. Identify foreground and background evidence of the "
                               "intended starting position or inherited action. Reject skipped approach or reset. "+spec["edit_entry"])
        if spec.get("arrival_entry"):
            rules["edit_entry"] += (" Locate the exterior wall termination or threshold and the open space before it. "
                                    "If parallel walls already surround the camera, fail. A lamp or a view down a path alone cannot prove arrival.")
    if temporal and spec.get("edit_exit"):
        rules["edit_exit"] = ("Compare early, middle and last candidate. Cite visible progress and the completed result "
                              "needed for the next shot. A push without an opening, a static view instead of a scripted "
                              "approach, or a sudden final jump fails. Script takes precedence. "+spec["edit_exit"])
    angle = str(spec.get("special_angle") or "").strip()
    if spec.get("scale_cue"):
        rules["set_scale"] = (spec["scale_cue"]+" Compare the shoulder, elbow and tabletop against the visible seat, "
                              "cup or similar object. Account for depth. Reject a swallowed torso, child-sized adult, "
                              "unreachable surface or implausibly oversized prop. Cite the actual scale cues.")
    if spec.get("staging"):
        rules["blocking"] = ("Check the visible staging and spatial relationships. Require credible motivation, "
                             "contact and weight where applicable. Judge the opening only for a still. Allow equivalent "
                             "natural staging. Written script and visibility rules override inferred choices.")
        if spec.get("blocking_marks"):
            rules["blocking"] += (" Compare the visible start, travel and end to blocking_marks. Check world-space "
                                  "landmarks through camera changes. Allow equivalent routes and unshown offscreen details."
                                  if temporal else " Check only the visible starting mark against blocking_marks.")
    if temporal or spec.get("physical_plan") or spec.get("authored_direction"):
        rules["physical_logic"] = (
            "Check cause and effect, contact, weight, balance, continuous trajectories and changes of state. "
            "Trace each carried object to the correct person's supporting hand or arm. Check both hands, "
            "even in rear views. Reject unsupported props, unexplained appearances, substitutions, duplicated "
            "items and impossible interactions unless explicitly scripted. Check reflections, shadows and light "
            "against the surfaces and sources that cause them. Allow plausible offscreen causes. "
            "An unusual effect needs the specific actor, origin and timing in authored_direction. Check only the current phase. "
            "Cite concrete visible evidence for contact or for physically coherent movement in empty shots.")
    if spec.get("face_policy"):
        rules["scripted_visibility"] = (
            "Verify mandatory_framing separately for every listed subject. Cite the most exposed features "
            "and sample number for each. Check frame edges, profile, reflections and turns. Reject even brief "
            "leaks, early or missing reveals. Require only the scripted phase for a still.")
    if spec.get("required_people"):
        if not spec.get("concealed_face") or spec.get("face_references"):
            rules["facial_naturalness"] = (
                "Inspect BOTH eyes and expression closely, independently of identity. Check matching left/right eye "
                "size, shape, iris color, single crisp round pupils, eyelids, brows, mouth, jaw and cheek geometry. "
                "Reject wrong/malformed eyes: cross-eyed or wall-eyed divergence (strabismus), mismatched eye sizes, "
                "double or melted pupils/irises, smeared sclera/eyelids, sliding features, expression jumps or "
                "unmotivated lens contact breaking the directed gaze. Allow blinks, natural asymmetry, perspective, "
                "scripted acting and natural occlusion. Cite specific eye/face landmarks and frame numbers. "
                "If no facial detail is visible cite the obstruction instead of inventing features.")
        angle_rule = (
            f"Scripted special camera angle ({angle}): allow physically accurate perspective foreshortening "
            "strictly consistent with this angle, while still rejecting true anatomical distortion or conflicting build."
            if angle else
            "Normal camera angle (no extreme special angle scripted): do NOT excuse shortened legs, stubby limbs, "
            "oversized heads or compressed torsos as perspective! Reject long legs suddenly turning into short legs "
            "or any limb/torso ratio that diverges from the full-body reference."
        )
        rules["proportions"] = (
            "Compare visible head-to-shoulders, torso, thigh, shin (leg length), upper arm, forearm, wrist and hand "
            "scale against each named original body reference and natural anatomy. " + angle_rule + " "
            "Account for crouching, depth and cropping. For a crouch cite head width relative to shoulder span and "
            "visible knee-to-ankle and shoulder-to-hip segments. Reject a compressed torso or shortened legs that "
            "change the apparent build. Assess local ratios on inserts. Cite visible landmarks, never infer hidden limbs.")
        for i,name in enumerate(spec["required_people"],1):
            key = "build_match" if i==1 else f"build_match_{i}"
            rules[key] = (
                f"Assess {name} individually against the published build profile and original views. "
                "Cite visible head/shoulder scale, trunk length and leg length in the clearest view. "
                "Respect stated age, short stature, dwarfism and individual proportions only as specified. "
                "Do not infer a condition. Reject adult heads on child-sized bodies, long legs suddenly becoming short "
                "(unless justified by a scripted special angle), or any conflicting build. "
                "Compare heights only at matching depth and stance. Never infer height in cm from a crop. "
                "For an intentional insert assess visible anatomy only.")
        if spec.get("relative_height"):
            rules["relative_height"]=(
                spec["relative_height"]+" Compare the named people in comparable views. "
                "Cite feet, ground plane, stance and a shared landmark. Reject clear equalization of a substantial "
                "height gap, reversal or growth during motion at unchanged depth. Never measure cm from pixels. "
                "When depth, cropping or pose precludes comparison, report not_applicable and explain why.")
        if spec.get("face_references"):
            rules["face_match"] = (
                "Compare EACH visible face directly to its named original Bible portrait/reference, never just the "
                "starting guide. Cite stable brow, eye shape, eye spacing, nose bridge, cheekbones, jaw, skin tone, "
                "and age across visible angles. Hairstyle, glasses, gaze and makeup can change. Judge likeness "
                "from stable facial landmarks alone. Strictly reject face swaps, drift into a stranger, or "
                "substituting a foreign/different-heritage face for the same character even when hair and outfit match. "
                "Allow expression and lighting changes. For explicitly concealed faces use not_applicable only if no "
                "face is visible in any sample.")
        if temporal:
            rules["anatomical_motion"] = (
                "Track visible joints, limb lengths, wrists, fingers, body scale and occlusion through every "
                "sample. Cite frame numbers and specific landmarks. Reject stretching, fusion, leg-length shifts or discontinuity.")
    if spec.get("required_animals"):
        rules["animal_match"] = (
            "Compare EACH visible animal/creature directly to its named Bible reference and animal_profiles. "
            "Verify exact species, breed, coat/fur/feather BASE COLOR (e.g. a black dog MUST stay black and never "
            "turn yellow, tan, golden or brown under warm light), markings, ear/muzzle/tail shape, size/proportions "
            "and attached collar/props. Reject any coat-color shift, species/breed swap, extra or missing legs/tails, "
            "or deformed muzzle/eyes. Cite visible coat color, markings and limb count.")
    if spec.get("required_people") or spec.get("required_animals"):
        rules["hand_and_limb_integrity"] = (
            "Audit every visible hand, finger, foot, paw and limb for AI generation mistakes on BOTH stills and video. "
            "For every visible human hand count the digits: require normal 5-finger anatomy (1 thumb + 4 fingers) and "
            "reject 6+ fingers, extra thumbs, fused/webbed/branched fingers, melted knuckles, backwards hands or "
            "extra/missing limbs. For animals verify natural paw/leg/tail count and joint orientation. Cite visible "
            "hands/limbs (or state clearly that hands are occluded/out of frame while visible limbs are intact — pass "
            "when all visible anatomy is error-free).")
    if temporal and spec.get("voice_contract"):
        vc = spec["voice_contract"]
        if vc.get("mode") == "scripted_exception":
            rules["voice_gender_match"] = (
                f"Scripted voice exception ({vc.get('voice_exception')}): an intentional vocal-to-appearance contrast "
                "is directed here. Verify the scripted character performs naturally as directed and do NOT fail the "
                "intentional voice/gender contrast."
            )
        elif vc.get("mode") == "match_singer":
            eligible = ", ".join(vc.get("eligible_singers") or [])
            non_singers = ", ".join(vc.get("non_singing_cast") or [])
            opp_part = (
                f" Reject if any opposite-gender character ({non_singers}) visibly sings, opens mouth to sing, or lip-syncs."
                if non_singers else ""
            )
            rules["voice_gender_match"] = (
                f"The singing/speaking audio in this shot is {vc['vocal_gender']}. Verify that ONLY the matching "
                f"{vc['vocal_gender']} character(s) ({eligible}) visibly sing or lip-sync (or nobody sings during off-screen audio)."
                + opp_part + " Cite visible mouth/singing evidence and frame numbers."
            )
        elif vc.get("mode") == "offscreen_vocal":
            non_singers = ", ".join(vc.get("non_singing_cast") or [])
            rules["voice_gender_match"] = (
                f"The singing/speaking audio in this shot is {vc['vocal_gender']}, while only opposite-gender character(s) "
                f"({non_singers}) are on screen and NO contrasting-voice exception is scripted. Verify that {non_singers} "
                "keep their lips closed (acting/listening to off-screen vocal) and strictly REJECT if they visibly sing, "
                "open mouth to sing, or lip-sync to the opposite-gender voice. Cite visible mouth state and frame numbers."
            )
        if "voice_gender_match" in rules:
            rules["voice_gender_match"]+=" These are silent samples. Judge visible performance only. Audio is checked separately."
    if temporal:
        rules["action_completion"] = (
            "Compare the original scripted action in order to the blind observations and actual candidate frames. "
            "Cite the final frame number and visible end state, including required eyeline, prop, camera and focus. "
            "Starting a gesture is insufficient. Fail a contradictory ending. Mark an unverified event uncertain. "
            "For a hold verify that it lasts. Do not require a subsequent edit or shot.")
    return rules


def build_problem(checks):
    return checks.get("relative_height") in ("fail","uncertain") or any(
        value!="pass" for key,value in checks.items()
        if key in ("proportions","build_match","set_scale") or key.startswith("build_match_"))


def ground_cues(text):
    """Only constrain explicitly directed downward eyelines and ground focus."""
    ground = r"(?:脚印|腳印|足迹|足跡|地上|地面|地板|\b(?:footprints?|ground|floor)\b)"
    gaze = re.search(r"(?:望向|看向|望着|看着|看著|目光|视线|視線|\b(?:looks?|looking|gazes?|gazing|eyes)\b)[^。，,.;\n]{0,30}"+ground,text,re.I)
    focus = re.search(r"(?:焦点|焦點|移焦|对焦|對焦|\bfocus(?:es|ing)?\b)[^。，,.;\n]{0,24}"+ground,text,re.I)
    return bool(gaze), bool(focus)


def observation_schema(facial=False, camera=False):
    fields = {
                "events":{"type":"string","minLength":1,"maxLength":500},
                "last_gaze":{"type":"string","enum":["down","toward_camera","up","elsewhere","hidden","unclear"]},
                "last_focus":{"type":"string","enum":["ground","person","object","other","unclear"]},
                "end_detail":{"type":"string","minLength":1,"maxLength":180}}
    if camera:
        fields["approach"] = {"type":"string","enum":["progressive","static","late_jump","other","unclear"]}
    if facial:
        fields.update(face_evidence={"type":"string","minLength":1,"maxLength":200},
                      face_motion={"type":"string","enum":["natural","distorted","not_visible","unclear"]})
    return {"type":"object","additionalProperties":False,"required":list(fields),"properties":fields}


FACE_OBSERVE = (
    " Inspect each readable face before and after any obstruction. Compare left and right eye size, iris color, single "
    "round pupil alignment relative to the eyelids and head, blink timing, mouth corners, cheeks and jaw across "
    "samples. Cite the frame number and visible eye/face detail in face_evidence. Use distorted for wrong eyes "
    "(cross-eyed/wall-eyed divergence, mismatched eye size, double/melted pupils, smeared eyelids), incompatible "
    "eye motion, slipping or duplicated features or abrupt anatomical distortion. Use not_visible only if no "
    "facial features can be inspected in ANY sample. A later exit cannot erase prior visible evidence. "
    "Real changes in expression, blinking, natural asymmetry and perspective "
    "alone are not distortion.")


OBSERVE = (
    "Watch only the numbered candidate frames in order. Describe visible changes, including any prop, eye "
    "direction, focus shift and the final composition in under 75 words. Do not invent offscreen events. "
    "For last_gaze work backwards from the end to the last frame showing the eyes. If the face leaves "
    "the picture, use that earlier gaze. Use hidden only when no sample shows the eyes. last_focus is "
    "the sharpest subject in the FINAL frame. Use ground only when the floor or ground is the focal subject. "
    "In end_detail list the exact objects, visible markings and textures in sharp focus in the final frame. "
    "Return JSON with events, last_gaze, last_focus and end_detail.")


ACTION_PROOF = (
    "Identify the exact requested action and intended end subject from motion_prompt before judging. "
    "In action_completion cite frame numbers for the gesture and the final state. "
    "In action_proof classify the entire beat as visible, inferred, contradicted or unclear. "
    "Visible requires direct evidence of all required changes and the specific final target. "
    "Compare with end_detail. A camera move toward a surface cannot prove a particular mark on it. "
    "A change of gaze alone cannot prove an object turned. Use inferred when relying on implication.")


def check_action_proof(result):
    """An inferred event or a missing end target cannot support a passing verdict."""
    checks = result["checks"]
    if checks["action_completion"]!="pass":
        return
    proof = result.get("action_proof")
    detail = result["findings"]["action_completion"]
    if proof=="contradicted":
        checks["action_completion"] = "fail"
    elif proof!="visible" or re.search(
            r"\b(?:implied by|inferred from|only implied|not directly visible|cannot (?:verify|confirm))\b|"
            r"只能推[断斷]|未直接[显顯]示|无法确[认認]|無法確認", detail, re.I):
        checks["action_completion"] = "uncertain"
    else:
        return
    result["evidence"] = "Incomplete visual evidence for the scripted action. "+detail


def check_face_motion(result):
    observed = result["observation"]
    state = observed.get("face_motion")
    detail = str(observed.get("face_evidence") or "").strip()
    if state=="distorted":
        result["checks"]["facial_naturalness"] = "fail"
    elif (state=="not_visible" and re.search(r"\b(?:looks? (?:at|right|left|down|up)|gazes? (?:at|toward)|"
            r"eyes? (?:open|closed|move|shift)|blinks?)\b|望向|眨眼|看向",detail,re.I)
            and result["checks"]["facial_naturalness"]!="fail"):
        result["checks"]["facial_naturalness"] = "uncertain"
    elif (state not in ("natural","not_visible") or not detail) and result["checks"]["facial_naturalness"]!="fail":
        result["checks"]["facial_naturalness"] = "uncertain"
    else:
        return
    result["evidence"] = "Facial movement. "+(detail or "Unable to verify visible facial motion.")+" "+result["evidence"]


def verify_ending(spec, observed):
    """A headline pass cannot reverse a contradictory independent observation."""
    if not isinstance(observed,dict) or not str(observed.get("events") or "").strip():
        return "uncertain", "Missing independent account of the action."
    if spec.get("camera_approach") and observed.get("approach")!="progressive":
        classification = observed.get("approach")
        return ("fail" if classification in ("static","late_jump","other") else "uncertain",
                "The camera must approach progressively before the cut. Observed "+str(classification)+".")
    gaze, focus = ground_cues(spec.get("motion_prompt",""))
    errors = []
    uncertain = False
    for required, key, expected in ((gaze,"last_gaze","down"),(focus,"last_focus","ground")):
        if not required:
            continue
        value = observed.get(key)
        if value in ("hidden","unclear",None):
            uncertain = True
        elif value != expected:
            errors.append(f"{key} was {value}, expected {expected}.")
    if errors:
        return "fail", " ".join(errors)
    if focus and re.search(r"脚印|腳印|鞋印|footprints?|shoeprints?",spec.get("motion_prompt",""),re.I):
        if not re.search(r"脚印|腳印|鞋印|足印|footprint|shoe\s*print|boot\s*print|heel print|tread|sole (?:mark|print)",
                         observed.get("end_detail",""),re.I):
            return "uncertain", "The independent review did not identify the requested prints in the final focus."
    if uncertain:
        return "uncertain", "Could not confirm the scripted gaze or focus."
    return "pass", ""
