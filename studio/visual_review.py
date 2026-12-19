"""Evidence required for a director verdict, independent of the renderer's prompt."""
import re

from . import shot_conditioning


def human_references(shot, assets, people, references):
    """The reviewer's evidence is independent of the renderer's reference limit."""
    result = list(references)
    faces = []
    for key in people:
        asset = assets[key]
        pictures = asset["images"]
        for roles in (("identity_photo", "face_closeup"),
                      ("full_body_back", "full_body_three_quarter", "full_body_front") if shot_conditioning.rear_view(shot)
                      else ("full_body_front", "full_body_three_quarter", "full_body_profile", "full_body_back")):
            ref = next((r for role in roles for r in pictures if r.get("role")==role), None)
            if ref:
                if ref not in result:
                    result.append(ref)
                if ref.get("role") in ("identity_photo","face_closeup"):
                    faces.append(asset["name"])
    return result, faces


def hidden_face(shot):
    return shot_conditioning.rear_view(shot) or bool(re.search(
        r"hands? only|hand close.?up|face (?:hidden|out of frame)|no visible face|手部特[写寫]|"
        r"只有[^。，]{0,10}(?:手|腕)|看不到[脸臉]|[脸臉](?:始终沉黑|藏|在画外|在畫外)",
        shot["image_prompt"]+" "+shot["motion_prompt"], re.I))


def instructions(spec, temporal):
    rules = {}
    if spec.get("staging"):
        rules["blocking"] = ("Check the visible staging and spatial relationships. Require credible motivation, "
                             "contact and weight where applicable. Judge the opening only for a still. Allow equivalent "
                             "natural staging. Written script and visibility rules override inferred choices.")
    if temporal or spec.get("physical_plan"):
        rules["physical_logic"] = (
            "Check cause and effect, contact, weight, balance, continuous trajectories and changes of state. "
            "Trace each carried object to the correct person's supporting hand or arm. Check both hands, "
            "even in rear views. Reject unsupported props, unexplained appearances, substitutions, duplicated "
            "items and impossible interactions unless explicitly scripted. Check only the current phase. "
            "Cite concrete visible evidence for contact or for physically coherent movement in empty shots.")
    if spec.get("face_policy"):
        rules["scripted_visibility"] = (
            "Verify mandatory_framing separately for every listed subject. Cite the most exposed features "
            "and sample number for each. Check frame edges, profile, reflections and turns. Reject even brief "
            "leaks, early or missing reveals. Require only the scripted phase for a still.")
    if spec.get("required_people"):
        if not spec.get("concealed_face") or spec.get("face_references"):
            rules["facial_naturalness"] = (
                "Inspect eyes and expression independently of identity. Track pupils, eyelids, brows, mouth, "
                "jaw and cheek geometry. Reject impossible eye divergence, sliding features, expression jumps "
                "or unmotivated lens contact that breaks the directed gaze. Allow blinks, asymmetry, perspective, "
                "scripted acting and natural occlusion. Describe the least natural moment with frame numbers. "
                "If no facial detail is visible cite the obstruction instead of inventing features.")
        rules["proportions"] = (
            "Compare visible head to shoulders, torso, upper arm, forearm, wrist and hand scale against each "
            "named original body reference and natural anatomy. Account for crouching, foreshortening, lens, "
            "depth and cropping. Compare apparent age and build with the full-body reference. For a crouch "
            "cite head width relative to shoulder span and the visible knee-to-ankle and shoulder-to-hip "
            "segments. Reject a compressed torso or shortened legs that change the apparent build. "
            "Assess local ratios on inserts. Cite visible landmarks, never infer hidden limbs.")
        for i,name in enumerate(spec["required_people"],1):
            key = "build_match" if i==1 else f"build_match_{i}"
            rules[key] = (
                f"Assess {name} individually against the published build profile and original views. "
                "Cite visible head/shoulder scale, trunk and leg lengths in the clearest view. "
                "Respect stated age, short stature, dwarfism and individual proportions only as specified. "
                "Do not infer a condition. Reject adult heads on child-sized bodies or a conflicting build. "
                "Compare heights only at matching depth and stance. Never infer height in cm from a crop. "
                "For an intentional insert assess visible anatomy only.")
        if spec.get("face_references"):
            rules["face_match"] = (
                "Compare each visible face to its named original portrait, never just the starting guide. "
                "Cite stable brow, eye spacing, cheekbones, jaw and hairline across visible angles. "
                "Allow expression and lighting changes. Reject swaps and drift. For explicitly concealed faces "
                "use not_applicable only if no face is visible in any sample.")
        if temporal:
            rules["anatomical_motion"] = (
                "Track visible joints, limb lengths, wrists, fingers, body scale and occlusion through every "
                "sample. Cite frame numbers and specific landmarks. Reject stretching, fusion or discontinuity.")
    if temporal:
        rules["action_completion"] = (
            "Compare the original scripted action in order to the blind observations and actual candidate frames. "
            "Cite the final frame number and visible end state, including required eyeline, prop, camera and focus. "
            "Starting a gesture is insufficient. Fail a contradictory ending. Mark an unverified event uncertain. "
            "For a hold verify that it lasts. Do not require a subsequent edit or shot.")
    return rules


def build_problem(checks):
    return any(value!="pass" for key,value in checks.items()
               if key=="proportions" or key=="build_match" or key.startswith("build_match_"))


def ground_cues(text):
    """Only constrain explicitly directed downward eyelines and ground focus."""
    ground = r"(?:脚印|腳印|足迹|足跡|地上|地面|地板|\b(?:footprints?|ground|floor)\b)"
    gaze = re.search(r"(?:望向|看向|望着|看着|看著|目光|视线|視線|\b(?:looks?|looking|gazes?|gazing|eyes)\b)[^。，,.;\n]{0,30}"+ground,text,re.I)
    focus = re.search(r"(?:焦点|焦點|移焦|对焦|對焦|\bfocus(?:es|ing)?\b)[^。，,.;\n]{0,24}"+ground,text,re.I)
    return bool(gaze), bool(focus)


def observation_schema(facial=False):
    fields = {
                "events":{"type":"string","minLength":1,"maxLength":500},
                "last_gaze":{"type":"string","enum":["down","toward_camera","up","elsewhere","hidden","unclear"]},
                "last_focus":{"type":"string","enum":["ground","person","object","other","unclear"]},
                "end_detail":{"type":"string","minLength":1,"maxLength":180}}
    if facial:
        fields.update(face_evidence={"type":"string","minLength":1,"maxLength":200},
                      face_motion={"type":"string","enum":["natural","distorted","not_visible","unclear"]})
    return {"type":"object","additionalProperties":False,"required":list(fields),"properties":fields}


FACE_OBSERVE = (
    " Inspect the clearest face and every change in gaze. Compare left and right pupil direction relative to "
    "the eyelids and head, blink timing, mouth corners, cheeks and jaw across samples. Cite the frame number "
    "and visible detail in face_evidence. Use distorted for incompatible eye motion, slipping or duplicated "
    "features or abrupt anatomical distortion. Use not_visible only if no facial features can be inspected. "
    "Real changes in expression, blinking, natural asymmetry and perspective alone are not distortion.")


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
    elif (state not in ("natural","not_visible") or not detail) and result["checks"]["facial_naturalness"]!="fail":
        result["checks"]["facial_naturalness"] = "uncertain"
    else:
        return
    result["evidence"] = "Facial movement. "+(detail or "Unable to verify visible facial motion.")+" "+result["evidence"]


def verify_ending(spec, observed):
    """A headline pass cannot reverse a contradictory independent observation."""
    if not isinstance(observed,dict) or not str(observed.get("events") or "").strip():
        return "uncertain", "Missing independent account of the action."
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
