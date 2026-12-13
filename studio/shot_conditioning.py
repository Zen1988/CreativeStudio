"""Separate reusable identity from the appearance requested by one shot."""
import json
import re


def empty_cast(shot):
    return ("cast" in shot.get("incoming", {}) and not shot["incoming"]["cast"]
            and not shot.get("outgoing", {}).get("cast"))


def rear_view(shot):
    return bool(re.search(r'from behind|rear view|back (?:to|towards?) (?:the )?camera|背影|背面|从背后|從背後',
                          shot['image_prompt'], re.I))


def required_people(shot, assets):
    cast = set(shot["incoming"]["cast"]) | set(shot["outgoing"]["cast"])
    pov = re.search(r'first.person|\bPOV\b|第一人稱|第一人称', shot['image_prompt']+' '+shot['motion_prompt'],re.I)
    return [key for key,a in assets.items() if key in cast and a['kind']=='character'
            and a.get('form')!='shadow' and (not pov or a['name'].casefold() in shot['image_prompt'].casefold())]


def check_framing(shot, assets):
    text = shot["image_prompt"]+" "+shot["motion_prompt"]
    if (re.search(r'first.person|\bPOV\b|第一人稱|第一人称',text,re.I)
            and re.search(r'follow(?:s|ing)? (?:a |the )?(?:man|woman|person)|跟随一|跟隨一',text,re.I)
            and not required_people(shot,assets)):
        raise ValueError("The camera is first-person but also follows an unnamed figure. Name the visible character in the image prompt or remove the figure.")


def constraints(shot, assets):
    text = shot['image_prompt']+' '+shot['motion_prompt']
    positive = re.sub(r'\b(?:no|not|without|avoid)\s+(?:a\s+)?(?:smil\w*|grin\w*|laugh\w*)', '', text, flags=re.I)
    smile = bool(re.search(r'\b(?:smil\w*|grin\w*|laugh\w*)\b|微笑|邪笑|獰笑|狞笑', positive, re.I))
    rules = []
    if empty_cast(shot):
        rules.append("Unpopulated shot. Keep the setting empty throughout. No people or animals enter the frame.")
    elif rear_view(shot):
        rules.append("REAR VIEW: follow behind the subject. Match the approved back view, hair, build, wardrobe and footwear. Keep the face out of view.")
    elif not smile:
        rules.append('EXPRESSION FOR THIS SHOT: neutral or serious, relaxed closed lips, level mouth corners, natural unposed face. No smile, grin, laughter or exposed teeth. A smile described elsewhere in the story belongs only to that later shot; never inherit expressions from reference images.')
    else:
        rules.append('EXPRESSION FOR THIS SHOT: apply the scripted expression only to the subject explicitly named in this shot. A smiling reflection does not make the real person smile.')
    if re.search(r'first.person|\bPOV\b|第一人稱|第一人称', text, re.I):
        rules.append('CAMERA: first-person viewpoint through the observer\'s eyes. The observer is behind the camera, not a person walking toward it. No visible observer face or full body.')
    shadow = [a for a in assets.values() if a.get('form') == 'shadow']
    if shadow and re.search(r'wall|牆|墙|壁', text, re.I):
        rules.append('WALL SHADOW: the visible subject is the WALL SURFACE with an area of blocked light on it. The horned outline is a flat two-dimensional projected shadow attached to that wall. Plaster texture, cracks and rain streaks continue visibly through its dark interior. The shadow follows the wall perspective and ends at wall edges. Use shadow references ONLY for the outer contour. There is no physical animal in the scene: no volumetric body, fur surface, face, eyes, teeth, specular highlights, paws standing on the ground, or separate creature in front of the wall. Keep the camera focused on the textured wall. During motion only the projected dark contour moves across the wall; no animal materializes.')
    return '\n'.join(rules)


def image_inputs(shot, assets, style):
    text = shot['image_prompt']+' '+shot['motion_prompt']
    pov = bool(re.search(r'first.person|\bPOV\b|第一人稱|第一人称', text, re.I))
    visible = set(shot['incoming']['cast']) | set(shot['outgoing']['cast'])
    references, labels = [], []
    for key, asset in assets.items():
        projected = asset.get('form') == 'shadow' and bool(re.search(r'shadow|silhouette|影',text,re.I))
        observer = pov and asset['name'].casefold() not in shot['image_prompt'].casefold()
        if not asset.get('images') or (asset['kind']=='character' and not projected and (key not in visible or observer)):
            continue
        if asset.get('form') == 'shadow':
            item = next((i for i in asset['images'] if i.get('role')=='silhouette_profile'), asset['images'][0])
            label = f"{asset['name']}: OUTLINE REFERENCE ONLY. Reuse the horn/head/body contour as a projected flat shadow; this is not an animal material or anatomy reference."
        else:
            if asset['kind']=='character':
                close = bool(re.search(r'close.up|portrait|特寫|特写',text,re.I))
                roles = ('identity_photo','face_closeup','full_body_front','full_body_three_quarter') if close else ('identity_photo','full_body_front','full_body_three_quarter','face_closeup')
                if rear_view(shot):
                    roles = ('full_body_back', *roles)
            elif asset['kind']=='location':
                roles = ('establishing_wide','reverse_view')
            else:
                roles = ()
            item = next((image for role in roles for image in asset['images'] if image.get('role')==role),asset['images'][0])
            label = f"{asset['name']}: {asset['description']}; {asset.get('design_notes','')}"
            if asset['kind']=='character':
                if item.get('role')=='identity_photo':
                    label += " Original identity photograph. Match visible facial structure, proportions, hairline and distinctive features. Use the specified wardrobe and setting for this scene."
                label += ' ONE individual only. Preserve this person\'s own face, hair and clothing from this reference. Do not transfer their clothing or features to another person.'
        references.append(item)
        labels.append(f'Reference {len(references)}: {label}')
    # Clarification answers may describe events at a different point in the story.
    # They inform planning, but must not be pasted into every character appearance.
    prompt = f"{shot['image_prompt']}\n{constraints(shot,assets)}\nShared style: {style}\n"+'\n'.join(labels)
    prompt += '\nIncoming scene state: '+json.dumps(shot['incoming'],ensure_ascii=False)
    people = [assets[key]['name'] for key in required_people(shot, assets)]
    if people:
        prompt += '\nNAMED CAST: '+', '.join(people)+'. Show exactly ONE of each named individual. Each has a separate, anatomically coherent face and body. No duplicates, twins, merged faces, overlapping heads or borrowed facial features. Background extras, only if the shot requires them, remain distant and do not resemble the named cast.'
    if empty_cast(shot):
        prompt += '\nEmpty establishing view. Use only the architecture, setting and light from the references. Keep the entire frame unoccupied.'
    else:
        prompt += '\nPreserve identity and spatial landmarks. Reference sheets depict ONE individual, not multiple subjects. Render only this shot\'s requested camera view, never a reference-sheet layout. Scene appearance and expression override reference poses and expressions.'
    return prompt, references
