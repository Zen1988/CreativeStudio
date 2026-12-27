"""Small scene-specific directing and review cues shared by the planner and reviewer."""
import json
import re
from pathlib import Path

SKILLS=json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def select(shot):
    text=" ".join(str(shot.get(k) or "") for k in ("image_prompt","motion_prompt","scene_plan")).lower()
    ids=["identity","logic","surroundings"]
    if shot.get("wall_plate") or re.search(r"cast shadow|projected shadow|shadow on (?:a |the )?wall|墙上.*影|投影",text):
        ids.append("projection")
    if re.search(r"silhouette|rim.light|剪影|侧影|背光",text):
        ids.append("silhouette")
    if re.search(r"low.key|dimly|dark room|face.{0,14}shadow|昏暗|暗处|暗部",text):
        ids.append("low_key")
    if re.search(r"solo singer|solo performer|one singer.dancer|独舞|独唱",text):
        ids.append("solo")
    if (shot.get("performance_spec") or {}).get("features"):
        ids.append("feature_reveal")
    if re.search(r"calligraph|brush lettering|ink title|书法|書法|泼墨|潑墨",text):
        ids.append("ink_title")
    return list(dict.fromkeys(ids+[k for k in shot.get("film_skills",[]) if k in SKILLS]))


def cues(keys,phase):
    return " ".join(SKILLS[k][phase] for k in keys if k in SKILLS)


def cast_for_shot(shot,project):
    """Apply a performance costume and likeness to one existing role for this shot only."""
    assets={k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
    spec=shot.get("performance_spec")
    if not spec:
        return assets
    k=spec["actor"]
    # The performer stays the sole identity in conditioning. A donor supplies
    # registered regions only, never a second whole-face or body reference.
    body_asset=project["assets"][spec["body"]]
    body=body_asset["approved"]
    cue="One performer. Preserve "+body["name"]+"'s exact build, cheek contour, jaw, head shape and hairline. "+spec["outfit"]
    images=body["images"]
    if spec.get("build_views"):
        from . import character_angles
        views={v["sha256"]:v for v in body_asset.get("training_images",[])
               if not v.get("excluded") and character_angles.current(body_asset,v)}
        chosen=[]
        for role,digest in spec["build_views"].items():
            if digest not in views:
                raise ValueError("Review the selected performance views against the current portrait.")
            chosen.append(dict(views[digest],role=role))
        images=[v for v in images if v["role"] in ("identity_photo","face_closeup")]+chosen
    if spec.get("features"):
        donor=project["assets"][spec["features"]]["approved"]
        cue+=" Apply only "+donor["name"]+"'s eyes, nose and mouth at the final reveal. Keep the surrounding face and body unchanged."
    assets[k]={**assets[k],"images":images,"description":cue,"design_notes":cue,
               "design_spec":dict(body.get("design_spec") or {},hair=spec["hair"],outfit=spec["outfit"])}
    if k!=spec["body"]:
        assets[k]["performer"]=dict(id=spec["body"],name=body["name"],images=images,resemblance=True,direction=cue)
    return assets
