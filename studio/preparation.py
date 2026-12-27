"""Preproduction is opt-in per project. Nothing starts training without a reviewed dataset."""
from . import character_angles as views, lora_training, projection


def readiness(p):
    result=[]
    for key,a in p["assets"].items():
        if a["kind"] not in ("character","location") or views.shared_performer(p,key):
            continue
        entry=dict(id=key,name=a["name"],kind=a["kind"],stage="publish",views=0,body=0)
        result.append(entry)
        if not a.get("approved") or not views.eligible(a):
            continue
        if projection.locked_design(p, key):
            entry.update(stage="ready", fixed_shadow=True)
            continue
        if a["kind"]=="character" and p["mode"]=="dialogue" and not (a["approved"].get("voice") or {}).get("approved"):
            entry.update(stage="voice")
            continue
        portrait=views.category(a)=="portrait"
        rows=[v for v in a.get("training_images",[]) if v.get("angle") and views.current(a,v)]
        neutral={v["angle"] for v in rows if not v.get("look")}
        body={v["angle"] for v in rows if v.get("look")=="body"}
        entry.update(views=len(neutral),body=len(body),portrait=portrait)
        spec=a.get("lora_training") or {}
        runs=[r for r in a.get("lora_runs",[]) if r.get("source_basis")==lora_training.fingerprint(a)]
        published=a.get("active_lora") or {}
        if published.get("job_id") and any(r.get("job_id")==published["job_id"] for r in runs):
            stage="ready"
        elif not views.replacement_studies(a) and not neutral>=set(views.angles(a)):
            stage="views"
        elif portrait and not body>=set(views.BODY):
            stage="body"
        elif not spec.get("dataset_reviewed") or spec.get("asset_version")!=a["approved"]["version"]:
            stage="review"
        elif not runs:
            stage="train"
        elif not runs[-1].get("evaluation"):
            stage="evaluate"
        else:
            stage="publish_lora"
        entry.update(stage=stage,run_id=runs[-1]["job_id"] if runs else "")
    return result


def require_ready(p):
    if not p.get("preparation_required"):
        return
    items=readiness(p)
    pending=[a["name"] for a in items if a["stage"]!="ready"]
    if not items or pending:
        raise ValueError("Finish cast and location preparation before filming. "+", ".join(pending[:5]))


def simple_task(project):
    """Draft all cast and location designs before stopping for a human decision."""
    if project["mode"] == "music" and not project["music"].get("prepared"):
        return "prepare_music", "", ""
    editable = not project["shots"] and not project.get("storyline_approved")
    if editable and not project.get("bible") and not project.get("full_story_extracted"):
        # Full-story extraction merges into existing designs. Analysis would replace them.
        return "expand_bible", "", ""
    if editable:
        for key, asset in project["assets"].items():
            if asset["kind"] not in {"character", "location"} or asset.get("approved"):
                continue
            if asset.get("candidate") or views.shared_performer(project, key):
                continue
            if not any(v["role"] == "design_sheet" for v in asset.get("images", [])):
                return "asset_image", key, ""
    rows = readiness(project)
    for stage, kind in (("views", "reference_views"), ("body", "body_views")):
        if any(row["stage"] == stage for row in rows):
            return kind, "", ""
    pending = [a["name"] for a in project["assets"].values() if not a.get("approved")]
    if pending:
        return "", "", "Review and publish draft designs · " + ", ".join(pending)
    if not rows:
        return "", "", "Add cast or locations to prepare reference views."
    return next_task(project) or ("", "", "Preparation complete. Review the production before filming.")


def next_task(p):
    rows=readiness(p)
    for stage,kind in (("views","reference_views"),("body","body_views")):
        if any(row["stage"]==stage for row in rows):
            return kind,"",""
    for row in rows:
        step=row["stage"]
        if step!="ready":
            return "","",row["name"]+" · "+{
                "publish":"Publish a single-view reference.","voice":"Approve a voice audition.",
                "review":"Review bright views and confirm a training dataset.",
                "train":"Start training the reviewed dataset.","evaluate":"Evaluate the trained LoRA.",
                "publish_lora":"Review the evaluation and publish the approved LoRA."}[step]
    return None
