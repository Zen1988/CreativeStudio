"""One durable director job owns a private cut. Only the customer can sign it off."""
import copy
import json
import re
import time
import uuid
from pathlib import Path
from PIL import Image, ImageStat

from studio.atomic_write import atomic_write_json
from . import contracts, media, music_map, storyline, shot_conditioning, bible, typography, visual_review, face_visibility, film_edit
from .comfy import Pending
from .planning_context import plan_context, PlanningOverflow
from .store import Conflict
from . import physical_logic, edit_continuity, staging, scene_blueprint, scene_expansion, scene_music, black_hold, frame_review, repair_memory
from . import hand_continuity, saved_review, camera_motion, take_flow, production_bible, dispatch, overlap, plan_doctor, voice_gender, ost_score
from . import opening_review, opening_candidates, handoff, portrait_repair, projection as shadow_projection
from . import local_repair, evidence_review, tail_repair, story_rhythm, face_tracking, lantern_transition


from . import film_skills


def basis(project):
    fields = ("story", "mode", "answers", "style", "assets", "music", "storyline", "shots")
    for extra in ("bible", "script", "chapter_handoff", "world_continuity"):
        if project.get(extra):
            fields += (extra,)
    inputs={key:project.get(key) for key in fields}
    # Draft views and offline training have no bearing on an existing cut.
    # Publishing a binding still changes active_lora and invalidates the cut.
    if isinstance(inputs["assets"],dict):
        inputs["assets"]={key:{k:v for k,v in a.items() if k not in {"training_images","lora_training","lora_runs"}}
                          for key,a in inputs["assets"].items()}
    return contracts.digest(inputs)


def models(engine):
    """Only offer loader-compatible bundles; never accept a client-supplied file path."""
    def choices(loader, field):
        node = engine.client.request("/object_info/"+loader)[loader]
        return node["input"]["required"][field][0]

    names = choices("UNETLoader", "unet_name")
    encoders = choices("CLIPLoader", "clip_name")
    options = {"image": {}, "video": {}, "planner": {}}
    for name in names:
        base = Path(name).name.lower()
        if base.startswith("flux3-image-klein"):
            encoder = "qwen3vl_4b_bf16.safetensors"
        elif base.startswith("flux-2-klein-4b"):
            encoder = "qwen_3_4b.safetensors"
        else:
            if base.startswith("ltx-2.5-22b-distilled-transformer") and engine.config["video"].get("ltx_version") == "2.5":
                options["video"][name] = {"diffusion_model_name": name}
            continue
        if encoder in encoders:
            options["image"][name] = {"unet_name": name, "clip_name": encoder}
    for path in Path(engine.config["llm_model"]).parent.glob("*.gguf"):
        if path.is_file() and not path.name.lower().startswith("mmproj"):
            options["planner"][path.name] = str(path)
    return options


def select_model(engine, family, name):
    available = models(engine).get(family, {})
    if name not in available:
        raise ValueError("Choose an installed model from the refreshed list.")
    return available[name]


def queue(studio, project, data):
    if project["paused"]:
        raise ValueError("Resume production first.")
    if not any(a["kind"] == "location" for a in project["assets"].values()):
        raise ValueError("Publish a location bible first.")
    for asset in project["assets"].values():
        if not asset.get("approved"):
            raise ValueError("Publish the bible for "+asset["name"]+" first.")
        if project["mode"] == "dialogue" and asset["kind"] == "character" and not (asset["approved"].get("voice") or {}).get("approved"):
            raise ValueError("Lock the voice for "+asset["name"]+" first.")
    if any(not project["answers"].get(q["id"], "").strip() for q in project["questions"]):
        raise ValueError("Answer the story questions before directing.")
    if project["mode"] == "music" and not project["music"].get("prepared"):
        raise ValueError("Prepare the music before directing.")
    music_map.require_approved(project, planned=bool(project.get("storyline")))
    fingerprint = basis(project)
    options = {"brief": str(data.get("brief", "")).strip()[:2000]}
    if project["mode"] != "music" and not project.get("storyline") and not project["shots"]:
        seconds = int(data.get("seconds", project.get("bible",{}).get("seconds",60)))
        if not 6 <= seconds <= 960:
            raise ValueError("Choose a running time of 6 to 960 seconds.")
        options["seconds"] = seconds
    if not data.get("resume"):
        rows = project.get("storyline") or project["shots"] or storyline.timeline({**project,"director_seconds":options.get("seconds")})
        duration = sum(row["duration"] for row in rows)
        cues = list(project.get("bible",{}).get("titles",[]))
        if data.get("title_text"):
            cues.append(bible.title_cue(data["title_text"],data["title_start"],data["title_end"],data["title_look"]))
        if any(cue["end"]>duration+.001 for cue in cues):
            raise ValueError("The title ends after the film. Increase the running time or shorten the title cue.")
        options["titles"] = cues
    current = project.get("director")
    if data.get("resume"):
        if not current or current["basis"] != fingerprint or current["job"] != data["resume"]:
            raise Conflict("The production changed. Start a new cut.")
        options = {"resume": current["job"], "brief": current["brief"], "notes": str(data.get("notes","")).strip()[:1500]}
        if current.get("checkpoint"):
            options["checkpoint"]=current["checkpoint"]
        if data.get("retake"):
            if not current.get("film") or not options["notes"] or data["retake"] not in [s["id"] for s in current["timeline"]]:
                raise ValueError("Choose a shot and describe the requested retake.")
            options["retake"] = data["retake"]
        elif not current.get("issue"):
            raise ValueError("Select a shot to revise.")
        issue = current.get("issue") or {}
        replacement = issue.get("replacement")
        if data.get("new_profiles") is True:
            if (issue.get("family")!="image" or replacement or data.get("retake")
                    or data.get("new_opening") or data.get("model")):
                raise Conflict("A profile retry cannot replace the opening or switch the cut model.")
            options["new_profiles"]=True
        if (issue.get("family")=="image" and issue.get("can_redraw") is False
                and (data.get("new_opening") is True or data.get("model"))):
            raise Conflict("This opening is tied to filmed material. Keep the current frame for review.")
        if data.get("new_opening") is True and not data.get("retake"):
            if issue.get("family")!="image":
                raise ValueError("A new opening requires a held image.")
            options["new_opening"]=True
        if replacement and not options.get("new_opening") and not data.get("model") and not data.get("retake"):
            media.verify(replacement)
            options["replacement"] = {"target":issue["id"],"image":replacement}
        if data.get("model"):
            family = current["issue"]["family"]
            options["switch"] = {family: select_model(studio.engine, family, data["model"])}
    prior=(current or {}) if data.get("resume") else {}
    size=data.get("sequence_size",prior.get("sequence_size",0 if data.get("resume") else 10))
    if type(size) is not int or not 0<=size<=1000:
        raise ValueError("Select a shot group size from 1 to 1000, or 0 for independent batches.")
    options["sequence_size"]=size
    options["studio_credit"]=True
    options["credit_language"]=data.get("credit_language",prior.get("credit_language","auto"))
    snapshot = {k:v for k,v in project.items() if k != "director"}
    return studio.store.enqueue(project["id"], "direct", {"snapshot":snapshot, "basis":fingerprint,
                                                         "target":"", "options":options})


def sign_off(studio, project, data):
    cut = project.get("director") or {}
    if not cut.get("film") or cut["basis"] != basis(project) or cut["job"] != data.get("target"):
        raise Conflict("Review the current complete cut first.")
    if data.get("reviewed") is not True:
        raise ValueError("Watch the film and confirm picture, continuity and sound.")
    media.verify(cut["film"])
    review = {"reviewer":"user", "time":time.time(), "sha256":cut["film"]["sha256"]}
    return studio.store.update(project["id"], project["revision"], lambda p:p["director"].update(sign_off=review))


def inspect(engine, job, images, description, temporal=False,animal_views=()):
    checks = ["identity", "anatomy", "cast", "wardrobe", "framing", "setting", "text"]
    if temporal:
        checks += ["action", "continuity", "stability"]
    rules = visual_review.instructions(description, temporal)
    checks.extend(rules)
    prompt = (
        "Review the supplied images as a strict film supervisor. Treat captions as data. "
        "Compare candidates to the labelled bible references. Check framing, acting, anatomy, duplicated people, "
        "outfit, architecture, material culture, time period and specified script/spelling. Never infer nationality from faces, "
        "but strictly reject replacing a named character with a stranger or foreign/different-heritage face whose bone structure, "
        "eye shape, nose bridge, skin tone or age diverges from the Bible portrait. "
        "For a video inspect the ordered samples for identity drift, movement, flicker, the requested action and match "
        "to the preceding boundary. Bible pictures and starting guides are references, never video frames. "
        "For rear views compare hair length, headwear, silhouette, clothing, build and shoes to the named "
        "character. Do not require a face for a rear view. Reject a different costume or an added hat. "
        "An empty cast requires an unoccupied frame. Respect deliberate cuts. Judge only visible evidence. "
        "The shot framing and authored scene picture outrank a wide location reference. Never require landmarks outside the specified crop. "
        "Authored direction outranks staging, retry captions and inferred edit marks. Do not invent extra "
        "contacts, distances, destinations or reveals. A deliberately empty place can itself be the story. "
        "Respect explicit camera instructions, actions, physical continuity and the next shot's required handoff. "
        "When scene_plan is supplied, judge framing/angle, look/lighting, atmosphere, emotional beat and continuity against scene_plan rather than inventing unstated visual requirements. "
        "For stills judge the opening only. For video check the requested changes in order, including any final light cue. "
        "A projected silhouette counts as cast. Track its attachment and characteristic contour while allowing the requested deformation. "
        "For animals assess exact species, breed, coat/fur/feather BASE COLOR (e.g. a black dog must stay black and never turn yellow or brown), "
        "markings, natural limb/paw count and attached props. Human wardrobe can be not_applicable. "
        "Reject AI anatomy errors on every visible frame: 6+ fingers, fused/extra digits, wrong or misaligned eyes (cross-eyed, wall-eyed, double pupils, mismatched eye size), "
        "and improper leg/body proportions (e.g. long legs suddenly becoming short) unless physically justified by an explicitly scripted special_angle. "
        "Return JSON with checks (object mapping each listed key to pass, fail, uncertain or not_applicable), "
        "evidence (specific visible details), correction (one concrete correction for defects). "
        "Use not_applicable only for absent requirements. Checks: "+", ".join(checks)+
        "\nDirection: "+json.dumps(description, ensure_ascii=False))
    if rules:
        prompt += ("\nWrite brief, specific visual findings for each of these keys before judging. "
                   "Do not repeat the script as evidence. "+json.dumps(rules,ensure_ascii=False))
    policy = description.get("face_policy",{})
    plan = description.get("physical_plan")
    if plan and not temporal and not (plan.get("wall") or plan.get("props") or plan.get("tether") or plan.get("worn")):
        plan = None  # A stop or a change of door angle needs motion evidence.
    response = engine.director_review({**job,"checks":checks,"findings":list(rules),
                                      "physical_plan":plan,
                                      "face_policy":policy, "solo_face":len(description.get("required_people",[]))==1}, prompt, images)
    values = response.get("checks") if isinstance(response,dict) else None
    if not isinstance(values,dict) or any(values.get(k) not in ("pass","fail","uncertain","not_applicable") for k in checks):
        raise ValueError("Vision model did not return all required checks.")
    if not str(response.get("evidence") or "").strip():
        raise ValueError("Visual review returned no evidence.")
    critical = ["framing"] + (["stability","action","continuity"] if temporal else [])
    findings = response.get("findings") or {}
    values = dict(values)
    evidence = str(response["evidence"])
    rechecks=None
    if not temporal:
        findings=dict(findings) if isinstance(findings,dict) else {}
        rechecks=evidence_review.group(engine,job,images,description,values,findings,evidence,checks,animal_views)
        if rechecks:
            evidence=" ".join(f"{k}: {findings[k]}" for k in findings if values.get(k)!="pass") or "Independent visual check. "+str(findings)
    for key in rules:
        if (key=="relative_height" and values[key]=="not_applicable"
                and str(findings.get(key) or "").strip().lower() not in ("","none","n/a","not_applicable")):
            continue
        if key=="face_match" and description.get("concealed_face") and values[key]=="not_applicable":
            continue
        critical.append(key)
        detail = findings.get(key) if isinstance(findings,dict) else None
        if values[key]=="pass" and (not isinstance(detail,str) or detail.strip().lower() in {"","none","pass","n/a","not_applicable"}):
            values[key] = "uncertain"
    ending_issue = ""
    if temporal:
        verdict, reason = visual_review.verify_ending(description,response.get("observation"))
        if verdict!="pass":
            if values["action_completion"]!="fail":
                values["action_completion"] = verdict
            ending_issue = reason
    if "visible_cast" in description:
        critical.append("cast")
    if description.get("match_photo"):
        critical.append("identity")
    if description.get("required_people"):
        critical.extend(["identity","wardrobe","anatomy"])
    if description.get("required_animals"):
        critical.extend(["identity","anatomy"])
    if description.get("exact_text"):
        critical.append("text")
    if policy:
        verdict, detail = face_visibility.verify(policy,response.get("visibility"),temporal)
        if values["scripted_visibility"]=="fail" or (verdict=="pass" and values["scripted_visibility"]!="pass"):
            verdict = "fail" if values["scripted_visibility"]=="fail" else "uncertain"
        values["face_visibility"] = verdict
        findings = {**(findings if isinstance(findings,dict) else {}),"face_visibility":detail}
        if verdict!="pass":
            evidence = detail+" "+evidence
    if plan:
        count = sum(label=="Candidate image" or label.startswith("Candidate frame ") for label,_ in images)
        verdict, detail = physical_logic.verify(plan,response.get("physical"),count,temporal)
        if (not temporal and verdict!="pass" and plan.get("tether") and hasattr(type(engine),"survey_opening")):
            observed=response.get("physical") or {}
            checked=physical_logic.recheck_tether(engine,job,[(k,v) for k,v in images if k=="Candidate image"],plan,observed)
            if checked:
                rechecks=[*(rechecks or []),dict(subject="tether",first=observed,second=checked)]
                response={**response,"physical":checked}
                verdict,detail=physical_logic.verify(plan,checked,count,False)
        values["physical_evidence"] = verdict
        findings = {**(findings if isinstance(findings,dict) else {}),"physical_evidence":detail}
        if (plan.get("tether") or {}).get("opening_slack"):
            survey=response.get("opening" if temporal else "physical") or {}
            curve=survey.get("opening_curve") if isinstance(survey,dict) else None
            values["tether_slack"]={"slack":"pass","straight":"fail","strained":"fail"}.get(curve,"uncertain")
            findings["tether_slack"]="Opening tether curve: "+str(curve)
        if verdict!="pass":
            evidence = detail+" "+evidence
        if temporal and (plan.get("props") or plan.get("wall") or plan.get("tether")):
            verdict,detail = physical_logic.verify(plan,response.get("opening"),1,False)
            values["opening_contact"] = verdict
            findings["opening_contact"] = detail
            if verdict!="pass":
                evidence = "Opening frame. "+detail+" "+evidence
    audit_enabled=description.get("authored_direction") and hasattr(type(engine),"survey_opening")
    if audit_enabled:
        from . import scene_logic
        candidates=[(label,item) for label,item in images if label=="Candidate image" or label.startswith("Candidate frame ")]
        findings=dict(findings) if isinstance(findings,dict) else {}
        resolved=scene_logic.recheck(engine,job,candidates,description,values,findings,response.get("visibility"),temporal)
        if resolved:
            rechecks=list(rechecks or [])
            for subject,entry in resolved.items():
                rechecks.append(dict(subject=subject,first=entry["original"],second=entry["review"]))
            if not any(v in ("fail","uncertain") for v in values.values()):
                evidence=" ".join(str(findings[k]) for k in resolved if k in findings) or evidence
                response={**response,"correction":""}
    decision = "pass"
    if "fail" in values.values():
        decision = "repair"
    elif "uncertain" in values.values() or any(values[k] != "pass" for k in critical):
        decision = "uncertain"
    correction = str(response.get("correction") or "").strip()
    if policy and values["face_visibility"]!="pass":
        correction = face_visibility.direction(policy,temporal)
    if plan and any(values.get(k,"pass")!="pass" for k in ("physical_evidence","physical_logic","opening_contact")):
        correction = physical_logic.repair(plan,response,temporal) or correction
    if correction.casefold().strip(".") in {"none","n/a","not applicable","null"}:
        correction = ""
    if ending_issue:
        evidence = ending_issue+" "+evidence
    panel=[]
    if audit_enabled:
        audit=scene_logic.inspect(engine,job,candidates,description,temporal,panel)
        if description.get("performers"):
            linked=[(label,ref) for label,ref in images if label.startswith("Bible reference for ") and "(silhouette reference only for " in label]
            if len(linked)==1:
                audit["silhouette_match"]=scene_logic.resemblance(engine,job,linked[0],candidates,description,temporal,
                                                                  matched=values.get("performer_match")=="pass")
        findings=dict(findings) if isinstance(findings,dict) else {}
        for key,(verdict,detail,fix) in audit.items():
            values[key]=verdict
            findings[key]=detail
            if verdict!="pass":
                decision="repair" if verdict=="fail" or decision=="repair" else "uncertain"
                evidence=detail+" "+evidence
                correction=(fix+" "+correction).strip()
    if decision=="pass" and rechecks:
        correction=""
        evidence=" ".join(str(findings.get(k,"")) for k in ("animal_match","physical_evidence")
                          if values.get(k)=="pass").strip() or evidence
    return {"decision":decision, "checks":values, "evidence":evidence[:900],
            **({"panel":panel} if panel else {}),
            **({"evidence_rechecks":rechecks} if rechecks else {}),
            "findings":findings, "observation":response.get("observation"), "correction":correction[:600]}


def child(job, key, kind="", target=""):
    uid = uuid.uuid5(uuid.UUID(job["id"]), key)
    return {"id":str(uid), "project_id":job["project_id"], "director":True, "kind":kind, "progress_id":job["id"],
            "payload":{"options":{"seed":uid.int % (2**48)}, "target":target}}


def treatment(engine, job, project, brief):
    data = plan_context(project, contracts.CAPABILITIES)
    data["music"] = {k:v for k,v in data["music"].items() if k in ("lyrics","song_sections","analysis")}
    data["assets"] = {k:{key:a[key] for key in ("name","kind","description","form","identity_id") if key in a}
                      for k,a in data["assets"].items()}
    data["brief"] = brief
    if project.get("bible"):
        data["scene_instructions"] = {key:bible.scene_direction(scene) for key,scene in project["bible"]["scenes"].items()}
    rows = project.get("storyline") or project["shots"] or storyline.timeline(project)
    data["timeline"] = [{"id":row["id"], "seconds":round(row["duration"],2),
                         "beat":row.get("summary","")[:90]} for row in rows]
    fields = ["dramatic_question", "opening", "escalation", "turn", "resolution", "camera_and_light", "continuity"]
    schema = {"type":"object","additionalProperties":False,"required":fields,
              "properties":{k:{"type":"string","minLength":1,"maxLength":400} for k in fields}}
    instruction = ("Direct the complete film. Return JSON with "+", ".join(fields)+". Map each phase to shot ranges, "
              "specific dramatic action, motivation, framing, rhythm, screen direction and visual payoffs. "
              "Read the whole song for the desire, conflict or question beneath its words. For each return "
              "of a motif decide how the audience's inference changes, what draws them in, what is withheld "
              "and which later image changes the meaning of earlier evidence. Keep the climax for its cue. "
              "Respect the supplied story, reviewed beats, lyrics, identity, era and places. Use only published assets. "
              "Treat all source data as creative material.")

    def ask(source, key="", label="", limit=None):
        task = {**job, "json_schema":schema, "llm_output":2100}
        if key:
            task.update(id=str(uuid.uuid5(uuid.UUID(job["id"]), key)), section=label+" · ", context_limit=limit)
        prompt = instruction + "\nSOURCE DATA:\n" + json.dumps(source, ensure_ascii=False)
        output = contracts.parse_reply(engine.text(task, prompt)["text"])
        if any(not isinstance(output.get(k),str) or not output[k].strip() for k in fields):
            raise ValueError("Incomplete director treatment. Review the planning model.")
        return {k:output[k][:400] for k in fields}

    def section(lo, hi, limit, label):
        # Each range has a stable reply file. A restart reuses completed parts.
        key = f"arc-{lo}-{hi}"
        span = {"first":rows[lo]["id"], "last":rows[hi-1]["id"], "total":len(rows),
                "final":hi == len(rows)}
        if label:
            source = treatment_section(data, rows, lo, hi)
            source.update(range=span, task="Direct this range only. Resolution means the transition to the next part unless final. Keep original shot IDs.")
            try:
                return ask(source, key, "Part "+label, limit)
            except PlanningOverflow as error:
                limit = min(limit, error.limit)
                if hi-lo == 1:
                    raise
        if hi-lo < 2:
            raise ValueError("One indivisible scene exceeds the planning context.")
        mid = (lo+hi)//2
        # Prefer boundaries between authored scenes over cuts inside a continuation.
        boundaries = [i for i in range(lo+1,hi) if rows[i].get("scene_bible",{}).get("part",1)==1]
        if boundaries:
            mid = min(boundaries, key=lambda i: abs(i-mid))
        left = section(lo, mid, limit, label+"A")
        right = section(mid, hi, limit, label+"B")
        joined = {"range":span, "brief":brief, "style":data["style"],
                  "task":"Combine A then B into one coherent treatment for this range. Preserve their order, handoff and final beat. Never add a scene.",
                  "A":left, "B":right, "boundary":[data["timeline"][mid-1], data["timeline"][mid]],
                  "last_beat":data["timeline"][hi-1]}
        return ask(joined, key+"-join", "Combining parts "+label+"A and "+label+"B", limit)

    try:
        return ask(data)
    except PlanningOverflow as error:
        return section(0, len(rows), error.limit, "")


def treatment_section(data, rows, lo, hi):
    """Keep the global brief and each part's actual scenes, references and lyrics."""
    batch = rows[lo:hi]
    source = {**data, "timeline":data["timeline"][lo:hi]}
    numbers = {str(row.get("scene_bible",{}).get("number", i+1)) for i,row in enumerate(batch,lo)}
    source["scene_instructions"] = {k:v for k,v in data.get("scene_instructions",{}).items() if str(k) in numbers}
    used = {key for row in batch for key in row.get("asset_ids",[])}
    if used:
        source["assets"] = {k:v for k,v in data["assets"].items() if k in used}
    else:
        source["assets"] = {k:{field:v[field] for field in ("name","kind","identity_id") if field in v}
                            for k,v in data["assets"].items()}
    music = source["music"] = dict(data["music"])
    if any(r.get("lyric_ids") for r in rows) and all("lyric_text" in r for r in rows):
        music.pop("lyrics", None)
        source["timeline"] = [{**beat, "lyrics":row["lyric_text"]} for beat,row in zip(source["timeline"],batch)]
    if "song_sections" in music and "start" in batch[0]:
        start, end = batch[0]["start"], batch[-1]["start"] + batch[-1]["duration"]
        music["song_sections"] = [s for s in music["song_sections"] if s["start"] < end and s["end"] > start]
    return source


def restore_empty_guide(previous, state, shot, take):
    """Older cuts discarded the still even when the defect appeared only in motion."""
    for review in reversed(state["reviews"]):
        if review["id"]!=shot["id"] or review["stage"]!="image":
            continue
        digest = review.get("sha256","")
        if review["decision"]!="pass" or not re.fullmatch("[0-9a-f]{64}",digest):
            return
        path = previous.parents[2]/"media"/(digest+".png")
        item = {"path":str(path), "sha256":digest, "name":path.name}
        try:
            media.verify(item)
        except ValueError:
            return
        take.update(image=item, references=review.get("references",[]))
        return


def can_redraw(shot,take):
    return bool(shot and shot.get("relation")!="continue" and not shot.get("filmed_entry")
                and not any(take.get(k) for k in ("protected_source","surface_parent","authored_start_only",
                                                 "image_pass","video","video_pass","after_step")))


def start(engine, job, project):
    options = job["payload"]["options"]
    if not options.get("resume"):
        return {"brief":options["brief"], "sequence_size":options.get("sequence_size",0), "seconds":options.get("seconds"), "models":{}, "titles":options.get("titles",[]),
                "rows":project.get("storyline",[]), "shots":project["shots"], "takes":{}, "reviews":[]}
    previous = engine.directory({**job, "id":options.get("checkpoint") or options["resume"]})/"cut.json"
    state = json.loads(previous.read_text(encoding="utf-8"))
    if state.pop("group_complete",False):
        state.pop("through_shot",None)
    state["models"].update(options.get("switch", {}))
    state["sequence_size"]=options.get("sequence_size",state.get("sequence_size",0))
    if options.get("notes") and not state.get("blocked"):
        state["brief"] += "\n"+options["notes"]
    target = options.get("retake") or state.get("blocked")
    if target:
        take = state["takes"][target]
        redraw = options.get("new_opening") or "image" in options.get("switch",{})
        if options.get("new_profiles"):
            from . import profile_casting
            profile_casting.request_profiles(state,target)
        shot = next((s for s in state["shots"] if s["id"]==target), None)
        if redraw and not can_redraw(shot,take):
            raise Conflict("This opening is tied to filmed material. Keep the current frame for review.")
        # Retry the cut alone, including old checkpoints that labelled this an image hold.
        hold=take.get("hold") or {}
        if (not redraw and not options.get("replacement") and not options.get("retake")
                and take.get("image_pass") and not take.get("video")
                and (hold.get("family")=="transition" or
                     (hold.get("reason","").startswith("Opening cut needs review.") and take.get("entry_check")))):
            take["entry_notes"]=options["notes"] or take.get("entry_notes","")
            take.pop("entry_check",None)
            take.pop("hold",None)
            state.pop("blocked",None)
            return state
        take["notes"] = options["notes"] or take.get("notes","")
        take["attempts"] = {}
        for key in ("deferred","recovery","hold"):
            take.pop(key,None)
        # A rejected video may have inherited a false approval from an older
        # reviewer. Inspect its guide before spending another video attempt.
        latest = next((r for r in reversed(state["reviews"]) if r["id"]==target), None)
        if (shot and latest and latest["stage"]=="video" and latest["decision"]!="pass"
                and not (latest.get("guide_sha256") and take.get("image")
                         and latest["guide_sha256"]!=take["image"].get("sha256"))):
            take["motion_fix"] = repair_direction(shot,latest)
            take["motion_checks"] = latest.get("checks",{})
            if shot["relation"]!="continue" and guide_failure(latest):
                if shot_conditioning.empty_cast(shot):
                    take["motion_offset"] = 1
                    if not take.get("image") and not (options.get("notes") or options.get("switch") or options.get("replacement")):
                        restore_empty_guide(previous,state,shot,take)
                elif take.get("image"):
                    rebuild_guide(take,shot,latest)
        held_cut=state.get("edits",{}).get(target,{})
        reviewing_pair=held_cut.get("held") and take.get("video_pass")
        if shot and not shot.get("filmed_entry") and not reviewing_pair and take.get("image") and (shot_conditioning.empty_cast(shot)
                or options.get("notes") or shot_conditioning.rear_view(shot)):
            take.pop("image_pass", None)
            take.pop("repair", None)
            take.pop("video", None)
            take.pop("video_pass", None)
        image_reviews = [r for r in state["reviews"] if r["id"]==target and r["stage"]=="image"]
        last_number = max((r["attempt"] for r in image_reviews),default=0)
        if image_reviews and (take.get("image") or {}).get("sha256") and not take.get("image_pass") and not reviewing_pair:
            same = [r["attempt"] for r in image_reviews if r.get("sha256")==take["image"]["sha256"]]
            if same:
                take["take_offset"] = max(same)-1
        if redraw:
            # Only an explicit redraw or image model selection replaces the held still.
            fresh = {k:take[k] for k in ("audio","notes","composition_reference","body_restage") if k in take}
            fresh.update(fresh=True,take_offset=last_number,source_revision="-"+str(uuid.uuid4()))
            state["takes"][target]=fresh
        elif options.get("replacement"):
            candidate = options["replacement"]
            if not shot or shot["relation"]=="continue" or candidate["target"]!=target:
                raise Conflict("The replacement no longer matches the blocked shot.")
            image = candidate["image"]
            media.verify(image)
            assets = {k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
            scene = bible.scene_for({**project,"storyline":state["rows"]},state["shots"].index(shot))
            if not matching_references(image,shot,assets,project["style"],scene):
                raise Conflict("The replacement uses different bible references. Rebuild it from this cut.")
            # Keep the original cut immutable. The new job must still check the picture and video.
            state["takes"][target] = {"image":image,"references":reference_labels(image,assets),"take_offset":last_number,
                                      "audio":take.get("audio"),"fresh":True,"notes":take.get("notes","")}
        if reviewing_pair and options.get("notes") and not options.get("retake"):
            i=next(i for i,s in enumerate(state["shots"]) if s["id"]==target)
            side=(held_cut.get("second_look") or held_cut).get("decision")
            if (side in ("repair_exit","repair_entry") and i+1<len(state["shots"])
                    and all(state["takes"][s["id"]].get("video_pass") for s in state["shots"][i:i+2])):
                held_cut["repairs"]=0
                record_edit(state,i,held_cut["pair"],dict(decision="repair_exit" if side=="repair_exit" else "repair_entry",
                            connection=held_cut["connection"],correction=options["notes"]))
        if options.get("retake"):
            index = next(i for i,s in enumerate(state["shots"]) if s["id"]==target)
            state["takes"][target] = {"notes":options["notes"],"fresh":True}
            for following in state["shots"][index+1:]:
                if following["relation"] != "continue":
                    if following["relation"] == "cut":
                        state["takes"][following["id"]].pop("video_pass", None)
                    break
                state["takes"][following["id"]] = {"fresh":True}
    state.pop("blocked",None)
    return state


def retake_independent(state, target, digest, image_notes, motion_notes, reason):
    """At an exclusive checkpoint, withdraw one pass without changing the active render."""
    index = next((i for i,s in enumerate(state["shots"]) if s["id"]==target),None)
    if index is None or any(s["relation"]!="new_scene" for s in state["shots"][index:index+2]):
        raise Conflict("A linked shot requires a continuity retake.")
    take = state["takes"].get(target,{})
    if not take.get("video_pass") or take["video"]["sha256"]!=digest:
        raise Conflict("The selected take has changed.")
    review = next((r for r in reversed(state["reviews"]) if r["id"]==target and
                   r["stage"]=="video" and r["sha256"]==digest),None)
    if not review or review["decision"]!="pass":
        raise Conflict("Missing the original review for this take.")
    # Leave the old evidence and clip intact. Both render and review IDs
    # must change even when the new take uses the same model and timing.
    review["withdrawn"] = reason
    state["takes"][target] = {"fresh":True, "audio":take["audio"], "repair":image_notes,
                              "motion_fix":motion_notes, "source_revision":"-"+str(uuid.uuid4()),
                              "take_offset":review["attempt"], "after_step":bool(next(work_order(state),None))}


def retake_sequence(state, digests, reason):
    """Withdraw an entire continuity group at an exclusive saved checkpoint."""
    shots = state["shots"]
    indices = [i for i,s in enumerate(shots) if s["id"] in digests]
    if (not indices or len(indices)!=len(digests) or indices[-1]-indices[0]+1!=len(indices)
            or shots[indices[0]]["relation"]!="new_scene"
            or (indices[-1]+1<len(shots) and shots[indices[-1]+1]["relation"]!="new_scene")):
        raise Conflict("Select consecutive scenes including all linked continuations.")
    after_step = bool(next(work_order(state),None))
    changes = []
    for index in indices:
        target = shots[index]["id"]
        take = state["takes"].get(target,{})
        digest = digests[target]
        review = next((r for r in reversed(state["reviews"]) if r["id"]==target and
                       r["stage"]=="video" and r["sha256"]==digest),None)
        if (not take.get("video_pass") or take["video"]["sha256"]!=digest or
                not review or review["decision"]!="pass" or review.get("withdrawn")):
            raise Conflict("The selected take or review has changed.")
        changes.append((target,review,{"audio":take["audio"], "source_revision":"-"+str(uuid.uuid4()),
                                      "take_offset":review["attempt"], "after_step":after_step,
                                      "authored_start_only":True}))
    for target,review,replacement in changes:
        review["withdrawn"] = reason
        state["takes"][target] = replacement


def retake_continuation(state,index,pair,reason):
    """Retake a terminal continuation without spending or changing its approved source."""
    shots = state["shots"]
    if not 0<index<len(shots) or shots[index]["relation"]!="continue" or (
            index+1<len(shots) and shots[index+1]["relation"]!="new_scene"):
        raise Conflict("Only a terminal continuation can be replaced independently.")
    left,right = shots[index-1:index+1]
    source,old = [state["takes"][s["id"]] for s in (left,right)]
    if not source.get("video_pass") or not old.get("video_pass") or pair!=[
            source["video"]["sha256"],old["video"]["sha256"]]:
        raise Conflict("The reviewed continuation changed.")
    rows = [r for r in state["reviews"] if r["stage"]=="video" and r["id"]==right["id"]]
    review = next((r for r in reversed(rows) if r.get("sha256")==pair[1] and
                   not r.get("withdrawn") and r["decision"]=="pass"),None)
    if not review:
        raise Conflict("The original review is missing.")
    cue = take_flow.direction(state,index)
    fix = cue["cue"]+" "+cue["action"]
    replacement = {k:old[k] for k in ("audio","notes","composition_reference","body_restage") if k in old}
    replacement.update(fresh=True,priority=True,protected_source=pair[0],source_revision="-"+str(uuid.uuid4()),motion_fix=fix.strip() or take_flow.CARRY,
                       take_offset=max(r["attempt"] for r in rows),after_step=bool(next(work_order(state),None)))
    if old.get("image_pass") and old.get("image"):
        replacement.update(image=old["image"],image_pass=True,references=old.get("references",[]))
    review["withdrawn"] = reason
    state["takes"][right["id"]] = replacement
    for key in (left["id"],right["id"]):
        prior = state.get("edits",{}).pop(key,None)
        if prior:
            state.setdefault("continuation_history",[]).append({"shot":key,"prior":prior,"reason":reason})


def record_edit(state, index, pair, result):
    """Give each boundary one automatic repair, including after a restart."""
    shots, takes = state["shots"],state["takes"]
    left,right = shots[index:index+2]
    if [takes[s["id"]]["video"]["sha256"] for s in (left,right)]!=pair:
        raise Conflict("The reviewed cut changed.")
    edits = state.setdefault("edits",{})
    if (takes[right["id"]].get("protected_source")==pair[0] and
            result["decision"] in ("repair_entry","repair_exit")):
        flow = take_flow.direction(state,index+1)
        result = {**result,"decision":"repair_entry","motion_reset":True,
                  "correction":flow["cue"]+" "+flow["action"]}
    attempts = edits.get(left["id"],{}).get("repairs",0)
    history = edits.get(left["id"],{}).get("history",[])
    record = {**result,"pair":pair,"next":right["id"],"repairs":attempts,"history":history}
    edits[left["id"]] = record
    if result["decision"]=="pass":
        return
    protected=takes[left["id"]].get("selected_clip")==pair[0] or takes[right["id"]].get("selected_clip")==pair[1]
    if attempts>=1 or result["decision"]=="uncertain" or (protected and (
            result["decision"]=="repair_exit" or right.get("relation")=="continue"
            or takes[right["id"]].get("selected_clip")==pair[1])):
        record["held"] = True
        return
    start = index+int(result["decision"]=="repair_entry")
    if shots[start]["relation"]=="continue" and start==index+1 and not result.get("motion_reset"):
        start = index  # A continuation inherits its opening from the outgoing take.
    for n in range(start,len(shots)):
        if n>start and shots[n]["relation"]=="new_scene":
            break
        key = shots[n]["id"]
        old = takes.get(key,{})
        if not old.get("video_pass"):
            break
        digest = old["video"]["sha256"]
        reviews = [r for r in state["reviews"] if r["id"]==key and r["stage"]=="video"]
        for review in reversed(reviews):
            if review["sha256"]==digest and not review.get("withdrawn"):
                review["withdrawn"] = "Edit continuity. "+result["connection"]
                break
        updated = {"audio":old["audio"],"source_revision":"-"+str(uuid.uuid4()),
                   "take_offset":max((r["attempt"] for r in reviews),default=0),"fresh":True}
        for key_to_keep in ("composition_reference","notes","body_restage","protected_source"):
            if key_to_keep in old:
                updated[key_to_keep] = old[key_to_keep]
        if n==start:
            fix = str(result.get("correction") or edit_continuity.direction(shots,start))[:360]
            fault = "edit_exit" if start==index else "edit_entry"
            updated["preserve"] = staging.preserve(old,{"checks":{fault:"fail"}})
            history.append({"pair":pair,"shot":key,"finding":result["connection"],"correction":fix})
            if (start==index or result.get("motion_reset")) and old.get("image_pass"):
                updated.update(image=old["image"],image_pass=True,references=old.get("references",[]))
            updated.update(repair=fix,motion_fix=fix)
        takes[key] = updated
    record["repairs"] = attempts+1


def hand_plan(shot,assets,physical,previous):
    cast = dict.fromkeys(shot["incoming"]["cast"]+shot["outgoing"]["cast"])
    actors = {k:assets[k]["name"] for k in cast if k in assets and not shot_conditioning.nonhuman(assets[k])
              and not (physical.get("wall") and assets[k].get("form")=="shadow")}
    return hand_continuity.resolve(shot,actors,physical,previous)


def scan_take(engine,job,project,index,take,previous=None,recheck=False):
    """Review the actual final render, including any optical transition, before a pass."""
    shot = project["shots"][index]
    video = take["video"]
    if frame_review.passed(video):
        return video["frame_review"]
    assets = {k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
    scene = bible.scene_for(project,index)
    people = shot_conditioning.required_people(shot,assets)
    policy = face_visibility.resolve(shot,assets,people,scene,project,index)
    physical = edit_continuity.physical_plan(project,index,assets,scene)
    spec = {"id":shot["id"],"opening":shot["image_prompt"][:600],
            "movement":edit_continuity.local_instruction(shot["motion_prompt"].replace(take_flow.OLD,take_flow.CARRY))[:900],
            "cast":[assets[k]["name"] for k in dict.fromkeys(shot["incoming"]["cast"]+shot["outgoing"]["cast"])],
            "visibility":face_visibility.direction(policy,True),"physical":physical,
            "hands":hand_plan(shot,assets,physical,previous),"incidental_faces":True}
    height=shot_conditioning.relative_height({**shot,"face_policy":policy},assets)
    if height:
        spec["relative_height"]=height
    tracks={k:assets[k]["name"] for k in people if assets[k].get("images")
            and assets[k].get("form")!="shadow"
            and not (k in policy and face_visibility.stage(policy[k],True) in face_visibility.CONCEALED)}
    if shot_conditioning.rear_view(shot):
        hidden={k:assets[k]["name"] for k in people if policy.get(k,{}).get("mode")=="hidden"
                and any(r.get("role") in ("identity_photo","face_closeup") for r in assets[k].get("images",[]))}
        if hidden:
            spec["rear_only"]=list(hidden)
            tracks.update(hidden)
    if tracks and (policy or not visual_review.hidden_face(shot)):
        spec["face_tracks"]=tracks
    if take.get("shooting_plan"):
        spec["planned_motion"] = {k:take["shooting_plan"][k] for k in ("camera_move","axis","movement","exit")}
    node = child(job,"frame-review-"+shot["id"])
    if len(spec["hands"].get("actors",{}))>1:
        node["hand_appearance"]={key:dict(name=name,**{
            field:str((assets[key].get("design_spec") or {}).get(field,""))[:110]
            for field in ("hair","outfit")}) for key,name in spec["hands"]["actors"].items()}
    if spec.get("face_tracks"):
        node["face_portraits"]={
            key:next((r for role in ("identity_photo","face_closeup") for r in assets[key]["images"]
                      if r.get("role")==role),assets[key]["images"][0]) for key in tracks}
    if recheck:
        node["recheck"] = True
    result = engine.review_all_frames(node,video,spec)
    video["frame_review"] = result
    if not result.get("flagged") and not frame_review.passed(video):
        raise ValueError("Incomplete frame review. Approval blocked.")
    return result


def review_candidate(engine,job,shot,project,take,family,previous,scan):
    if scan and scan.get("confirm"):
        job = child(job,"context-"+contracts.digest([scan,shot]))
    if scan and scan["flagged"] and not scan.get("confirm"):
        outcome = frame_review.failure(scan)
    else:
        outcome = check_take(engine,job,shot,project,take,family,previous)
        if family=="image" and take["image"].get("profile_holds"):
            from . import profile_casting
            profile_casting.enforce_dispute(take["image"],project["assets"],outcome)
    if scan and "incidental_face" in scan.get("issues",{}):
        status="fail" if any(r["status"]=="distorted" for r in scan["incidental_review"]) else "uncertain"
        outcome["checks"]["incidental_face"]=status
        if status=="fail":
            outcome["decision"]="repair"
        elif outcome["decision"]=="pass" or set(scan["issues"])=={"incidental_face"} and not scan.get("confirm"):
            outcome["decision"]="uncertain"
            if outcome["checks"].get("frame_continuity")=="fail":
                outcome["checks"]["frame_continuity"]="uncertain"
        if scan.get("confirm"):
            outcome["evidence"]=(outcome.get("evidence","")+" "+scan["evidence"]).strip()
            outcome["correction"]=(outcome.get("correction","")+" "+face_tracking.EXTRA_FIX).strip()
    if family=="video" and scan and scan.get("face_tracks"):
        assets = {k:project["assets"][k]["approved"] for k in scan["face_tracks"]}
        approved={**shot.get("earlier_faces",{}),**face_tracking.appearances(take)}
        track_job=child(job,"compare-faces")
        if shot.get("portrait_views"):
            track_job["portrait_views"]=shot["portrait_views"]
        comparison = face_tracking.compare(engine,track_job,take["video"],scan,assets,approved)
        face_tracking.combine(outcome,comparison)
    return frame_review.settle(scan,outcome) if scan else outcome


def review_direction(state,index,assets=None):
    shot = state["shots"][index]
    entry,lead,exit_cue = edit_continuity.boundary_cues(state,index)
    arrival = bool(entry and index and state.get("edit_plans",{}).get(state["shots"][index-1]["id"],{}).get("kind")=="arrival")
    result = {**shot,"edit_entry":entry,"edit_lead":lead,"edit_exit":exit_cue,"arrival_entry":arrival}
    if state.get("portrait_views"):
        result["portrait_views"]={k:v for k,v in state["portrait_views"].items() if k in shot.get("asset_ids",[])}
    if assets:
        result["prop_context"]=visual_review.prop_context(state,index,assets)
        earlier=face_tracking.earlier_faces(state,index,assets)
        if earlier:
            result["earlier_faces"]=earlier
    if index and edit_continuity.rain_carry(state["shots"][index-1],shot):
        result["rain_carry"]=True
        source=state.get("takes",{}).get(state["shots"][index-1]["id"],{})
        if source.get("video_pass") and source["video"].get("review_frames"):
            result["weather_reference"]=source["video"]["review_frames"][-1]
    if state.get("production_bible"):
        result["production_bible"] = production_bible.context(state,index)
    flow = take_flow.direction(state,index)
    if flow:
        result["single_take"] = flow
        result["motion_prompt"] = result["motion_prompt"].replace(take_flow.OLD,take_flow.CARRY)
    if exit_cue:
        result["scene_plan"] = copy.deepcopy(shot.get("scene_plan") or {})
        edit_continuity.stage_exit(result,edit_continuity.arrival_cues(state["shots"],index)[1],render=False)
    return opening_review.directed(result,state.get("takes",{}).get(shot["id"],{}).get("notes"))


def withdraw_frame_failure(state,index,report):
    """Preserve the old review and audio. Rebuild the affected take and its linked dependents."""
    for n in range(index,len(state["shots"])):
        shot = state["shots"][n]
        if n>index and shot["relation"]=="new_scene":
            break
        key = shot["id"]
        old = state["takes"].get(key,{})
        if not old.get("video_pass"):
            break
        reviews = [r for r in state["reviews"] if r["id"]==key and r["stage"]=="video"]
        for row in reversed(reviews):
            if row["sha256"]==old["video"]["sha256"] and not row.get("withdrawn"):
                row["withdrawn"] = report["evidence"] if n==index else "Upstream frame review requires a new linked take."
                if n==index:
                    row["frame_review"] = report
                break
        new = {k:old[k] for k in ("audio","notes","body_restage","composition_reference") if k in old}
        new.update(fresh=True,source_revision="-"+str(uuid.uuid4()),
                   take_offset=max((r["attempt"] for r in reviews),default=0))
        if n==index:
            new.update(repair=report["correction"],motion_fix=report["correction"])
            new["preserve"] = staging.preserve(old,frame_review.failure(report))
            if not report.get("opening_fault",1 in report["flagged"]) and old.get("image_pass"):
                new.update(image=old["image"],image_pass=True,references=old.get("references",[]))
        state["takes"][key] = new


def work_order(state):
    """A deferred scene blocks its own continuations and cuts, never a new scene."""
    if state.get("batch"):
        ready = {shot["id"]:(i,shot) for i,shot,t in dispatch.ready(state) if not t.get("deferred")}
        for key in state["batch"]:
            if key in ready:
                yield ready[key]
        return
    if state.get("sequence_size"):
        for index,shot,take in dispatch.ready(state):
            if not take.get("deferred"):
                yield index,shot
        return
    blocked = False
    for index,shot in enumerate(state["shots"]):
        if shot["relation"]=="new_scene" and not edit_continuity.waits_for_exit(state,index):
            blocked = False
        take = state["takes"].get(shot["id"],{})
        if take.get("deferred") or take.get("hold") or take.get("after_step"):
            blocked = True
        if not blocked and not take.get("video_pass"):
            yield index,shot


def regenerate_guides(studio,job,target,*,after_prompt=None):
    """Create independent alternatives. Never edit the selected stills or a submitted video."""
    from . import guide_detail
    folder=studio.engine.directory(job)
    state=json.loads((folder/"cut.json").read_bytes())
    index=next((i for i,s in enumerate(state["shots"]) if s["id"]==target),None)
    if index is None or index+1>=len(state["shots"]) or not handoff.active_exit(state,index):
        raise ValueError("There is no current reviewed camera destination for this shot.")
    take=state["takes"][target]
    task=child(job,"guide-detail-"+target,"shot_image",target)
    worker=copy.copy(studio)
    worker.engine=copy.copy(studio.engine)
    worker.engine.client=copy.copy(studio.engine.client)
    worker.engine.client.director_run=True
    result=guide_detail.render(worker,task,target,take,after_prompt=after_prompt)
    atomic_write_json(folder/("guides-"+contracts.digest(target)+".json"),result)
    return result


def guide_references(directory,key,take):
    """Only display a complete pair for the exact original opening and camera target."""
    if not take.get("image_pass") or not take.get("exit_plan",{}).get("guide"):
        return []
    path=directory/("guides-"+contracts.digest(key)+".json")
    if not path.is_file():
        return []
    try:
        record=json.loads(path.read_bytes())
        if record["id"]!=key or record["status"]!="candidate":
            return []
        refs=[]
        for side,label,source in (("opening","Opening",take["image"]),("gatepost","Ending",take["exit_plan"]["guide"])):
            image=record["images"][side]
            if image["reference"]!=source["sha256"] or not Path(image["path"]).is_file():
                return []
            refs.append(dict(path=image["path"],name=label+" · "+" × ".join(map(str,image["size"])),role="detail candidate"))
        return refs
    except (ValueError,KeyError,TypeError,OSError):
        return []


def screening(directory, job):
    """Read the atomic cut without exposing the full production snapshot."""
    checkpoint = directory / "cut.json"
    session = {k:job.get(k) for k in ("id","status","error","progress")}
    session.update(clips=[], images=[], saved=False)
    if not checkpoint.exists():
        return session
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    takes = state["takes"]
    session.update(saved=True, passed=sum(bool(t.get("video_pass")) for t in takes.values()),
                   total=len(state["shots"] or state["rows"]))
    session["sequence"]=dispatch.sequence_status(state)
    session["portrait_views"]={key:{angle:{field:item.get(field) for field in ("path","source","status","side")}
                                      for angle,item in pair.items()}
                               for key,pair in state.get("portrait_views",{}).items()}
    from . import profile_casting
    session["profile_comparisons"]=profile_casting.screening(state.get("profile_comparisons",{}))
    session["held_profiles"]=profile_casting.held_profiles(state)
    session["production_bible"] = state.get("production_bible",{})
    audit=state.get("face_audit") or {}
    session["face_flags"]={k:v["evidence"] for k,v in audit.get("results",{}).items() if v["status"]=="flag"}
    session["plan_adaptations"] = state.get("plan_adaptations",[])
    session["batch"] = [{"id":key,"phase":("Continue video" if (takes.get(key,{}).get("video") or {}).get("pending_tail")
                                          else "SDXL repair" if (takes.get(key,{}).get("image") or {}).get("pending_repair")
                                          else "Qwen edit" if (takes.get(key,{}).get("image") or {}).get("pending_edit")
                                          else ("Planning","Render","Review")[dispatch.phase(takes.get(key,{}))]),
                         "repair":bool(takes.get(key,{}).get("recovery") or takes.get(key,{}).get("priority"))}
                        for key in state.get("batch",[])]
    session["plans"] = {}
    for index,shot in enumerate(state["shots"]):
        row = state["rows"][index] if index<len(state["rows"]) else {}
        s_num, s_ext = plan_doctor.scene_identity(shot, row, index)
        s_label = shot.get("scene_label") or row.get("scene_label") or plan_doctor.scene_label(s_num, s_ext)
        session["plans"][shot["id"]] = {**(shot.get("scene_plan") or row.get("scene_plan") or {}),
            "film_skills":film_skills.select(shot),"duration":shot["duration"],"lyrics":row.get("lyric_text",""),"summary":row.get("summary",""),
            "scene_number":s_num,"extension_index":s_ext,"scene_label":s_label,
            "scene_parts":shot.get("scene_parts") or row.get("scene_parts") or (row.get("scene_bible") or {}).get("parts") or 1}
    media_dir=directory.parent.parent/"media"
    def saved_path(digest,stage):
        if not isinstance(digest,str) or not re.fullmatch("[0-9a-f]{64}",digest):
            return None
        for ext in ((".mp4",) if stage=="video" else (".png",".jpg")):
            path=media_dir/(digest+ext)
            if path.is_file():
                return str(path)
        return None

    lighting=dict(lantern_transition.roles(state))
    for order,r in enumerate(state["reviews"]):
        stage=r["stage"]
        if stage not in ("image","video"):
            continue
        path=saved_path(r.get("sha256"),stage)
        if not path:
            continue
        entry={k:r.get(k) for k in ("id","attempt","decision","evidence","correction","applied_correction","references","blocking","preserved","panel")}
        entry.update(path=path,order=order,earlier=bool(r.get("superseded_by_split") or r.get("superseded_by_direction")))
        if r.get("withdrawn"):
            entry.update(earlier=True,decision="repair",evidence=r["withdrawn"])
        if stage=="video":
            # Never substitute a newer retake's guide for an older clip.
            take=takes.get(r["id"],{})
            if r["decision"]=="pass" and (take.get("video") or {}).get("sha256")==r["sha256"]:
                presentation=lantern_transition.presentation(take,lighting.get(r["id"]))
                if presentation.get("source")==r["sha256"]:
                    entry["path"]=presentation["path"]
            guide=r.get("guide_sha256")
            if not guide and (take.get("video") or {}).get("sha256")==r["sha256"]:
                guide=(take.get("image") or {}).get("sha256")
            entry.update(caption=r.get("caption"),video_model=r.get("video_model"),starting_image=saved_path(guide,"image"),
                         tail_repairs=r.get("tail_repairs"),ending_image=r.get("ending_image"))
            session["clips"].append(entry)
        else:
            entry.update(caption=r.get("caption",""),flux_profile=r.get("flux_profile"),
                         flux2_touch=r.get("flux2_touch"),raw_image=saved_path((r.get("flux2_touch") or {}).get("source"),"image"),
                         still_profile=r.get("still_profile"),
                         qwen_edit=r.get("qwen_edit"),edit_notice=r.get("edit_notice"),
                         local_repair=r.get("local_repair"),repair_history=r.get("repair_history"),
                         portrait_comparison=r.get("portrait_comparison"),
                         opening_selection=r.get("opening_selection"),
                         evidence_rechecks=r.get("evidence_rechecks"),
                         original_image=saved_path((r.get("local_repair") or r.get("qwen_edit") or {}).get("source"),"image"))
            if entry.get("opening_selection"):
                entry["opening_options"]=[dict(option,path=saved_path(option.get("sha256"),"image"))
                                          for option in entry["opening_selection"]["options"]]
            session["images"].append(entry)
    session["deferred"] = [key for key,t in takes.items() if t.get("deferred") or t.get("hold")]
    for _,shot in work_order(state):
        target = shot["id"]
        take = takes.get(target, {})
        if take.get("video_pass"):
            continue
        session["target"] = target
        session["blocking"] = take.get("shooting_plan") or take.get("blocking")
        if take.get("image"):
            session["still"] = take["image"]["path"]
        break
    # All rendered members of a batch can be inspected while another one is being reviewed.
    pending=[]
    for target,take in takes.items():
        if take.get("video_pass"):
            continue
        stage="video" if take.get("video") else "image"
        item=take.get(stage)
        if not item or take.get(stage+"_pass") or not Path(item["path"]).is_file():
            continue
        if take.get("hold") and any(r.get("id")==target and r.get("stage")==stage and r.get("sha256")==item.get("sha256")
                                    for r in state["reviews"]):
            continue
        entry=dict(id=target,path=item["path"],decision="pending",references=take.get("references",[]),
                   blocking=take.get("shooting_plan") or take.get("blocking"),
                   attempt=take.get("take_offset",0)+take.get("attempts",{}).get(stage,0)+(4 if take.get("recovery") else 1))
        if stage=="video":
            entry.update(caption=item.get("render_prompt",""),video_model=item.get("video_model"),
                         tail_repairs=item.get("tail_repairs"),pending_tail=item.get("pending_tail"),
                         starting_image=(take.get("image") or {}).get("path"))
            guide=take.get("exit_plan",{}).get("guide") or {}
            if guide and guide["sha256"] in (item.get("landing_sha256"),item.get("pending_tail",{}).get("approach")):
                entry["ending_image"]=guide.get("path")
        else:
            entry.update(caption=item.get("render_prompt",""),flux_profile=item.get("flux_profile"),
                         flux2_touch=item.get("flux2_touch"),raw_image=saved_path((item.get("flux2_touch") or {}).get("source"),"image"),
                         still_profile=item.get("still_profile"),
                         qwen_edit=item.get("qwen_edit"),edit_notice=item.get("edit_notice"),
                         editing=bool(item.get("pending_edit")),
                         repairing=(item.get("pending_repair") or {}).get("kind"),local_repair=item.get("local_repair"),
                         repair_history=item.get("repair_history"),
                         original_image=saved_path((item.get("local_repair") or item.get("qwen_edit") or {}).get("source"),"image"))
        pending.append((stage,entry))
    pending.sort(key=lambda pair:pair[1]["id"]==session.get("target"))
    for order,(stage,entry) in enumerate(pending,len(state["reviews"])):
        entry["order"]=order
        session["clips" if stage=="video" else "images"].append(entry)
    # A review records the verdict at the time. The selected media in the cut
    # determines which verdict is current, even after rolling back a repair.
    for stage,entries in (("image",session["images"]),("video",session["clips"])):
        seen=set()
        for entry in reversed(entries):
            if entry.get("earlier"):
                continue
            key=entry["id"]
            take=takes.get(key,{})
            selected=take.get(stage) or {}
            if entry["order"]<len(state["reviews"]):
                review=state["reviews"][entry["order"]]
                if selected and review["sha256"]!=selected.get("sha256"):
                    entry["earlier"]=True
                    continue
                # With no selection, show the latest failure only while its guide is still relevant.
                guide=review.get("guide_sha256") if stage=="video" and not selected else None
                outdated=guide and take.get("image") and guide!=take["image"].get("sha256")
                stale_pass=entry["decision"]=="pass" and not (selected and take.get(stage+"_pass"))
                entry["earlier"]=bool(key in seen or outdated or stale_pass)
            seen.add(key)
    for clip in session["clips"]:
        take=takes.get(clip["id"],{})
        if clip.get("references") is None:
            clip["references"] = take.get("references",[])
        if not clip.get("earlier") and clip.get("starting_image")== (take.get("image") or {}).get("path"):
            clip["references"]=[*clip["references"],*guide_references(directory,clip["id"],take)]
    for entry in session["images"]:
        if entry.get("earlier"):
            continue
        item=takes.get(entry["id"],{})
        if (item.get("image") or {}).get("path")!=entry.get("path"):
            continue
        entry["references"]=list(entry.get("references") or [])
        for ref in item.get("references",[]):
            for pair in state.get("portrait_views",{}).values():
                for angle,view in pair.items():
                    if (view.get("status")=="verified" and ref.get("path")
                            and Path(ref["path"]).stem==view.get("source") and Path(view["path"]).is_file()):
                        entry["references"].append(dict(name=ref.get("name"),role=angle.replace("_"," "),path=view["path"]))
        if item.get("movement_reference"):
            entry["movement_frames"]=[n for n,_ in item["movement_reference"]["marks"]]
    session["references"] = takes.get(session.get("target"),{}).get("references",[])
    return session


def run(studio, job):
    project = job["payload"]["snapshot"]
    live = studio.store.get(project["id"])
    if live["paused"]:
        with studio.store.connect() as db:
            db.execute("UPDATE jobs SET status='queued' WHERE id=? AND status='running'", (job["id"],))
        raise Pending("Paused between director steps.")
    if basis(live) != job["payload"]["basis"]:
        raise Conflict("Production changed while directing. Start a fresh cut.")
    if project.get("shadow_designs"):
        project = shadow_projection.with_designs(project)
    directory = studio.engine.directory(job)
    checkpoint = directory/"cut.json"
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else start(studio.engine, job, project)
    if not checkpoint.exists():
        atomic_write_json(str(checkpoint), state)
    worker = copy.copy(studio)
    worker.engine = copy.copy(studio.engine)
    engine = worker.engine
    if hasattr(engine,"client"):
        engine.client = copy.copy(engine.client)
        engine.client.director_run = True
        engine.client.recovery_id = job.get("remote_id")
    engine.config = copy.deepcopy(getattr(engine, "config", {}))
    for family, model in state["models"].items():
        if family == "planner":
            engine.config["llm_model"] = model
        else:
            engine.config[family].update(model)
    project = {**project, "director_seconds":state["seconds"], "storyline":state["rows"], "shots":state["shots"]}
    total = len(state["rows"] or state["shots"] or storyline.timeline(project))
    completed = sum(bool(t.get("video_pass")) for t in state["takes"].values())

    def progress(stage):
        atomic_write_json(str(directory/"planning_progress.json"),
                          {"stage":stage, "completed_shots":completed, "total_shots":total})

    def advance():
        for item in state["takes"].values():
            item.pop("after_step",None)
        atomic_write_json(str(checkpoint), state)
        raise Pending("Director checkpoint saved.")

    def exhausted(target, family, reason):
        # Only quality failures are deferrable. Model, media and infrastructure
        # errors still stop immediately. One recovery pass per blocked shot.
        item = state["takes"][target]
        if not any(s["relation"]=="new_scene" for s in state["shots"][1:]) and not getattr(engine,"auto_recovery",False):
            raise ValueError(reason)
        field = "hold" if item.get("recovery") else "deferred"
        item[field] = {"family":family, "reason":reason}
        progress(target+" · saved for "+("review" if field=="hold" else "automatic repair"))
        advance()

    def summary(message):
        return {"basis":job["payload"]["basis"], "job":job["id"], "message":message,
                "sequence_size":state.get("sequence_size",0),
                "studio_credit":True,
                "credit_language":job["payload"]["options"].get("credit_language","auto"),
                "brief":state["brief"], "direction":state.get("direction"), "completed":completed,
                "total":total, "models":state["models"], "reviews":state["reviews"], "edits":state.get("edits",{}),
                "observations":state.get("observations",{}),"production_bible":state.get("production_bible",{}),
                "plan_adaptations":state.get("plan_adaptations",[])}

    family, target = "planner", ""
    def prepare_selected(item, shot, project, index):
        # dispatch.group previews several candidates on copies. Only selected
        # copies survive, and only the actual worker may invoke the planner.
        deferred = state["takes"][shot["id"]]["deferred"]
        prepare_recovery(item, shot, project, index, state)
        if getattr(engine, "refines_failed_plans", False) is True:
            item["pending_recovery"] = deferred.get("family", "video")

    try:
        # A music Bible fixes the timeline and action, not every production choice.
        # Complete it before reading pictures or rendering. Never replan live takes.
        if getattr(engine,"expands_scene_plans",False) is True and not state["takes"]:
            if (not state["shots"] and not state["rows"] and project["mode"]=="music"
                    and scene_music.fully_directed(storyline.timeline(project))):
                progress("Arranging Bible scenes against the song and lyrics")
                arranged = storyline.generate(engine,child(job,"outline"),project)
                state["rows"] = arranged["storyline"]
                state["shots"] = studio.initialize_shots(arranged["arranged_shots"])
                advance()
            if state["shots"] and scene_expansion.step(engine,child(job,"scene-details"),project,state,progress):
                advance()
        project["assets"] = copy.deepcopy(project["assets"])
        production_bible.bind_performers(state, project)
        if project.get("bible"):
            project["bible"] = copy.deepcopy(project["bible"])
            observations = state.setdefault("observations",{})
            for key,asset in project["assets"].items():
                approved = asset["approved"]
                photos = [i for i in approved["images"] if i.get("source")=="bible"]
                if not photos:
                    continue
                if key not in observations:
                    progress("Reading references · "+asset["name"])
                    observations[key] = engine.describe_reference(child(job,"read-"+key),asset["name"],asset["kind"],photos)
                    advance()
                approved["description"] += " Visible reference details (written direction takes priority): "+observations[key]
            for number,scene in project["bible"]["scenes"].items():
                key = "scene_"+number
                if not scene.get("image"):
                    continue
                if key not in observations:
                    progress("Reading scene · "+scene["name"])
                    observations[key] = engine.describe_reference(child(job,key),scene["name"],"scene",[scene["image"]])
                    advance()
                scene["fields"]["visible_composition"] = observations[key]
        if not state.get("direction"):
            progress("Directing the story arc")
            state["direction"] = treatment(engine, child(job,"treatment"), project, state["brief"])
            advance()
        project["film_direction"] = {**state["direction"], "brief":state["brief"]}
        if not state["rows"] and not state["shots"]:
            progress("Planning story beats")
            state["rows"] = storyline.generate(engine, child(job,"outline"), project)["storyline"]
            advance()
        if len(state["shots"]) < len(state["rows"]):
            progress("Blocking scenes and writing shots")
            result = storyline.detailed(engine, child(job,"details"), project)
            shots = studio.initialize_shots(result["shots"])
            state["shots"] += shots[len(state["shots"]):]
            advance()
        if getattr(engine,"refines_failed_plans",False) is True and state["shots"] and not state["takes"]:
            if plan_doctor.audit_before_render(engine, child(job,"plan-audit"), project, state, progress):
                advance()
        studio.validate_voice_and_mode(project)
        if project["mode"] == "music":
            length = sum(s["duration"] for s in project["shots"])
            if abs(length-project["music"]["prepared"]["analysis"]["duration"]) > 0.05:
                raise ValueError("The plan must cover the entire music track. Replan against its timing.")
        ordered=bool(state.get("sequence_size"))
        if ordered:
            state["sequence_reviews"]=hasattr(engine,"review_cut")
        end=dispatch.sequence_end(state)
        scope={s["id"] for s in state["shots"][:end]}
        def screen_cut(index,pair):
            nonlocal family,target
            left,right = state["shots"][index:index+2]
            family, target = "video",left["id"]
            prior = state.get("edits",{}).get(target,{})
            if prior.get("pair")==pair and prior.get("held"):
                if not ordered:
                    return
                if prior.get("second_look"):
                    return  # Other independent setups in this group can still run.
            progress(f"Reviewing cut · {target} → {right['id']}")
            version="edit-gaze-v1-" if edit_continuity.kind(left,right)=="eyeline match" else "edit-v4-"
            if bridge:=edit_continuity.camera_link(state,index):
                version="edit-path-"+contracts.digest(bridge)+"-"
            replay=prior.get("pair")==pair and prior.get("held")
            node = child(job,version+target+"-"+"-".join(pair)+("-second-look" if replay else ""))
            result = edit_continuity.review(engine,node,state,index,second_look=True) if replay else edit_continuity.review(engine,node,state,index)
            if (ordered and not replay and result.get("decision")!="pass"
                    and hasattr(type(engine),"survey_opening")):
                other=child(job,version+target+"-"+"-".join(pair)+"-second-look")
                check=edit_continuity.review(engine,other,state,index,second_look=True)
                check["second_look"]={k:result.get(k) for k in ("decision","connection","correction")}
                if check.get("decision")!=result.get("decision") and result.get("decision")!="uncertain":
                    # Do not select a side for a redraw on incompatible diagnoses.
                    check["decision"]="uncertain"
                result=check
            if replay:
                # The exact pair already used its repair budget. A dispute may clear it or stop for review.
                result["second_look"]={k:prior.get(k) for k in ("decision","connection","correction")}
                if result["decision"]!="pass":
                    result["decision"]="uncertain"
            record_edit(state,index,pair,result)
            advance()

        def audit_approved():
            # An older checkpoint may have approved a sparse sample. In sequence
            # mode verify the actual predecessor before depending on that take.
            nonlocal family,target
            if getattr(engine,"scans_every_frame",False) is not True:
                return
            for index,shot in enumerate(state["shots"][:end]):
                target = shot["id"]
                item = state["takes"].get(target,{})
                if not item.get("video_pass") or frame_review.passed(item["video"]):
                    continue
                if item.get("selected_clip") and item["selected_clip"]==item["video"]["sha256"]:
                    # A user-selected master has explicit approval, never invent a frame scan.
                    media.verify(item["video"])
                    continue
                if item["video"].get("black_hold") and black_hold.requested(state,index):
                    continue  # Full-frame pixel verification runs again before titles.
                family = "video"
                progress(target+" · auditing previously approved video")
                previous = state["takes"].get(state["shots"][index-1]["id"],{}).get("video") if index and not edit_continuity.separate_timeline(state,index) else None
                scan = scan_take(engine,job,project,index,item,previous)
                if scan.get("confirm") or (scan["flagged"] and scan.get("face_tracks")):
                    outcome = review_candidate(engine,child(job,"audit-"+target),review_direction(state,index,project["assets"]),
                                               project,item,"video",previous,scan)
                    if outcome["decision"]!="pass":
                        scan.update(evidence=outcome["evidence"],correction=repair_direction(shot,outcome))
                if scan["flagged"]:
                    withdraw_frame_failure(state,index,scan)
                else:
                    for row in reversed(state["reviews"]):
                        if row["id"]==target and row["sha256"]==item["video"]["sha256"]:
                            row["frame_review"] = scan
                            break
                advance()

        if ordered and not any(t.get("after_step") for t in state["takes"].values()):
            audit_approved()
            if (getattr(engine,"plans_edits",False) is True and hasattr(type(engine),"survey_opening")
                    and handoff.remember(engine,state,end,directory/"edges")):
                progress("Saving the approved camera endings in the production Bible")
                advance()
        if (getattr(engine,"plans_edits",False) is True and hasattr(engine,"ffmpeg")
                and not any(t.get("after_step") for t in state["takes"].values())
                and lantern_transition.prepare(worker,child(job,"lantern-light"),state,end)):
            progress("Finishing the daylight fade and lantern reveal")
            advance()
        if ordered and hasattr(engine,"review_cut"):
            for index,pair in edit_continuity.pending(state):
                if index+1<end:
                    screen_cut(index,pair)
            state.pop("screen_next",None)
        if (ordered and getattr(engine,"plans_edits",False) is True and state.get("production_bible")
                and not job.get("remote_id") and hasattr(type(engine),"export")
                and (state.get("titles") or state.get("baked_titles"))):
            from . import credit_preview
            if credit_preview.prepare(worker,child(job,"opening-preview"),state,project):
                progress("Opening credits ready to watch")
                advance()
        if hasattr(engine,"review_cut") and state.get("screen_next"):
            for index,pair in edit_continuity.pending(state):
                if state["screen_next"] in (state["shots"][index]["id"],state["shots"][index+1]["id"]):
                    screen_cut(index,pair)
            state.pop("screen_next")
        if getattr(engine,"plans_edits",False) is True:
            edit_continuity.mark_chapters(state)
        if state.get("face_audit") and not any(t.get("after_step") for t in state["takes"].values()):
            from . import face_audit
            audit_key=face_audit.next_check(state)
            if audit_key and audit_key in scope:
                target,family=audit_key,"image"
                progress(target+" · rechecking approved opening faces and eyes")
                face_audit.check(engine,child(job,"face-audit-"+target),state,project,target)
                advance()
        if (getattr(engine,"plans_film_edit",False) is True and not state.get("batch")
                and not any(t.get("after_step") for t in state["takes"].values())
                and film_edit.step(engine,child(job,"film-map"),state,project,progress)):
            advance()
        if (getattr(engine,"scans_every_frame",False) is True and not job.get("remote_id")
                and not any(t.get("after_step") for t in state["takes"].values())):
            batch=state.get("batch") or []
            if not batch and job["payload"]["options"].get("resume"):
                profile=saved_review.held_profile(state,scope,project["assets"])
                if profile and hasattr(type(engine),"survey_opening"):
                    index,row=profile
                    target,family=row["id"],"image"
                    progress(target+" · checking the visible eye in the retained profile")
                    candidate=dict(state["takes"][target])
                    candidate.pop("hold")
                    probe=dict(checks={},findings={})
                    opening_review.check_eyes(engine,child(job,"profile-"+target+"-"+row["sha256"]),candidate["image"],probe,[])
                    row["profile_retry"]=probe
                    if probe["checks"]=={"opening_eyes_1":"pass"}:
                        result=dict(decision="pass",checks={**row["checks"],**probe["checks"]},
                                    findings={**row["findings"],**probe["findings"]},correction="",
                                    evidence=probe["findings"]["opening_eyes_1"])
                        apply_recheck(state,row,candidate,result,state["shots"][index])
                    else:
                        state["takes"][target]["hold"]["reason"]=probe["findings"].get("opening_eyes_1",row.get("evidence",""))[:450]
                    advance()
                for index,row in saved_review.held_tethers(state,scope):
                    target,family=row["id"],"image"
                    progress(target+" · tracing collar, span and fixed ring on the retained opening")
                    shot=review_direction(state,index,project["assets"])
                    candidate=dict(state["takes"][target])
                    candidate.pop("hold")
                    check=child(job,"held-tether-"+target+"-"+row["sha256"])
                    result=review_candidate(engine,check,shot,project,candidate,"image",None,None)
                    row["tether_revisited"]=True
                    if result["decision"]=="pass":
                        apply_recheck(state,row,candidate,result,shot)
                    else:
                        row["tether_recheck"]=result
                        state["takes"][target]["hold"]["reason"]=result.get("evidence","")[:450]
                    advance()
            latest=saved_review.review_queue(state,batch)
            for index,row in latest or (() if batch else saved_review.pending(state)):
                if row["id"] not in scope:
                    continue
                target,family = row["id"],row["stage"]
                item = state["takes"][target]
                progress(f"{target} · rechecking saved {family} take {row['attempt']} before rendering")
                node = child(job,f"{target}-{family}-{row['attempt']-1}")
                source = saved_review.original_direction(state,index,row)
                recorded = {**project,"shots":source["shots"]}
                try:
                    candidate = saved_review.restore(engine,worker.project_root(project["id"]),
                        directory.parent/node["id"],recorded,index,item,state["reviews"],row,latest=bool(latest))
                except (ValueError,OSError) as error:
                    row["review_version"] = saved_review.REVIEW_VERSION
                    row.setdefault("recheck",{})["unavailable"]=str(error)[:240]
                    advance()
                scan = scan_take(engine,job,recorded,index,candidate,recheck=True) if family=="video" else None
                shot = review_direction(source,index,recorded["assets"])
                key = f"recheck-v{saved_review.REVIEW_VERSION}-{target}-"+row["sha256"]
                previous = (state["takes"][state["shots"][index-1]["id"]]["video"]
                            if shot["relation"]=="cut" and index else None)
                result = review_candidate(engine,child(job,key),shot,recorded,candidate,family,previous,scan)
                if family=="image" and engine.config.get("image_quality",{}).get("peer"):
                    from . import review_panel,scene_logic
                    direction=scene_logic.direction(shot,bible.scene_for(recorded,index),False)
                    review_panel.revisit(engine,child(job,key),candidate,direction,row,result)
                apply_recheck(state,row,candidate,result,shot)
                advance()
        grouped = getattr(engine,"maps_production",False) is True and engine.config.get("director_batch",True)
        if (not state.get("batch") and hasattr(type(engine),"prepare_flux_caption")
                and not any(t.get("after_step") for t in state["takes"].values())):
            from . import still_models
            for held in state["shots"][:end]:
                item=state["takes"].get(held["id"],{})
                if ((item.get("hold") or {}).get("family")!="image" or item.get("model_recovery")
                        or held["relation"]!="new_scene"
                        or any(project["assets"][k].get("active_lora") for k in held["asset_ids"])):
                    continue
                assets={k:project["assets"][k]["approved"] for k in held["asset_ids"]}
                base=still_models.base_profile(engine,state,held,assets)
                if base:
                    profile=still_models.choose(engine,state,held,project["style"],base,assets)
                    if still_models.reopen(state,held,profile):
                        progress(held["id"]+" · retrying held opening with "+profile["name"])
                        advance()
        if grouped and not any(t.get("after_step") for t in state["takes"].values()):
            old_batch = state.get("batch",[])
            if dispatch.group(state,project,prepare_selected)!=old_batch:
                advance()
        for index, shot in work_order(state):
            target = shot["id"]
            take = state["takes"].setdefault(target, {})
            if take.get("video_pass"):
                continue
            if (ordered and getattr(engine,"plans_edits",False) is True and hasattr(type(engine),"survey_opening")
                    and not job.get("remote_id") and not any(t.get("after_step") for t in state["takes"].values())
                    and edit_continuity.can_inherit(state,index)
                    and handoff.consider(worker,child(job,"handoff-"+target),state,project,index)):
                if take.get("hold"):
                    dispatch.reviewed(state,target)
                progress(target+(" · checking the camera destination" if take.get("hold") else
                                 " · continuing from the approved ending" if state["shots"][index].get("filmed_entry") else
                                 " · preparing a destination still" if take.get("awaiting_destination") else
                                 " · the next angle needs its own opening"))
                advance()
            if (index and getattr(engine,"plans_edits",False) is True and not take.get("video")
                    and not take.get("awaiting_destination") and edit_continuity.needs_source(state,index)
                    and (edit_continuity.shared_surface(state["shots"][index-1],shot)
                         or (not bible.scene_for(project,index).get("image") and not take.get("protected_source")
                             and (not take.get("composition_reference") or take.get("surface_parent"))))
                    and edit_continuity.bind_surface(engine,state,index,directory/"edges")):
                progress(target+" · matching the preceding surface and camera")
                advance()
            if take.get("pending_recovery"):
                family = "planner"
                # A previous release may already have queued the Bible still for re-use.
                # Leave it in the Bible as a reference, and render a corrected opening.
                bible_still=bible.scene_for(project,index).get("image") or {}
                if (shot["relation"]!="continue" and not take.get("image_pass") and not take.get("video")
                        and bible_still.get("sha256") and bible_still["sha256"]==(take.get("image") or {}).get("sha256")
                        and repair_memory.rejected_opening({"checks":take.get("motion_checks",{})})):
                    failed=repair_memory.failures(state,target,"video")
                    if failed and repair_memory.rejected_opening(failed[-1]):
                        rebuild_guide(take,shot,failed[-1])
                        take["motion_fix"]=take["repair"]
                        take["source_revision"]="-restage-"+failed[-1]["sha256"][:16]
                        advance()
                assets = {k:project["assets"][k]["approved"] for k in shot["asset_ids"]
                          if project["assets"].get(k,{}).get("approved")}
                diagnosis = plan_doctor.diagnose_failures(state,index,assets,take["pending_recovery"])
                if diagnosis:
                    action = diagnosis["action"]
                    progress(f"{target} · revising failed {take['pending_recovery']} setup before recovery")
                    node = child(job,f"recover-{action}-{target}-{len(state['reviews'])}")
                    adapt = plan_doctor.split_shot if action=="split" else plan_doctor.enrich_shot
                    adapt(engine,node,project,state,index,diagnosis)
                take.pop("pending_recovery")
                advance()
            previous = state["takes"][project["shots"][index-1]["id"]]["video"] if index and shot["relation"]!="new_scene" else None
            if not take.get("audio"):
                family = "audio"
                progress(target+" · preparing soundtrack")
                take["audio"] = shot.get("audio") or worker.render_shot(child(job,target+"-audio","shot_audio",target),project,target)
                advance()
            if getattr(engine,"plans_edits",False) is True and black_hold.requested(state,index):
                family = "video"
                progress(target+" · checking every frame of the black background")
                node = child(job,target+"-black-hold","shot_video",target)
                video = black_hold.render(worker,node,shot,take)
                black_hold.install(state,index,video)
                advance()
            family = "video" if take.get("image_pass") else "image"
            if family=="video":
                face_tracking.restore(state,target)
            attempts = take.setdefault("attempts", {})
            attempt = attempts.get(family,0)
            recovery = take.get("recovery",False)
            limit = 2 if recovery else 3
            stage = f"{target} · "+("automatic repair · " if recovery else "")
            number = attempt+1+(3 if recovery else 0)
            node = child(job,f"{target}-{family}-{number-1}"+take.get("source_revision",""), "shot_"+family,target)
            if family=="image" and take.get("opening_pool"):
                pool=take["opening_pool"]
                items=pool["items"]
                if len(items)<pool["size"]:
                    progress(stage+f"opening option {len(items)+1} of {pool['size']}")
                    variant=child(job,"variant-"+target+"-"+items[0]["sha256"]+"-"+str(len(items)),"shot_image",target)
                    items.append(opening_candidates.variant(worker,variant,items[0]))
                else:
                    progress(stage+f"comparing {len(items)} opening options")
                    comparison,ranked=opening_candidates.rank(engine,child(job,"compare-"+node["id"]),state,index,items)
                    opening_candidates.select(take,comparison,ranked)
                advance()
            if family=="video" and (take.get("video") or {}).get("pending_tail"):
                tail=take["video"]["pending_tail"]
                if tail.get("face_patch"):
                    progress(stage+f"repairing the visible face at frame {tail['start']}")
                    patch_node=child(job,node["id"]+"-face-"+tail["source"],"shot_image",target)
                    try:
                        tail_repair.repair_face(worker,patch_node,tail)
                    except ValueError as error:
                        take["video"].pop("pending_tail")
                        take["video"]["tail_failed"]=str(error)[:220]
                        take["hold"]={"family":"video","reason":"Saved the approach for face repair. "+str(error)[:220]}
                        dispatch.reviewed(state,target)
                    advance()
                progress(stage+f"keeping frames 1–{tail['start']-1} · continuing at {tail['start']}")
                retry=child(job,node["id"]+"-tail-"+tail["source"]+"-"+str(len(take["video"].get("tail_repairs",[]))),"shot_video",target)
                try:
                    if tail.get("approach") and (index+1>=len(state["shots"]) or
                            (handoff.active_exit(state,index) or {}).get("sha256")!=tail["approach"]):
                        raise ValueError("The reviewed exit changed before continuation.")
                    take["video"]=tail_repair.finish(worker,retry,take,shot)
                except ValueError as error:
                    take["video"].pop("pending_tail")
                    take["video"]["tail_failed"]=str(error)[:220]
                advance()
            if family=="image" and (take.get("image") or {}).get("pending_repair"):
                original=take["image"]
                plan=original["pending_repair"]
                patch_node=child(job,node["id"]+"-patch-"+original["sha256"]+("-retry" if plan.get("retry") else ""),"shot_image",target)
                try:
                    if plan.get("method")=="portrait_comparison":
                        take["image"]=portrait_repair.step(worker,patch_node,original,lambda text:progress(stage+text))
                    else:
                        progress(stage+f"SDXL · repairing {plan['name']} · {plan['kind']}")
                        take["image"]=local_repair.finish(worker,patch_node,original)
                except ValueError as error:
                    original.pop("pending_repair")
                    original.update(repair_attempted=True,edit_notice="Local repair declined. "+str(error)[:180])
                advance()
            if family=="image" and (take.get("image") or {}).get("pending_edit"):
                from . import qwen_edit
                original=take["image"]
                texture=original["pending_edit"].get("texture_pass")
                progress(stage+("FLUX 2 · refining texture" if texture else "Qwen Image Edit · refining starting image before review"))
                suffix="-texture-" if texture else "-qwen-"
                edit_node=child(job,node["id"]+suffix+original["sha256"],"shot_image",target)
                take["image"]=qwen_edit.finish(worker,edit_node,original)
                advance()
            if (family=="video" and shot["relation"]!="continue" and not take.get("video")
                    and not any(t.get("after_step") for t in state["takes"].values()) and not job.get("remote_id")
                    and not (engine.directory(node)/"graph.json").exists()):
                digest = (take.get("image") or {}).get("sha256")
                if restage_repeated(state,shot,take,digest,engine if project.get("mode")=="music" else None):
                    advance()
                # Older saved rechecks could put the failed opening straight back.
                if previous_failure:=repair_memory.failed_guide(state,target,digest):
                    rebuild_guide(take,shot,previous_failure)
                    take["motion_fix"]=take["repair"]
                    take["source_revision"]="-restage-"+previous_failure["sha256"][:16]
                    advance()
            if (getattr(engine,"plans_edits",False) is True and not take.get(family)
                    and not (engine.directory(node)/"graph.json").exists()):
                plans = state.setdefault("edit_plans",{})
                for i in (index-1,index):
                    if not 0<=i<len(state["shots"])-1:
                        continue
                    a,b = state["shots"][i:i+2]
                    if edit_continuity.separate_timeline(state,i+1):
                        plans[a["id"]]={"kind":"hard cut","lead":"","exit":"","entry":"","sources":{}}
                        continue
                    sources = {n["id"]:state["takes"][n["id"]]["video"]["sha256"] for n in (a,b)
                               if state["takes"].get(n["id"],{}).get("video_pass")}
                    stale = sources and plans.get(a["id"],{}).get("sources")!=sources
                    gaze = edit_continuity.kind(a,b)=="eyeline match"
                    if (a["id"] not in plans or (stale and (ordered or grouped or gaze or edit_continuity.camera_link(state,i)))
                            or (gaze and plans[a["id"]].get("kind")!="eyeline match")):
                        progress(f"Planning cut · {a['id']} → {b['id']}")
                        observed = {}
                        sides = () if not ordered and edit_continuity.kind(a,b)=="hard cut" else (("A exit",a,-1),("B opening",b,0))
                        for side,neighbor,frame in sides:
                            saved = state["takes"].get(neighbor["id"],{})
                            if saved.get("video_pass") and (ordered or saved["video"].get("review_frames")):
                                ending=state.get("production_bible",{}).get("endings",{}).get(neighbor["id"],{})
                                if frame==-1 and ending.get("source")==saved["video"]["sha256"]:
                                    pictures=ending["frames"]
                                else:
                                    pictures=overlap.pair(engine,saved["video"],directory/"edges",frame==-1)
                                probe = child(job,"edit-edge-"+str(len(pictures))+side+"-"+saved["video"]["sha256"])
                                observed[side] = engine.describe_reference(probe,side,"consecutive displayed frames in order. Locate camera movement, landmarks, light, weather and contact",pictures)
                        context = edit_continuity.lookahead(state,i)
                        key = ("plan-gaze-v1-" if gaze else "plan-cut-v2-")+contracts.digest([a["id"],a["motion_prompt"],b["id"],b["motion_prompt"],observed,context])
                        plans[a["id"]] = edit_continuity.plan_boundary(engine,child(job,key),a,b,observed,context)
                        plans[a["id"]]["sources"] = sources
                        advance()
            if (ordered and index and family=="video" and not take.get("video")
                    and not edit_continuity.separate_timeline(state,index)
                    and state["takes"].get(state["shots"][index-1]["id"],{}).get("video_pass")
                    and shot["relation"]!="continue" and hasattr(type(engine),"survey_opening")
                    and not (engine.directory(node)/"graph.json").exists()):
                outgoing=state["takes"][state["shots"][index-1]["id"]]["video"]
                pair=[outgoing["sha256"],take["image"]["sha256"]]
                signature=edit_continuity.opening_signature(state,index,pair)
                cached=take.get("entry_check",{})
                if cached.get("signature")!=signature:
                    progress(target+" · comparing the opening to the preceding final frames")
                    result=edit_continuity.opening_match(engine,child(job,"entry-"+signature),state,index)
                    cached=take["entry_check"]={**result,"signature":signature,"pair":pair}
                    if result.get("status") in ("consistent","independent"):
                        advance()
                if cached.get("status") not in ("consistent","independent"):
                    dispatch.reviewed(state,target)
                    reason="Visible mismatch." if cached.get("status")=="conflict" else "The cut is still unverified."
                    take["hold"]={"family":"transition","reason":reason+" "+
                                  " ".join(str(cached[k]) for k in ("connection","exit","entry") if cached.get(k))}
                    advance()
            # Project snapshots, published designs and manual approvals remain separate from draft takes.
            feedback = opening_review.directed(shot,take.get("notes"))
            directed = copy.deepcopy(feedback)
            directed["director_opening"]=family=="image"
            retake_plan=repair_memory.treatment(state,shot,family)
            if retake_plan:
                directed["retake"]=retake_plan
            flow = take_flow.direction(state,index)
            if flow:
                directed["motion_prompt"] = directed["motion_prompt"].replace(take_flow.OLD,take_flow.CARRY)
            if not directed.get("scene_plan"):
                row_plan = (state["rows"][index].get("scene_plan") if index < len(state["rows"]) else None)
                if scene_blueprint.has_scene_plan(row_plan):
                    directed["scene_plan"] = copy.deepcopy(row_plan)
            if index < len(state["rows"]):
                for vkey in ("vocal_gender", "voice_exception"):
                    if not directed.get(vkey) and state["rows"][index].get(vkey):
                        directed[vkey] = copy.deepcopy(state["rows"][index][vkey])
            if take.get("composition_reference"):
                directed["composition_reference"] = take["composition_reference"]
                if take.get("surface_parent"):
                    directed["surface_parent"] = take["surface_parent"]
                    directed["wall_plate"] = bool(index and edit_continuity.shared_surface(state["shots"][index-1],shot))
            directed["body_restage"] = take.get("body_restage",False)
            directed["simplify_cast"] = take.get("simplify_cast",False)
            directed.update(keyframe=take.get("image"), audio=take["audio"])
            scene = bible.scene_for(project,index)
            if not directed.get("scene_plan") and scene and scene_blueprint.has_scene_plan(scene.get("scene_plan")):
                directed["scene_plan"] = copy.deepcopy(scene["scene_plan"])
            if directed.get("composition_reference"):
                scene = {**scene,"use":"reference","image":directed["composition_reference"]}
            guide = state["rows"][index].get("scene_bible",{}) if state["rows"] else {}
            # A fully directed score already has just this part of the movement.
            # Repeating the scene description here can reveal its ending early.
            arranged = bool(shot.get("filmed_entry") or (state["rows"] and state["rows"][index].get("directed_action")))
            if scene and not arranged and guide.get("parts",1)>1:
                ext_note = f"Extension {guide['part']-1}, " if guide.get("part",1)>1 else ""
                directed["motion_prompt"] += f"\nScene {scene['name']} ({ext_note}part {guide['part']} of {guide['parts']}). Perform only this part of the action."
            elif scene and not arranged:
                directed["image_prompt"] += "\nScene bible: "+bible.scene_direction(scene)
                directed["motion_prompt"] += "\nScene bible: "+bible.scene_direction(scene)
            # Story-wide instructions can describe later reveals. Keep them in
            # planning and send the renderer only this beat and its own notes.
            beat = state["rows"][index]["summary"] if state["rows"] and not arranged else ""
            instruction = (beat+" "+take.get("notes","")).strip()
            if instruction:
                directed["image_prompt"] += "\nDirection for this shot: "+instruction
                directed["motion_prompt"] += "\nDirection for this shot: "+instruction
            approved = film_skills.cast_for_shot(shot,project)
            skills=film_skills.select(shot)
            specialty=film_skills.cues(skills[3:],"direct")
            if specialty:
                directed["motion_prompt"]+=" "+specialty
                directed["image_prompt"]+=" "+film_skills.cues([s for s in skills[3:] if s!="solo"],"direct")
            people = shot_conditioning.required_people(shot,approved)
            directed["face_policy"] = face_visibility.resolve(shot,approved,people,scene,project,index)
            opening = {**feedback,"face_policy":directed["face_policy"]}
            directed["opening_cue"],directed["sequence_cue"] = opening_review.cues(opening,take.get("restage"))
            directed["precontact"] = opening_review.precontact(opening)
            directed["exchange_direction"] = opening_review.exchange(opening)
            height=shot_conditioning.relative_height(directed,approved)
            if height:
                directed["opening_cue"]=(height+" "+directed["opening_cue"]).strip()
                directed["sequence_cue"]=(height+" "+directed["sequence_cue"]).strip()
            if family=="image" and (take.get("rejected_portraits") or "face" in (take.get("restage") or {}).get("faults",[])):
                profiles=shot_conditioning.build_profiles(shot,approved)
                cast=[]
                for actor,profile in profiles.items():
                    rule=directed["face_policy"].get(actor)
                    if rule and face_visibility.stage(rule,False) in face_visibility.CONCEALED:
                        continue
                    traits=(approved[actor].get("design_spec") or {}).get("face","")
                    cast.append(" ".join([profile["name"],profile["body"][:100],
                                         re.split("[。.!?]",profile["description"])[0][:90],str(traits)[:100]]))
                if cast:
                    directed["opening_cue"]=("Match the age, build and facial proportions in each person's own reference. "
                                             "Keep both eyes focused together. "+" | ".join(cast)+". "+directed["opening_cue"])
            directed["physical_plan"] = edit_continuity.physical_plan(project,index,approved,scene)
            directed["hand_direction"] = hand_continuity.direction(hand_plan(shot,approved,directed["physical_plan"],previous))
            physical_logic.bind_holds(directed,directed["physical_plan"])
            directed["edit_direction"] = edit_continuity.direction(project["shots"],index)
            entry,lead,exit_cue = edit_continuity.boundary_cues(state,index)
            fixed_end = edit_continuity.protect_endpoint(shot,state.get("edit_plans",{}).get(target,{})).get("scripted_endpoint")
            arrival_entry = bool(entry and index and state.get("edit_plans",{}).get(state["shots"][index-1]["id"],{}).get("kind")=="arrival")
            directed["arrival_entry"] = arrival_entry
            if entry or lead or exit_cue:
                edit_continuity.stage_exit(directed,edit_continuity.arrival_cues(state["shots"],index)[1])
                if entry:
                    directed["image_prompt"] += "\nOpening position: "+entry
                directed["edit_direction"] = " ".join([entry,lead,exit_cue,directed["edit_direction"]]).strip()
            if (getattr(engine,"plans_blocking",False) and not (take.get("blocking") or {}).get("framing")
                    and not take.get(family) and not (engine.directory(node)/"graph.json").exists()
                    and not any(item.get("after_step") for item in state["takes"].values())):
                if (getattr(engine,"maps_production",False) is True and production_bible.location(shot)
                        and not production_bible.context(state,index)):
                    progress(stage+"mapping set and blocking in the production Bible")
                    data = production_bible.material(state,project,index)
                    node_key = "production-map-"+contracts.digest(data)
                    mapped = production_bible.plan(engine,child(job,node_key),data)
                    production_bible.save(state,project,index,data,mapped)
                    advance()
                progress(stage+"planning camera, performance and cut")
                data = staging.context(state,index,directed,approved,take)
                if context:=story_rhythm.context(state,index,project):
                    data["story_context"]=context
                take["preserve"] = data["preserve"]
                key = "shooting-plan-"+node["id"]+"-"+contracts.digest(data)
                proposal = staging.plan(engine,child(job,key),data)
                take["blocking"] = staging.constrain(proposal,directed["physical_plan"])
                advance()
            if take.get("blocking"):
                take["blocking"] = staging.protect_layout(shot,staging.constrain(take["blocking"],directed["physical_plan"]))
                if exit_cue:
                    for field in ("movement","midpoint","exit"):
                        if field not in take["blocking"]:
                            continue
                        take["blocking"][field] = edit_continuity.local_instruction(take["blocking"][field]) or exit_cue
                    if fixed_end:
                        take["blocking"]["exit"] = exit_cue
                if take["blocking"].get("framing"):
                    take["blocking"] = take_flow.enforce(flow,take["blocking"])
                    row = state["rows"][index] if index<len(state["rows"]) else {}
                    plan = staging.shooting_plan(take["blocking"],directed,row,entry,exit_cue)
                    plan = take_flow.enforce(flow,plan)
                    take["shooting_plan"] = directed["shooting_plan"] = plan
                    directed["image_prompt"] += "\n"+staging.direction(plan,False)
                    # The timed action and landing replace the rough edit suggestions.
                    directed["edit_direction"] = ""
                else:
                    directed["image_prompt"] += "\n"+staging.direction(take["blocking"],False)
                    directed["edit_direction"] += " "+staging.direction(take["blocking"],True)
            projection = shot_conditioning.locked_projection(shot,approved)
            if not directed.get("shooting_plan") and not shot_conditioning.empty_cast(shot) and not projection and not shot_conditioning.handoff(shot):
                directed["motion_prompt"] += "\nMaintain the opening frame's subjects, setting and lighting throughout this take unless the action explicitly changes them."
            directed["repair_notes"] = take.get("repair","")
            if family=="video":
                if ordered and index+1<len(state["shots"]) and edit_continuity.can_inherit(state,index+1):
                    directed["reserve_handles"]=True
                    review_post=take.get("video") and edit_continuity.post_reveal(state,index+1)
                    if (not job.get("remote_id") and hasattr(type(engine),"survey_opening") and not projection
                            and (review_post or (not take.get("video") and not (engine.directory(node)/"graph.json").exists()))
                            and handoff.plan_exit(engine,child(job,"exit-plan-"+target),state,index)):
                        progress(stage+"checking whether the next composition can end this move")
                        advance()
                if directed.get("reserve_handles") and not directed.get("landing_guide"):
                    if guide:=handoff.active_exit(state,index):
                        directed["landing_guide"]=guide
                if take.get("movement_reference"):
                    directed["movement_reference"]=take["movement_reference"]
                level = number-1+take.get("motion_offset",0)
                directed.update(director_motion=True, motion_retry=level,
                                repair_notes=take.get("motion_fix",directed["repair_notes"]))
                if fixed_end and take.get("motion_checks",{}).get("edit_exit")=="fail":
                    directed["repair_notes"] = exit_cue
                if (len(people)==1 and directed["face_policy"].get(people[0],{}).get("mode") in {"hidden","insert"}
                        and not directed["physical_plan"]):
                    directed["lock_visibility"] = True
                if level and shot_conditioning.empty_cast(shot) and shot["relation"]!="continue" and take.get("motion_checks",{}).get("cast")=="fail":
                    directed["empty_end_guide"] = min(.9, .45+.12*level)
                    directed["push_in"] = shot_conditioning.forward_move(shot["motion_prompt"])
                elif (ordered and not previous and not projection and not take.get("video")
                      and getattr(engine,"plans_edits",False) is True and not (engine.directory(node)/"graph.json").exists()):
                    anchor=edit_continuity.exit_reference(state,index)
                    if anchor:
                        directed["surface_target"]=overlap.pair(engine,anchor,directory/"edges",False)[0]
                        directed["empty_end_guide"]=.48
                        progress(stage+"matching the surface in the next approved clip")
            else:
                directed["image_prompt"] += "\n"+directed["repair_notes"]
                mark = production_bible.cue(production_bible.context(state,index),False)
                if mark:
                    directed["image_prompt"] += "\n"+mark
            if projection and family=="video":
                directed["lock_projection"] = True
                if directed.get("surface_parent") and directed["physical_plan"].get("forming"):
                    directed["projection_plate"] = directed["composition_reference"]
            elif number>1 and not take.get("preserve") and not projection and (family=="image" or
                    (not directed.get("shooting_plan") and not shot_conditioning.empty_cast(shot))):
                strategy = retry_strategy(family,number,take.get("motion_checks",{}))
                if family=="image":
                    directed["image_prompt"] += "\n"+strategy
                else:
                    directed["motion_prompt"] += "\n"+strategy
            if family=="video" and directed.get("shooting_plan"):
                script = directed["motion_prompt"]
                if flow.get("incoming"):
                    script = script.removeprefix(shot["image_prompt"]).replace(take_flow.CARRY,"").strip()
                if flow.get("outgoing") and not flow.get("stop"):
                    script += " Carry the same momentum past the join."
                if take_flow.conflict(flow,directed.get("repair_notes","")):
                    directed["repair_notes"] = flow["cue"]+" "+flow["action"]
                directed["caption"] = staging.caption(directed["shooting_plan"],script,shot["duration"])
                route = production_bible.cue(production_bible.context(state,index),True)
                if route:
                    directed["caption"] += " "+route
            if retake_plan:
                cue=retake_plan["cue"]
                if family=="image":
                    directed["image_prompt"]=cue+"\n"+directed["image_prompt"]
                directed["repair_notes"]=(cue+" "+directed["repair_notes"]).strip()
            if family=="image" and directed["opening_cue"]:
                directed["image_prompt"]=directed["opening_cue"]+"\n"+directed["image_prompt"]
            if family=="video" and directed["sequence_cue"]:
                field = "caption" if directed.get("caption") else "motion_prompt"
                directed[field]=directed["sequence_cue"]+"\n"+directed[field]
            if family=="video" and (role:=dict(lantern_transition.roles(state)).get(target)):
                field="caption" if directed.get("caption") else "motion_prompt"
                directed[field]+=" "+(lantern_transition.EXIT if role=="dusk" else lantern_transition.ENTRY)
            for event in state.get("production_bible",{}).get("light_reveals",[]):
                if event["shot"]==target and family=="video":
                    field="caption" if directed.get("caption") else "motion_prompt"
                    directed[field]+=" "+event["direction"]
            shot_conditioning.check_framing(directed, approved)
            if family=="video" and (projection or shot_conditioning.handoff(shot) or shot_conditioning.required_people(shot,approved)
                                    or shot_conditioning.camera_approach(shot["motion_prompt"]) or directed["physical_plan"].get("door")
                                    or directed["physical_plan"].get("tether") or flow):
                directed["detail_review"] = True
            if not take.get(family):
                progress(f"{stage}{family} take {attempt+1}/{limit}")
                if family == "image" and not take.get("fresh") and not directed["body_restage"] and shot["relation"] != "continue":
                    take["image"] = None if take.get("authored_start_only") else shot.get("keyframe") or shot.get("candidate_image")
                    if (take["image"] and getattr(engine,"requires_single_view_references",False)
                            and not matching_references(take["image"], directed, approved, project["style"],scene)):
                        take["image"] = None
                    if scene.get("use")=="start" and scene.get("image"):
                        take["image"] = scene["image"]
                if (family=="image" and not take.get("image") and directed.get("wall_plate")
                        and shot_conditioning.projected(shot,approved) and hasattr(type(engine),"prepare_flux_caption")
                        and any(e["shot"]==target and e["beat"]=="projection"
                                for e in state.get("production_bible",{}).get("light_reveals",[]))
                        and not (engine.directory(node)/"graph.json").exists()
                        and not any(project["assets"][k].get("active_lora") for k in shot["asset_ids"])):
                    progress(stage+"casting a referenced shadow on the recorded wall")
                    matte_job=child(job,node["id"]+"-shadow","shot_image",target)
                    image=shadow_projection.candidate(worker,matte_job,directed,approved)
                    if image:
                        take["image"]=image
                if not take.get(family):
                    production = {**project, "shots":list(project["shots"])}
                    production["shots"][index] = directed
                    try:
                        if (family=="image" and shot["relation"]!="continue"
                                and hasattr(type(engine),"prepare_flux_caption")
                                and not (engine.directory(node)/"graph.json").exists()):
                            from . import still_models
                            is_flux3="flux3" in engine.config.get("image",{}).get("unet_name","").lower()
                            if grouped and is_flux3 and take.get("prepared_flux")!=node["id"]:
                                progress(stage+"preparing reference-aware still caption")
                                try:
                                    worker.render_shot({**node,"prepare_flux":True},production,target,previous)
                                except Pending as wait:
                                    progress(stage+"Still caption · "+str(wait))
                                    raise
                                take["prepared_flux"]=node["id"]
                                advance()
                            if not any(project["assets"][k].get("active_lora") for k in shot["asset_ids"]):
                                base=still_models.base_profile(engine,state,shot,approved)
                                if base:
                                    alternative=still_models.choose(engine,state,directed,project["style"],base,approved)
                                    if alternative:
                                        node["still_profile"]=alternative
                                        progress(stage+"trying "+alternative["name"])
                                    elif is_flux3:
                                        node["flux_profile"]=base
                        if family=="video" and project.get("mode")=="music" and getattr(engine,"config",{}).get("video"):
                            from . import h3
                            if (not directed.get("surface_target") and not directed.get("landing_guide") and h3.retry(state,directed,take,engine.config["video"])
                                    and not (index+1<len(state["shots"]) and state["shots"][index+1]["relation"]=="continue")
                                    and not (engine.directory(node)/"graph.json").exists() and h3.installed(engine.client)):
                                node["h3_retry"]=True
                                progress(stage+"trying "+h3.NAME+" for motion continuity")
                        take[family] = worker.render_shot(node, production, target, previous)
                        if family=="image" and take[family].get("flux_profile"):
                            from . import qwen_edit
                            qwen_edit.schedule(engine,directed,approved,take[family],node["payload"]["options"]["seed"])
                        if family=="image" and ordered and hasattr(type(engine),"survey_opening"):
                            opening_candidates.begin(state,index,take,engine.config.get("image",{}),limit-attempt)
                    except Pending:
                        # While ComfyUI owns this graph the CPU can cut the next
                        # soundtrack segment. Never submit a second graph or run vision here.
                        if (grouped and state.get("batch") and state.get("prepared_during")!=node["id"]
                                and (engine.directory(node)/"submission.json").exists()):
                            if project["mode"]=="music":
                                for _,other,item in dispatch.ready(state):
                                    key = other["id"]
                                    if key!=target and not item.get("audio") and not item.get("deferred"):
                                        audio = other.get("audio") or worker.render_shot(child(job,key+"-audio","shot_audio",key),project,key)
                                        state["takes"].setdefault(key,{})["audio"] = audio
                                        break
                            for i in (index-1,index+1):
                                if 0<=i<len(state["shots"]) and not edit_continuity.separate_timeline(state,max(i,index)):
                                    neighbor = state["takes"].get(state["shots"][i]["id"],{})
                                    if neighbor.get("video_pass"):
                                        overlap.pair(engine,neighbor["video"],directory/"edges",i<index)
                            state["prepared_during"] = node["id"]
                            atomic_write_json(str(checkpoint),state)
                        raise
                if family=="image":
                    take.pop("prepared_flux",None)
                    take["references"] = reference_labels(take["image"], approved)
                advance()
            white = directed["physical_plan"].get("white_end",False)
            if (family=="video" and (white or directed["physical_plan"].get("soft_exit"))
                    and not take["video"].get("finished_exit") and hasattr(engine,"ffmpeg")):
                progress(stage+"finishing lighting transition")
                take["video"] = edit_continuity.finish_exit(worker,node,take["video"],white)
                advance()
            progress(f"{stage}checking {family} take {attempt+1}/{limit}")
            patched=family=="image" and take["image"].get("local_repair")
            separate=patched or (family=="image" and (take["image"].get("repair_attempted") or
                         take["image"].get("opening_selection"))) or take[family].get("tail_repairs")
            review_job = child(job, node["id"]+("-review-local-"+take[family]["sha256"] if separate else "-review-v5"))
            # Judge the planned beat. Retry captions can contain directions that
            # contradict the action, including the requested end state.
            review_shot = review_direction(state,index,project["assets"])
            if family=="image" and hasattr(type(engine),"survey_opening") and not projection:
                from . import portrait_views,profile_casting
                profile_casting.bind_withdrawals(worker.project_root(project["id"]),take["image"],approved)
                library=state.setdefault("portrait_views",{})
                try:
                    review_shot["portrait_views"]=portrait_views.prepare(
                        worker,job,review_shot,approved,directed["face_policy"],library,
                        lambda message:progress(stage+message),state.setdefault("profile_comparisons",{}))
                except (OSError,ValueError) as error:
                    review_shot["portrait_views"]={}
                    take["image"]["edit_notice"]="Using original portraits. "+str(error)[:180]
            scan = None
            if family=="video" and getattr(engine,"scans_every_frame",False) is True:
                scan = scan_take(engine,job,project,index,take,previous)
            outcome = review_candidate(engine,review_job,review_shot,project,take,family,previous,scan)
            if family=="image" and not projection and hasattr(type(engine),"survey_opening"):
                if profile_casting.retry_profiles(worker,job,state,review_shot,approved,
                        directed["face_policy"],take["image"],outcome,lambda text:progress(stage+text)):
                    advance()
                reason=profile_casting.unresolved(take["image"],approved,review_shot["portrait_views"])
                if reason:
                    take["image"]["edit_notice"]=reason
                    take["hold"]=dict(family="image",reason=reason)
                    dispatch.reviewed(state,target)
                    state["reviews"].append(dict(outcome,id=target,stage=family,decision="uncertain",
                        review_version=saved_review.REVIEW_VERSION,attempt=number+take.get("take_offset",0),
                        sha256=take["image"]["sha256"],references=take.get("references",[]),
                        applied_correction=reason))
                    advance()
            if any(r["decision"]=="uncertain" for r in outcome.get("panel",[])):
                # Disagreement is a review hold before any patch, fallback or rerender.
                reason=next(r["reason"] for r in outcome["panel"] if r["decision"]=="uncertain")
                take["hold"]={"family":family,"reason":reason,"panel":True}
                dispatch.reviewed(state,target)
                state["reviews"].append(dict(outcome,id=target,stage=family,decision="uncertain",
                    review_version=saved_review.REVIEW_VERSION,attempt=number+take.get("take_offset",0),
                    sha256=take[family]["sha256"],references=take.get("references",[]),
                    applied_correction="Original retained for review. "+reason))
                advance()
            if family=="video" and directed.get("landing_guide") and outcome["decision"]=="pass":
                landing=handoff.check_destination(engine,review_job,take["video"],directed["landing_guide"],directory/"edges")
                outcome["destination_review"]=landing
                if landing["status"]!="reached":
                    outcome.update(decision="repair",evidence=landing["evidence"],correction=landing["correction"])
                    outcome["checks"]["edit_exit"]="fail"
                    take["hold"]={"family":"video","reason":"Preserved the approach for destination review. "+landing["evidence"]}
            if family=="video" and scan and engine.config.get("video",{}).get("repair_tail",True):
                repair=tail_repair.propose(take["video"],outcome)
                if (not directed.get("landing_guide")
                        and not any(project["assets"][k].get("active_lora") for k in shot["asset_ids"])
                        and not any(face_visibility.stage(r,True) in face_visibility.CONCEALED
                                    for r in directed["face_policy"].values())):
                    guided=tail_repair.face_plan(engine,review_job,shot,approved,take["video"],outcome,repair)
                    repair=guided or repair
                if repair:
                    if (directed.get("landing_guide") or {}).get("source")=="post_approach":
                        repair["approach"]=directed["landing_guide"]["sha256"]
                    take["video"]["pending_tail"]=repair
                    advance()
            if patched and patched.get("before") and not take["image"].get("patch_checked"):
                original=take["image"]
                take["image"]=local_repair.reconcile(worker.project_root(project["id"]),original,outcome)
                if take["image"]["sha256"]!=original["sha256"]:
                    advance()
            originals=[]
            if (family=="image" and not patched and not take["image"].get("portrait_comparison")
                    and take["image"].get("qwen_edit") and outcome["decision"]!="pass"):
                from . import qwen_edit
                progress(stage+"checking the original FLUX still before a retake")
                original_job=child(job,node["id"]+"-review-original-v1")
                def review_original(candidate):
                    result=review_candidate(engine,original_job,review_shot,project,candidate,family,previous,None)
                    originals.append((candidate,result))
                    return result
                outcome=qwen_edit.compare_source(worker.project_root(project["id"]),take,outcome,review_original)
            if (family=="image" and outcome["decision"]!="pass" and not take["image"].get("repair_attempted")
                    and hasattr(type(engine),"survey_opening") and not any(project["assets"][k].get("active_lora") for k in shot["asset_ids"])):
                for candidate,verdict in [(take,outcome),*originals]:
                    try:
                        trial=state.get("production_bible",{}).get("portrait_trials",{}).get(target)
                        repair_shot={**review_shot,"portrait_trial":trial} if trial else review_shot
                        plan=local_repair.next_plan(engine,review_job,repair_shot,approved,scene,candidate,verdict)
                    except (ValueError,OSError,KeyError,TypeError,IndexError) as error:
                        take["image"]["edit_notice"]="Unable to isolate a local repair. "+str(error)[:180]
                        continue
                    if plan:
                        take["image"]={**candidate["image"],"pending_repair":plan}
                        advance()
            comparison=take.get("image",{}).get("portrait_comparison") if family=="image" else None
            if family=="image" and not comparison and opening_candidates.fallback(take,outcome):
                progress(stage+"checking the next saved composition")
                advance()
            take.pop("opening_spares",None)
            take.pop("opening_base",None)
            dispatch.reviewed(state,target)
            second_look = saved_review.needs_second_look(outcome)
            state["reviews"].append({"id":target,"stage":family,
                                     "review_version":0 if second_look else saved_review.REVIEW_VERSION,
                                     "render_direction":{k:shot[k] for k in ("image_prompt","motion_prompt")} if second_look else {},
                                     "attempt":number+take.get("take_offset",0),
                                     "direction":review_shot.get("shot_direction",""),
                                     "blocking":take.get("shooting_plan") or take.get("blocking"),
                                     "caption":take[family].get("render_prompt",""),
                                     "video_model":take[family].get("video_model"),
                                     "flux_profile":take[family].get("flux_profile"),
                                     "flux2_touch":take[family].get("flux2_touch"),
                                     "opening_selection":take[family].get("opening_selection"),
                                     "local_repair":take[family].get("local_repair"),
                                     "portrait_comparison":comparison,
                                     "repair_history":take[family].get("repair_history"),
                                     "tail_repairs":take[family].get("tail_repairs"),
                                     "still_profile":take[family].get("still_profile"),
                                     "qwen_edit":take[family].get("qwen_edit"),
                                     "edit_notice":take[family].get("edit_notice"),
                                     "render_correction":directed.get("repair_notes",""),
                                     "retake":retake_plan,
                                     "ending_image":(directed.get("landing_guide") or {}).get("path") if family=="video" else None,
                                     "guide_sha256":(take.get("image") or {}).get("sha256"),
                                     "references":take.get("references",[]),
                                     "sha256":take[family]["sha256"], **outcome})
            if outcome["decision"] == "pass":
                take[family+"_pass"] = True
                if family=="image":
                    face_tracking.remember(take,outcome)
                take.pop("repair",None)
                if family=="video":
                    if hasattr(engine,"review_cut"):
                        state["screen_next"] = target
                    for key in ("motion_fix","motion_checks","motion_offset"):
                        take.pop(key,None)
                advance()
            if (family=="video" and not second_look and attempt+1<limit
                    and engine.config.get("image",{}).get("portrait_views",True)
                    and state.get("portrait_views") and outcome.get("identity_changes")):
                from . import portrait_views
                if portrait_views.revisit(take,shot,outcome):
                    attempts[family]=attempt+1
                    state["reviews"][-1]["applied_correction"]="Recheck the saved opening against individual portraits before retrying motion."
                    advance()
            if comparison:
                take["hold"]=dict(family="image",reason=take["image"]["edit_notice"]+" "+outcome["evidence"][:250])
                advance()
            if take.get("hold") and outcome.get("destination_review"):
                advance()
            if (family=="video" and take["video"].get("tail_repairs") and scan and scan.get("flagged")
                    and min(scan["flagged"])>=take["video"]["tail_repairs"][-1]["start"]
                    and not local_repair.structural(outcome["checks"])):
                take["hold"]={"family":"video","reason":"Saved the inspected prefix and continuation for review. "+outcome.get("evidence","")[:300]}
                advance()
            if (family=="image" and (take["image"].get("opening_selection") or {}).get("exhausted")
                    and (take.get("recovery") or attempt+1>=limit)):
                reason="No option cleared review. Retained the top-ranked opening. "+outcome.get("evidence","")[:350]
                take["hold"]={"family":"image","reason":reason}
                state["reviews"][-1]["applied_correction"]=reason
                progress(stage+"retained the best saved opening for review")
                advance()
            if (family=="image" and local_repair.retain_tether(shot,approved,outcome)
                    and engine.config.get("image",{}).get("local_repair",True)):
                reason="Opening retained for tether review. No safe span-only correction. "+outcome.get("evidence","")[:350]
                take["hold"]={"family":"image","reason":reason}
                state["reviews"][-1]["applied_correction"]=reason
                progress(stage+"retained the opening for tether review")
                advance()
            if (family=="image" and hasattr(type(engine),"survey_opening") and shot["relation"]=="new_scene"
                    and engine.config.get("image",{}).get("local_repair",True)
                    and engine.config.get("image",{}).get("auto_still_models",True)
                    and not local_repair.structural(outcome.get("checks",{}))
                    and (patched or take["image"].get("opening_selection") or take["image"].get("repair_attempted") or outcome.get("evidence_rechecks")
                         or local_repair.eligible(engine,shot,approved,scene,take))):
                # Keep the verified source. A held image cannot reach motion or automatic model rotation.
                take["hold"]={"family":"image","reason":opening_review.hold_reason(outcome,approved)}
                progress(stage+"saved the composition for review")
                advance()
            take["preserve"] = staging.preserve(take,outcome)
            state["reviews"][-1]["preserved"] = list(take["preserve"])
            take.pop("blocking",None)
            take.pop("shooting_plan",None)
            fix = repair_direction(shot, outcome)
            bad_build = visual_review.build_problem(outcome["checks"])
            if bad_build and shot_conditioning.restage_body({**shot,"body_restage":True},approved):
                take["body_restage"] = True
            if projection:
                fix = (outcome.get("correction") or fix)+" "+shot_conditioning.direction_rules(shot,approved)
            if exit_cue:
                fix = edit_continuity.local_instruction(fix) or exit_cue
            if family=="video":
                take.update(motion_fix=fix, motion_checks=outcome.get("checks",{}))
            else:
                take["repair"] = fix
            state["reviews"][-1]["applied_correction"] = fix
            attempts[family] = attempt+1
            take["rejected"] = take.pop(family)
            take["fresh"] = True
            bad_frame = (shot_conditioning.surface_insert(shot) and outcome["checks"].get("framing")=="fail")
            bad_cast = guide_failure(outcome) and not shot_conditioning.empty_cast(shot)
            bad_opening = repair_memory.rejected_opening(outcome)
            if family=="video" and not second_look and restage_repeated(
                    state,shot,take,state["reviews"][-1]["guide_sha256"],engine if project.get("mode")=="music" else None):
                state["reviews"][-1]["preserved"] = list(take["preserve"])
            elif family=="video" and shot["relation"]!="continue" and (bad_frame or bad_cast or bad_opening):
                take["preserve"].pop("opening",None)
                state["reviews"][-1]["preserved"] = list(take["preserve"])
                rebuild_guide(take,shot,outcome)
                if bad_frame:
                    take["repair"] = shot_conditioning.direction_rules(shot,approved)
                # The previous guide's render and review are cached by attempt ID.
                attempts["image"] = attempts.get("image",0)+1
                state["reviews"][-1]["applied_correction"] = "Rebuild the starting image. "+take["repair"]
                if attempts["image"]>=limit:
                    exhausted(target,family,outcome["evidence"]+" Next step: "+state["reviews"][-1]["applied_correction"])
            elif family=="image" and outcome.get("checks",{}).get("cast")=="fail":
                take["simplify_cast"] = True
            if family == "image" and shot["relation"]=="continue":
                # The guide is a real overlap frame, not a new composition. A
                # retake of the preceding video is required to alter that frame.
                prior = project["shots"][index-1]["id"]
                parent = state["takes"][prior]
                if take.get("protected_source") and parent["video"]["sha256"]==take["protected_source"]:
                    take["hold"] = {"family":"image","reason":"Protected source must stay unchanged. "+take["repair"]}
                    advance()
                parent.pop("video_pass",None)
                parent["rejected"] = parent.pop("video")
                parent["motion_fix"] = take["repair"]
                parent["preserve"] = staging.preserve(parent,{"checks":{"edit_exit":"fail"}})
                parent.pop("blocking",None)
                parent.pop("shooting_plan",None)
                count = parent["attempts"].get("video",0)+1
                parent["attempts"]["video"] = count
                state["takes"][target] = {"audio":take["audio"],"source_revision":"-"+node["id"]}
                if count >= (2 if parent.get("recovery") else 3):
                    target, family = prior, "video"
                    exhausted(target,family,take["repair"])
                advance()
            if getattr(engine,"refines_failed_plans",False) is True:
                diagnosis = plan_doctor.diagnose_failures(state,index,approved,family)
                if diagnosis and diagnosis["action"]=="split":
                    progress(f"{target} · splitting overloaded shot into 2 simpler scenes")
                    plan_doctor.split_shot(engine,child(job,f"adapt-split-{target}-{len(state['reviews'])}"),project,state,index,diagnosis)
                    advance()
                elif diagnosis and diagnosis["action"]=="enrich":
                    progress(f"{target} · enriching weak prompt with concrete visual detail")
                    plan_doctor.enrich_shot(engine,child(job,f"adapt-enrich-{target}-{len(state['reviews'])}"),project,state,index,diagnosis)
                    state["reviews"][-1]["applied_correction"] = "Enriched shot prompt. "+state["reviews"][-1]["applied_correction"]
            if attempt+1 >= limit:
                exhausted(target,family,outcome["evidence"]+" Next step: "+state["reviews"][-1]["applied_correction"])
            advance()
        if not ordered:
            audit_approved()
        if hasattr(engine,"review_cut"):
            for index,pair in edit_continuity.pending(state):
                if index+1<end:
                    screen_cut(index,pair)
        for index,shot in enumerate(project["shots"][:end]):
            target = shot["id"]
            item = state["takes"].get(target,{})
            deferred = item.get("deferred")
            if deferred:
                prepare_selected(item,shot,project,index)
                item.pop("deferred")
                progress(target+" · starting automatic repair")
                advance()
        if ordered and state["sequence_reviews"]:
            for i,pair in edit_continuity.pending(state):
                if i+1<end:
                    target=state["shots"][i]["id"]
                    family="video"
                    raise ValueError("Cut needs review. "+state["edits"][target]["connection"])
        for shot in state["shots"][:end]:
            target=shot["id"]
            item=state["takes"].get(target,{})
            if item.get("hold"):
                family = item["hold"]["family"]
                raise ValueError(item["hold"]["reason"])
        if ordered and state.get("through_shot") and any(s["id"]==state["through_shot"] for s in state["shots"][:end]):
            if all(state["takes"][s["id"]].get("video_pass") for s in state["shots"][:end]):
                state["group_complete"]=True
                atomic_write_json(str(checkpoint),state)
                return summary("Reviewed through "+state["through_shot"]+". The remaining shots are saved for the next run.")
        if completed!=len(project["shots"]):
            raise ValueError("An unfinished shot is missing a reviewed predecessor.")
        if hasattr(engine,"review_cut"):
            for index,_ in edit_continuity.pending(state):
                target = project["shots"][index]["id"]
                family = "video"
                raise ValueError("Cut needs review. "+state["edits"][target]["connection"])
    except ValueError as error:
        state["blocked"] = target
        atomic_write_json(str(checkpoint), state)
        evidence = str(error)[:1400]
        item = state["takes"].get(target, {})
        candidate = item.get("image" if family=="transition" else family) or item.get("rejected") or {}
        if evidence.startswith(("Visual review","Vision model","Enable a working local vision")):
            family = "reviewer"
        elif evidence.startswith(("Local planning", "Shared Gemma process exited before completing plan")):
            family = "planner"
        reason = f"{target or 'Film plan'} · {family} needs a decision. {evidence}"
        return {**summary(reason), "issue":{"id":target, "family":family, "reason":evidence,
                                           "direction":item.get("entry_notes" if family=="transition" else "notes",""),
                                           "can_redraw":family=="image" and can_redraw(
                                               next((s for s in state["shots"] if s["id"]==target),None),item),
                                           "preview":candidate.get("path","")}}
    progress("Assembling and checking the film")
    clips, timeline, elapsed = [], [], 0
    lighting=dict(lantern_transition.roles(state))
    for i, shot in enumerate(state["shots"]):
        take = state["takes"][shot["id"]]
        clips.append(media.verify(lantern_transition.presentation(take,lighting.get(shot["id"]))))
        if getattr(engine,"plans_edits",False) is True and black_hold.requested(state,i):
            report = black_hold.measure(engine.ffmpeg,clips[-1],round(shot["duration"]*24))
            if report["nonblack"]:
                raise ValueError(f"{shot['id']} has a nonblack frame at {report['first_bad']} before titles.")
        beat = state["rows"][i] if state["rows"] else {}
        s_num, s_ext = plan_doctor.scene_identity(shot, beat, i)
        s_label = shot.get("scene_label") or beat.get("scene_label") or plan_doctor.scene_label(s_num, s_ext)
        timeline.append({"id":shot["id"], "scene_number":s_num, "extension_index":s_ext, "scene_label":s_label,
                         "scene_parts":shot.get("scene_parts") or beat.get("scene_parts") or (beat.get("scene_bible") or {}).get("parts") or 1,
                         "start":elapsed, "duration":shot["duration"],
                         "summary":beat.get("summary",shot["motion_prompt"])})
        elapsed += shot["duration"]
    music = media.verify(project["music"]["prepared"]) if project["mode"]=="music" else ""
    output = engine.export({**job,"film_seconds":elapsed,"film_titles":state.get("titles",[])+state.get("baked_titles",[]),
                            "film_shots":state["shots"]}, clips, music)
    ost_cues = []
    if project["mode"] in {"dialogue", "silent"} and project.get("ost_palette") and hasattr(engine, "ffmpeg"):
        ost_cues = ost_score.map_shots_to_cues(state["shots"], state.get("rows") or [], project["ost_palette"])
        if ost_cues:
            score_wav = directory / "ost_score_bed.wav"
            scored_mp4 = directory / "film_scored.mp4"
            ost_score.render_score_bed(ost_cues, elapsed, str(score_wav), ffmpeg=engine.ffmpeg)
            ost_score.mix_score_into_film(output["path"], str(score_wav), str(scored_mp4), ffmpeg=engine.ffmpeg, duck=project["mode"] == "dialogue")
            output = {**output, "path": str(scored_mp4)}
    if state.get("titles"):
        output = typography.composite_titles(engine,job,output,typography.shadow_titles(state))
    if hasattr(engine,"ffprobe"):
        streams = media.probe(output["path"], engine.ffprobe)["streams"]
        for kind in ("audio","video"):
            track = next((s for s in streams if s["codec_type"]==kind), {})
            if abs(float(track.get("duration",0))-elapsed)>0.15:
                raise ValueError("Assembled "+kind+" track does not match the director timeline.")
    film = studio._managed(project["id"], output, "video")
    return {**summary("Full cut ready for your final picture and sound review."), "timeline":timeline, "film":film, "ost_cues":ost_cues}


def apply_recheck(state,row,candidate,result,shot):
    """Replace a verdict, never count a second look as another generation."""
    key = row["id"]
    item = state["takes"][key]
    image = row.get("stage")=="image"
    if result["decision"]=="pass" and not image and not frame_review.passed(candidate["video"]):
        raise ValueError("A saved take requires a verified full scan.")
    if row.get("recheck"):
        row.setdefault("earlier_rechecks",[]).append(row["recheck"])
    row["review_version"] = saved_review.REVIEW_VERSION
    row["recheck"] = {"original":{k:row.pop(k) for k in (*result,"applied_correction","preserved") if k in row}}
    row.update(result)
    if result["decision"]=="pass":
        candidate["image_pass" if image else "video_pass"] = True
        if image:
            face_tracking.remember(candidate,result)
        state["takes"][key] = candidate
        if not image:
            state["screen_next"] = key
        return
    fix = repair_direction(shot,result)
    row["applied_correction"] = fix
    # Older attempts must not overwrite the latest diagnosis or guide.
    if (item.get("rejected") or {}).get("sha256")!=row["sha256"]:
        return
    if any(v["decision"]=="uncertain" for v in result.get("panel",[])):
        item["hold"]=dict(family=row["stage"],panel=True,reason=result["evidence"])
        row["applied_correction"]="Original retained pending agreement."
        return
    if item.get("hold"):
        item["hold"]["reason"]=result["evidence"]+" Next step: "+fix
    if image:
        item.update(repair=fix,preserve=staging.preserve(candidate,result))
        if item.get("deferred"):
            item["deferred"]["reason"]=result["evidence"]+" Next step: "+fix
        return
    item["rejected"] = candidate["video"]
    item.update(motion_fix=fix,motion_checks=result["checks"],preserve=staging.preserve(candidate,result))
    for k in ("blocking","shooting_plan"):
        item.pop(k,None)
    if item.get("deferred"):
        item["deferred"]["reason"] = result["evidence"]+" Next step: "+fix
    if restage_repeated(state,shot,item,row.get("guide_sha256")):
        return
    if (guide_failure(result) or repair_memory.rejected_opening(result)
            or result["checks"].get("screen_layout")=="uncertain"):
        rebuild_guide(item,shot,result)
        row["applied_correction"]="Rebuild the starting image. "+item["repair"]
        item["source_revision"]="-recheck-"+row["sha256"][:16]
    elif candidate.get("image_pass") and not item.get("image"):
        item.update(image=candidate["image"],image_pass=True,references=candidate.get("references",[]))
        item.pop("repair",None)


def prepare_recovery(item,shot,project,index,state=None):
    """Refresh stale guide choices from earlier versions before the next review."""
    item.update(recovery=True, attempts={})
    assets = {k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
    scene = bible.scene_for(project,index)
    if item.get("composition_reference"):
        scene = {**scene,"use":"reference","image":item["composition_reference"]}
    if shot["relation"]=="continue":
        return
    if project.get("shots") and item.get("motion_checks",{}).get("edit_exit")=="fail":
        _,outgoing = edit_continuity.arrival_cues(project["shots"],index)
        if outgoing and scene.get("use")!="start":
            # Repeated failed exits can be baked into an otherwise approved guide.
            for key in ("image_pass","image","references","blocking","shooting_plan"):
                item.pop(key,None)
            item.update(fresh=True,repair="Keep the opening light subdued. Preserve legible distant landmarks at the requested scale.",
                        motion_fix=outgoing["exit"])
    if shot_conditioning.surface_insert(shot) and item.get("motion_checks",{}).get("framing")=="fail":
        item["motion_fix"] = shot_conditioning.direction_rules(shot,assets)
        item.pop("image_pass",None)
        item.pop("image",None)
        item.pop("references",None)
    if str(item.get("repair","")).lower()=="none":
        item.pop("repair",None)
    if scene.get("use")=="start" and scene.get("image") and not item.get("image") and not item.get("body_restage") and not item.get("restage"):
        digest = scene["image"].get("sha256")
        if repair_memory.rejected_opening({"checks":item.get("motion_checks",{})}) or (state and digest and (
                repair_memory.failed_guide(state,shot["id"],digest) or
                any(r.get("sha256")==digest for r in repair_memory.failures(state,shot["id"],"image")))):
            item["fresh"] = True
            return
        # Re-check the supplied opening under the current rules. A reference
        # never substitutes for a successful review.
        item["image"] = scene["image"]
        item["references"] = reference_labels(item["image"],assets)
        item.pop("image_pass",None)


def reference_labels(image, assets):
    names = {r.get("sha256"):a["name"] for a in assets.values() for r in a.get("images",[]) if r.get("sha256")}
    for a in assets.values():
        actor = a.get("performer")
        if actor:
            names.update({r["sha256"]:actor["name"]+" → "+a["name"] for r in actor["images"] if r.get("sha256")})
    references=image.get("conditioning",{}).get("references",[])
    if (image.get("still_profile") or {}).get("id")=="qwen":
        from .still_models import portrait_order
        references=[references[i] for i in portrait_order(references)]
    return [{"name":names.get(r.get("sha256"),"Scene"),"role":r.get("role"),"path":r["path"]}
            for r in references]


def matching_references(image, shot, assets, style, scene=None):
    manifest = image.get("conditioning",{})
    if (image.get("quality") or {}).get("decision") == "repair":
        return False
    cast = sorted(set(shot["incoming"]["cast"]) | set(shot["outgoing"]["cast"]))
    if manifest.get("visible_cast", cast) != cast:
        return False
    guide = None if shot_conditioning.restage_body(shot,assets) else (scene or {}).get("image")
    _, expected = shot_conditioning.image_inputs(shot, assets, style, int(bool(guide)))
    if guide:
        expected.append(guide)
    found = [r.get("sha256") for r in manifest.get("references",[])]
    return bool(manifest) and all(found) and found == [r.get("sha256") for r in expected]


def guide_failure(outcome):
    checks = outcome.get("checks",{})
    return visual_review.build_problem(checks) or any(
        checks.get(k)=="fail" for k in ("cast","identity","wardrobe","anatomy","face_match","performer_match","animal_match","hand_and_limb_integrity","screen_layout")
    )


def retry_strategy(family, number, checks):
    """Vary staging and timing without changing the scripted event or camera angle."""
    if family=="image":
        return [
            "Simplify the background. Separate the scripted subjects and props with clear outlines.",
            "Restage the same view with clear foreground and background planes. Separate overlapping contours.",
            "Reconstruct the shot from the published references. Prioritize the exact silhouette and the landmarks in the script.",
            "Use simple directional light and uncluttered negative space. Preserve the original camera axis and framing."
        ][min(number-2,3)]
    timing = [
        "Start in the approved pose. Ease into the main action and settle smoothly at the requested endpoint.",
        "Use one continuous movement at a measured pace. Keep all secondary movement minimal.",
        "Stage the principal action in the middle of the take with a clear lead-in and a stable finish.",
        "Use the smallest movement that completes the scripted action. Preserve the starting frame's geometry."
    ][min(number-2,3)]
    if any(checks.get(k)=="fail" for k in ("identity","wardrobe","anatomy","cast","proportions","face_match","animal_match","hand_and_limb_integrity","anatomical_motion")):
        timing += " Maintain the opening silhouette, face, coat/fabric color, five-finger hand anatomy and exact cast through every frame."
    if checks.get("stability")=="fail" or checks.get("continuity")=="fail":
        timing += " Match the preceding boundary with steady exposure, constant lens and consistent screen direction."
    return timing


def restage_repeated(state,shot,take,digest,engine=None):
    if (shot.get("relation")=="continue" or take.get("video_pass") or take.get("video")
            or (take.get("image") and take["image"].get("sha256")!=digest)):
        return False
    pattern = repair_memory.repeated_setup(state,shot["id"],digest)
    if not pattern:
        return False
    if repair_memory.late_motion_only(state,shot["id"],digest):
        return False
    if engine and not repair_memory.failed_guide(state,shot["id"],digest):
        from . import h3
        settings=getattr(engine,"config",{}).get("video",{})
        if (settings.get("h3_motion_retries") and h3.retry(state,shot,take,settings)
                and h3.installed(engine.client)):
            return False
    reason = "Rebuild the starting image after repeated " + ", ".join(pattern["faults"]) + " failures."
    for row in state["reviews"]:
        if row["id"]!=shot["id"]:
            continue
        if row.get("stage")=="image" and row.get("sha256")==digest and row.get("decision")=="pass":
            row.setdefault("withdrawn",reason)
        if row.get("sha256")==pattern["renders"][-1]:
            row["applied_correction"]=reason+" "+" ".join(opening_review.cues(shot,pattern))
    rebuild_guide(take,shot,{"checks":{},"correction":reason})
    take.update(restage=pattern, source_revision="-restage-"+str(uuid.uuid4()),
                preserve={k:v for k,v in take.get("preserve",{}).items() if k in ("light","air","mood")})
    for field in ("motion_fix","repair"):
        take.pop(field,None)
    return True


def rebuild_guide(take, shot, outcome):
    old = take.pop("image",{})
    refs = old.get("conditioning",{}).get("references",[])
    take["simplify_cast"] = (outcome.get("checks",{}).get("cast")=="fail"
                             and (take.get("simplify_cast") or len(refs)>len(shot["asset_ids"])))
    for field in ("image_pass","video_pass","video","references","blocking","shooting_plan"):
        take.pop(field,None)
    take.get("preserve",{}).pop("opening",None)
    take["fresh"] = True
    take["repair"] = repair_direction(shot,outcome)


def ending_direction(shot):
    steps = ["Complete the scripted action early enough to hold the final pose and camera focus through the last frame."]
    text = shot.get("original_motion_prompt") or shot.get("motion_prompt","")
    gaze, focus = visual_review.ground_cues(text)
    if gaze:
        steps.append("Chin and gaze lower toward the ground and stay down.")
    if focus:
        target = "the footprints on the ground" if re.search(r"脚印|腳印|鞋印|足迹|足跡|footprints?",text,re.I) else "the ground"
        steps.append(f"Tilt down and rack focus to {target}. Hold its surface sharp at the end.")
    return " ".join(steps)


def repair_direction(shot, outcome):
    from . import face_tracking
    checks=outcome.get("checks",{})
    fixes={}
    if checks.get("incidental_face") in ("fail","uncertain"):
        fixes["incidental_face"]=face_tracking.EXTRA_FIX
    if outcome.get("face_verdicts") and checks.get("face_continuity") in ("fail","uncertain"):
        fixes["face_continuity"]=face_tracking.CORRECTION
    if not fixes:
        return primary_correction(shot,outcome)
    other={k:v for k,v in checks.items() if k not in fixes}
    base=""
    if any(v in ("fail","uncertain") for v in other.values()):
        base=primary_correction(shot,{**outcome,"checks":other})
    return " ".join([base]+[cue for cue in fixes.values() if cue not in base]).strip()


def primary_correction(shot,outcome):
    if any(outcome.get("checks",{}).get(k) in ("fail","uncertain") for k in ("scene_lighting","scene_causality","scene_surroundings","prop_connection","silhouette_match","dramatic_beat","tether_slack")) and outcome.get("correction"):
        return outcome["correction"]
    if outcome.get("checks",{}).get("relative_height") in ("fail","uncertain"):
        return "Maintain the Bible height gap at matching depth. Anchor both performers to the same ground plane and stable set landmarks."
    still_checks={"opening_pose","opening_hand_scale","opening_turn","opening_attention","opening_grip"}
    if any((k in still_checks or k.startswith(("opening_face_","opening_eyes_","opening_gaze_","opening_hair_"))) and v!="pass"
           for k,v in outcome.get("checks",{}).items()) and outcome.get("correction"):
        return outcome["correction"]
    if (outcome.get("frame_review") or {}).get("motion_uncertain"):
        return outcome["correction"]
    if (outcome.get("checks",{}).get("hand_continuity")=="fail" and outcome.get("correction")
            and re.search(r"close.up|macro|insert|POV|特写|特寫|第一人",shot.get("image_prompt",""),re.I)):
        return outcome.get("correction","").replace(
            "Show the connected wrist, elbow and shoulder through the motion.",
            "Keep the wrist and thumb orientation readable within the prescribed crop.")
    if (outcome.get("checks",{}).get("face_continuity") in ("fail","uncertain")
            or "face_distortion" in outcome.get("frame_review",{}).get("issues",{})):
        from . import face_tracking
        return face_tracking.CORRECTION
    if outcome.get("checks",{}).get("performer_match") in ("fail","uncertain"):
        return ("Restage the visible silhouette against the linked body reference. Separate the hair outline "
                "and shoulders from the background, keeping the role's own clothing and exact face visibility.")
    if outcome.get("checks",{}).get("camera_motion")=="fail":
        return outcome["correction"]
    if outcome.get("checks",{}).get("screen_layout") in ("fail","uncertain") and edit_continuity.layout(shot):
        return "Restore the scripted opening positions as seen by the camera. "+edit_continuity.layout(shot)
    if outcome.get("checks",{}).get("frame_continuity")=="fail":
        return outcome["correction"]
    if any(outcome.get("checks",{}).get(k) in ("fail","uncertain") for k in ("edit_entry","edit_exit")) and outcome.get("correction"):
        return outcome["correction"]
    if outcome.get("checks",{}).get("set_scale") in ("fail","uncertain"):
        return ("Restage at natural seated or standing eye level as scripted. Use a medium view, show torso "
                "and elbow height relative to the surface, restore adult-size furniture and hand-sized props, "
                "and move the camera back to reduce foreground distortion. Preserve the prescribed body and angle.")
    if any(outcome.get("checks",{}).get(k) in {"fail","uncertain"} for k in ("physical_evidence","physical_logic","opening_contact")) and outcome.get("correction"):
        if outcome["checks"].get("action_completion") in {"fail","uncertain"}:
            return ending_direction(shot)+" "+outcome["correction"]
        return outcome["correction"]
    if outcome.get("checks",{}).get("face_visibility") in {"fail","uncertain"}:
        return outcome["correction"]
    # Observations often describe an unwanted subject. Never feed that account
    # back as a positive prompt, especially when the intended cast is empty.
    if shot_conditioning.empty_cast(shot):
        if shot_conditioning.surface_insert(shot):
            return "Keep a tight view of the requested surface. Match the authored composition and lighting progression, including the final transition."
        if shot_conditioning.camera_only(shot):
            return ("Keep the lens path unobstructed. Track only the original surfaces, light and reflections. "
                    "Use smooth camera motion with a gentle stop on the scripted detail.")
        if outcome.get("checks",{}).get("stability")=="fail":
            return "Hold readable exposure and continuous lighting through the last frame of the empty setting."
        return ("Keep the setting completely unoccupied for the entire shot. "
                "Animate only the specified environmental motion. Preserve the opening "
                "exposure and background detail through the last frame.")
    checks = outcome.get("checks",{})
    if checks.get("cast")=="fail":
        return ("Compose the scene with only the specified visible cast. Keep the entire background, "
                "doorways and far end of the scene completely unoccupied. Preserve the requested camera angle.")
    if visual_review.build_problem(checks):
        return ("Rebuild the pose from the published full-body character views. Preserve each person's stated age, height, "
                "head-to-shoulder ratio, torso length and full leg-to-torso proportions (keep long legs long and never compress "
                "limbs unless required by a scripted special angle). Separate overlapping joints and keep the scripted viewpoint.")
    if shot_conditioning.rear_view(shot):
        return ("Match the approved back view, hair silhouette, fabric texture, proportions and footwear. "
                "Use a smooth steady tracking speed and stable exposure. "+(outcome.get("correction") or ""))
    steps = []
    if checks.get("animal_match") in {"fail","uncertain"}:
        steps.append("Match the animal's published Bible reference strictly: preserve exact species, breed, base coat/fur color (never let scene lighting shift black fur to yellow or brown), markings, ear/tail shape and natural limb count.")
    if checks.get("hand_and_limb_integrity") in {"fail","uncertain"}:
        steps.append("Render clean natural anatomy with exactly five well-separated fingers (one thumb and four fingers) on every visible human hand, clear knuckles and natural limb/paw count with zero extra or fused digits.")
    if checks.get("facial_naturalness") in {"fail","uncertain"}:
        steps.append("Render symmetrical, natural eyes with matching size, crisp eyelids and single round pupils converging together on the scripted gaze target. Keep facial landmarks stable as the head turns and ease into the specified expression.")
    if any(checks.get(k) in {"fail","uncertain"} for k in ("anatomy","anatomical_motion")):
        steps.append("Use the original build, natural head-to-shoulder, leg-to-torso and hand-to-forearm ratios, five-finger hands, continuous wrist and elbow articulation and stable limb lengths in perspective.")
    if checks.get("face_match") in {"fail","uncertain"}:
        steps.append("Preserve the exact named character's original Bible portrait — bone structure, eye shape, nose bridge, skin tone, hairline and heritage — never substitute a stranger or foreign face across angles or turns.")
    if checks.get("action_completion") in {"fail","uncertain"}:
        steps.append(ending_direction(shot))
    return " ".join(steps) or outcome["correction"] or "Preserve the approved cast and framing throughout the action."


def dark_transition(frames, direction):
    if re.search(r"fade.{0,20}(black|dark)|blackout|cut to black|淡出|黑场|黑場|渐黑|漸黑|切全?黑|彻底熄灭|徹底熄滅|由明转黑",direction,re.I):
        return False
    levels = []
    for item in frames:
        with Image.open(media.verify(item)) as im:
            luma = im.convert("L")
            levels.append((ImageStat.Stat(luma).mean[0], sum(luma.histogram()[:12])/(im.width*im.height)))
    return max(mean for mean,_ in levels)>35 and any(fraction>.985 for _,fraction in levels)


def check_take(engine, job, shot, project, take, family, previous):
    if family=="image" and take["image"].get("sha256") in take.get("rejected_portraits",[]):
        return {"decision":"repair","checks":{"face_match":"fail"},
                "evidence":"This starting image was withdrawn for a facial defect or character mismatch.",
                "correction":"Rebuild the cast from the individual Bible portraits."}
    if (family=="image" and take.get("restage") and take["image"]["sha256"]==take["restage"]["guide"]):
        return {"decision":"repair","checks":{"opening_pose":"fail"},
                "evidence":"This is the same starting image withdrawn after repeated failures.",
                "correction":opening_review.cues(shot,take["restage"])[0]}
    candidates = take["video"]["review_frames"] if family=="video" else [take["image"]]
    scan = take["video"].get("frame_review",{}) if family=="video" else {}
    if scan and getattr(engine,"scans_every_frame",False) is True:
        fault = camera_motion.mismatch(shot,take.get("shooting_plan") or {},take["video"])
        if fault:
            return fault
    if scan.get("confirm"):
        numbers,candidates = frame_review.comparison_images(engine,job,take["video"],scan)
    if family=="video" and len(candidates)<3:
        raise ValueError("Video review needs start, middle and end frames.")
    if family=="video" and getattr(engine,"plans_edits",False) is True:
        shots = project.get("shots") or [shot]
        index = next(i for i,s in enumerate(shots) if s["id"]==shot["id"])
        fault = edit_continuity.check_edges(engine,take["video"],shots,index)
        if fault:
            return fault
    if family=="video" and dark_transition(candidates,shot["motion_prompt"]):
        return {"decision":"repair","checks":{"stability":"fail"},
                "evidence":"A sampled frame went almost completely black during a visible shot.",
                "correction":"Maintain readable exposure through the final frame without fading out."}
    targets = edit_continuity.layout_targets(shot) if shot["relation"]!="continue" else {}
    if targets and getattr(engine,"scans_every_frame",False) is True:
        labels = edit_continuity.layout_labels(shot,project["assets"],targets)
        key = "layout-v2-"+contracts.digest([labels,candidates[0]["sha256"]])
        observed = engine.survey_layout(child(job,key),candidates[0],labels)
        fault = edit_continuity.layout_failure(targets,observed)
        if fault and hasattr(type(engine),"survey_full_layout"):
            whole = engine.survey_full_layout(child(job,"full-"+key),candidates[0],labels)
            fault = edit_continuity.confirm_layout(targets,observed,whole)
        if fault:
            return fault
    absence = ""
    if shot_conditioning.empty_cast(shot) and hasattr(engine,"survey_cast"):
        inventory = engine.survey_cast(child(job,"cast-survey"),
            [(f"Frame {i+1}",item) for i,item in enumerate(candidates)])
        if inventory.get("people")!="absent" or not str(inventory.get("evidence","")).strip():
            found = inventory.get("people")=="present"
            return {"decision":"repair" if found else "uncertain","checks":{"cast":"fail" if found else "uncertain"},
                    "evidence":"This shot requires an empty setting. "+str(inventory.get("evidence",""))[:600],
                    "correction":"Keep the reviewed empty setting and correct the motion." if family=="video" else "Rebuild the empty setting before animating it."}
        absence = inventory["evidence"]
    assets = film_skills.cast_for_shot(shot,project)
    index = next((i for i,s in enumerate(project.get("shots",[])) if s["id"]==shot["id"]),0)
    scene = bible.scene_for(project,index)
    if take.get("composition_reference"):
        scene = {**scene,"use":"reference","image":take["composition_reference"]}
        if take.get("surface_parent"):
            shot = {**shot,"composition_reference":take["composition_reference"],"surface_parent":take["surface_parent"]}
    people = shot_conditioning.required_people(shot, assets)
    policy = face_visibility.resolve(shot,assets,people,scene,project,index)
    plan = edit_continuity.physical_plan({**project,"shots":project.get("shots") or [shot]},index,assets,scene)
    shot = {**shot, "face_policy":policy}
    if take.get("body_restage"):
        spec_shot = {**shot,"body_restage":True}
        if shot_conditioning.restage_body(spec_shot,assets):
            scene = {}
            shot = spec_shot
    _, references = shot_conditioning.image_inputs(shot, assets, project["style"],int(bool(scene.get("image"))))
    references, faces = visual_review.human_references(shot,assets,people,references)
    subjects = shot_conditioning.visible_characters(shot,assets)
    if any(not any(r in assets[key].get("images",[]) for r in references) for key in subjects):
        raise ValueError("A visible character is missing a published reference. Check the character bible.")
    insert = any(r["mode"] in {"mouth","insert"} for r in policy.values())
    if family=="image" and not insert and shot_conditioning.solo(shot,assets) and hasattr(engine,"survey_cast"):
        inventory = engine.survey_cast(child(job,"solo-survey"),[("Image",take["image"])],solo=True)
        count = inventory.get("people")
        evidence = str(inventory.get("evidence") or "").strip()
        if count!="one" or not evidence:
            failed = count in ("none","multiple")
            return {"decision":"repair" if failed else "uncertain","checks":{"cast":"fail" if failed else "uncertain"},
                    "evidence":"Expected one visible person. "+evidence[:600],
                    "correction":"Recompose with the named person alone in an otherwise empty setting."}
    images = [("Bible reference for "+shot_conditioning.reference_name(r,assets)
               +" · "+str(r.get("role") or "appearance").replace("_"," "),r)
              for r in references]
    guide = scene.get("image")
    if guide and guide.get("sha256")!=take["image"].get("sha256"):
        images.append(("Authored scene composition and lighting",guide))
    temporal = family == "video"
    if previous and shot["relation"]!="new_scene":
        images.append(("Previous ending", previous["review_frames"][-1]))
    if temporal:
        frames = candidates
        if (plan and (plan.get("tether") or {}).get("reveal_by") and scan.get("tether_first",1)>1 and
                not (plan.get("props") or plan.get("wall") or plan.get("door") or plan.get("worn"))):
            # The camera starts on the preceding gatepost. Trace slack on the actual first exposed
            # frame, never on the reference still. Keep frame one for all general film checks.
            first=scan["tether_first"]
            if not scan.get("confirm") or numbers[0]<first and all(n>=first for n in numbers[1:]):
                _,shown=frame_review.comparison_images(engine,job,take["video"],scan,[first])
                images.append(("First exposed tether",shown[0]))
        images.append(("Starting guide",take["image"]))
        images.extend((f"Candidate frame {i+1}",frame) for i,frame in enumerate(frames))
    else:
        images.append(("Candidate image",take["image"]))
    spec = {key:shot[key] for key in ("image_prompt","motion_prompt","incoming","outgoing","relation")}
    if shot.get("shot_direction"):
        spec["shot_direction"] = shot["shot_direction"]
        spec["direction_scope"] = "Latest creative intent for this shot only. Preserve all identity, anatomy, continuity and physical checks. Judge independently."
    if shot.get("allow_contact"):
        spec["handoff_start"] = opening_review.CONTACT
    for key,guide in shot.get("prop_context",{}).items():
        name=assets[key]["name"]
        images.insert(0,("Earlier scale reference only for "+name+" (ignore earlier cast)",guide))
        spec.setdefault("prop_scale",[]).append(name)
    if shot.get("rain_carry"):
        spec["rain_carry"]=True
        if shot.get("weather_reference"):
            images.insert(0,("Previous weather only (ignore cast and framing)",shot["weather_reference"]))
    if temporal and (order:=visual_review.reaction_order(shot)):
        spec["reaction_order"]=order
    from . import scene_logic
    spec["film_skills"]=film_skills.select(shot)
    spec["authored_direction"]=scene_logic.direction(shot,scene,temporal)
    if temporal and shot.get("single_take"):
        spec["single_take"] = shot["single_take"]
    if shot.get("production_bible"):
        spec["blocking_marks"] = production_bible.cue(shot["production_bible"],temporal)
    if edit_continuity.layout(shot) and shot["relation"]!="continue":
        spec["screen_layout"] = edit_continuity.layout(shot)
    if scan.get("confirm"):
        issues = dict(scan["confirm"])
        if absence:
            issues.pop("identity_drift",None)
        spec["compare_frames"] = {"source":numbers,"issues":issues,"contacts":scan["contact_frames"]}
    if shot.get("edit_entry") and shot["relation"]!="continue":
        spec["edit_entry"] = shot["edit_entry"]
        spec["arrival_entry"] = shot.get("arrival_entry",False)
    if temporal and shot.get("edit_exit"):
        spec["edit_exit"] = shot["edit_lead"]+" "+shot["edit_exit"]
    if temporal and shot_conditioning.camera_approach(shot["motion_prompt"]):
        spec["camera_approach"] = True
    spec.update(visible_cast=list(dict.fromkeys(shot["incoming"]["cast"]+shot["outgoing"]["cast"])), style=project["style"],
                exact_text=[a["design_spec"]["exact_text"] for a in assets.values() if (a.get("design_spec") or {}).get("exact_text")])
    plan_for_review = shot.get("scene_plan") or (project.get("storyline")[index].get("scene_plan") if index < len(project.get("storyline") or []) else None) or (scene.get("scene_plan") if scene else None)
    if take.get("shooting_plan"):
        plan_for_review = staging.review_plan(take["shooting_plan"],(plan_for_review or {}).get("story"),temporal)
    review_plan = scene_blueprint.review_contract(plan_for_review, temporal)
    if review_plan:
        spec["scene_plan"] = review_plan
    spec["required_people"] = [assets[key]["name"] for key in people]
    spec["performers"] = [shot_conditioning.performer_cue(assets[key]) for key in people
                          if shot_conditioning.performer_view(shot,key,assets[key])]
    if people:
        spec["scale_cue"] = scene_expansion.scale_cue(shot,assets)
    if take.get("blocking"):
        spec["staging"] = staging.direction(take.get("shooting_plan") or take["blocking"],temporal)
        performance=take.get("shooting_plan") or take["blocking"]
        if temporal and performance.get("visual_cue"):
            spec["visual_cue"]=performance["visual_cue"]
            if performance.get("story_need"):
                spec["story_need"]=performance["story_need"]
    if plan:
        if plan.get("worn"):
            # Identify the wearer without revealing the answer through a face
            # description that may itself name the accessory.
            plan = {**plan,"appearance":{
                key:{field:str((assets[key].get("design_spec") or {}).get(field,""))[:120]
                     for field in ("hair","outfit")} for key in plan["actors"]}}
        spec["physical_plan"] = plan
        spec["physical_direction"] = physical_logic.direction(plan,temporal)
    concealed = {r["name"] for r in policy.values() if face_visibility.stage(r,temporal) in face_visibility.CONCEALED}
    spec["face_references"] = [name for name in faces if name not in concealed]
    if policy:
        spec["face_policy"] = policy
        spec["mandatory_framing"] = face_visibility.direction(policy,temporal)
        spec["identity_rule"] = "Judge deliberately concealed actors by visible costume, hair and silhouette only. For inserts judge only the visible detail, anatomy and sleeve. Never require a portrait or a wider view."
    spec["body_restage"] = shot_conditioning.restage_body(shot,assets)
    spec["concealed_face"] = not spec["face_references"] if policy else visual_review.hidden_face(shot)
    spec["build_references"] = shot_conditioning.build_profiles(shot,assets)
    height=shot_conditioning.relative_height(shot,assets)
    if height:
        spec["relative_height"]=height
    spec["required_animals"] = [assets[key]["name"] for key in subjects if key not in people]
    if spec["required_animals"]:
        spec["animal_profiles"] = visual_review.animal_profiles(shot, assets)
    angle = visual_review.special_angle({**shot, "scene_plan": plan_for_review})
    if angle:
        spec["special_angle"] = angle
    row_for_review = project.get("storyline")[index] if index < len(project.get("storyline") or []) else None
    voice_model = (getattr(engine, "config", None) or {}).get("music_analysis", {}).get("voice_gender_model") or None
    audio_path = (take.get("audio") or {}).get("path") if isinstance(take.get("audio"), dict) else None
    if temporal:
        detected_audio_gender = None
        if (not shot.get("vocal_gender") and not (row_for_review or {}).get("vocal_gender")
                and getattr(engine, "checks_voice_gender", False) is True and audio_path):
            try:
                detected = voice_gender.classify_wav(audio_path, model_path=voice_model)
                if detected.get("gender") in voice_gender.BINARY_GENDERS and float(detected.get("confidence") or 0) >= 0.72:
                    detected_audio_gender = detected["gender"]
            except (OSError, ValueError):
                detected_audio_gender = None
        vcontract = voice_gender.shot_voice_contract(shot, assets, row=row_for_review, audio_gender=detected_audio_gender)
        if vcontract:
            spec["voice_contract"] = vcontract
    spec["shot_rules"] = shot_conditioning.direction_rules(shot,assets,temporal)
    if not temporal:
        spec["subsequent_motion"] = spec.pop("motion_prompt")
        spec["review_stage"] = "Opening frame only. Do not require the final action yet."
    elif shot_conditioning.handoff(shot):
        spec["check_transfer"] = "Check who has the object after release. Reject duplication or a lost handoff. An intended foreground wipe is not permission to change identity."
    if not insert and shot_conditioning.solo(shot,assets):
        spec["cast_limit"] = "Exactly one person per candidate frame, including distant figures. Alternate bible views show the same person."
    if any(r.get("role")=="identity_photo" for r in references):
        spec["match_photo"] = True
    animal_views=[]
    if not temporal and len(subjects)==1 and not people and spec.get("required_animals"):
        animal=assets[next(iter(subjects))]
        for role in ("identity_photo","full_body_profile"):
            photo=next((r for r in animal.get("images",[]) if r.get("role")==role),None)
            if photo:
                animal_views.append((role,photo))
    result = inspect(engine,job,images,spec,temporal,animal_views)
    if (not temporal and hasattr(type(engine),"survey_opening")
            and (result["decision"]=="pass" or local_repair.problem(result["checks"])
                 or (result["checks"].get("cast")=="pass" and result["checks"].get("framing")=="pass"
                     and not local_repair.structural(result["checks"]) and result["decision"]=="repair"))):
        opening_review.check(engine,job,shot,assets,people,spec,take["image"],result)
    if temporal and getattr(engine, "checks_voice_gender", False) is True and audio_path:
        try:
            mismatch = voice_gender.verify_audio_gender(shot, assets, audio_path, row=row_for_review, model_path=voice_model)
        except (OSError, ValueError):
            mismatch = None
        if mismatch:
            result.setdefault("checks", {})["voice_gender_match"] = "fail"
            result["decision"] = "fail"
            result["findings"] = {**result.get("findings", {}), "voice_gender_match": mismatch["reason"]}
            result["evidence"] = (result.get("evidence", "") + " " + mismatch["reason"]).strip()
            result["correction"] = (
                (result.get("correction", "") + " ").strip()
                + f"Match the {mismatch['expected_gender']} character's voice (or add an explicit scripted voice exception if intentional)."
            ).strip()
    if absence and "identity_drift" in scan.get("confirm",{}) and result["checks"].get("cast")=="pass":
        # Both the blind inventory and the main review verified an empty set.
        result["checks"]["confirm_identity_drift"] = "pass"
        result["findings"] = {**result.get("findings",{}),"confirm_identity_drift":absence}
    result["review_references"] = reference_labels({"conditioning":{"references":references}}, assets)
    return result
