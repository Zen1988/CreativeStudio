"""Production state machine: user approvals, frozen jobs and bounded retries."""

import copy
import json
import re
import secrets
import uuid
import threading
import urllib.error
from pathlib import Path
from typing import Any

from studio.atomic_write import atomic_write_json, atomic_write_text

from . import contracts, media, workflows
from .comfy import Pending, Uncertain
from .store import Conflict, Store
from .planning_context import music_summary, plan_context
from . import storyline, director, bible, direction_prompt
from . import music_map
from . import shot_conditioning
from . import image_quality
from . import release_control
from . import lora_training, character_angles, preparation
from . import bible_expander, scene_blueprint, voice_casting, ost_score, series_vault, singing_voice


class Studio:
    def __init__(self, store: Store, engine) -> None:
        self.store, self.engine = store, engine
        self._bulk_lock = threading.Lock()

    def project_root(self, project_id: str) -> Path:
        # Validate ID against the database before forming any filesystem path.
        self.store.get(project_id)
        path = self.store.root / "projects" / project_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def status(self, project_id: str) -> dict:
        positions = self.store.queue_positions()
        jobs = []
        root = self.project_root(project_id)
        for job in self.store.summaries(project_id):
            brief = {key: job[key] for key in ("id", "kind", "status", "error", "created")}
            brief.update(payload={"target": job["target"] or ""}, queue_position=positions.get(job["id"]))
            progress = root/"jobs"/job["id"]/"planning_progress.json"
            if progress.exists():
                try:
                    brief["progress"] = json.loads(progress.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    pass
            audio_progress = root/"jobs"/job["id"]/"analysis_progress.json"
            if audio_progress.exists():
                try:
                    brief["progress"] = json.loads(audio_progress.read_text(encoding="utf-8"))
                except (ValueError,OSError):
                    pass
            training_progress=root/'jobs'/job['id']/'training_progress.json'
            if training_progress.exists():
                try: brief['progress']=json.loads(training_progress.read_text(encoding='utf-8'))
                except (ValueError,OSError): pass
            if job['kind']=='train_lora':
                log=root/'jobs'/job['id']/'training.log'
                if log.exists():
                    with log.open('rb') as source:
                        source.seek(max(0,log.stat().st_size-4000))
                        brief['log_tail']=source.read().decode('utf-8',errors='replace')
            jobs.append(brief)
        project = self.store.get(project_id)
        latest = next((j for j in jobs if j["kind"]=="direct"), None)
        if not latest and project.get("plan_approved"):
            opening = []
            for i,shot in enumerate(project["shots"][:2]):
                assets = {k:project["assets"][k]["approved"] for k in shot["asset_ids"]}
                if not all(assets.values()):
                    continue
                scene = bible.scene_for(project,i)
                _, refs = shot_conditioning.image_inputs(shot,assets,project["style"],int(bool(scene.get("image"))))
                if scene.get("image"):
                    refs.append(scene["image"])
                labels = director.reference_labels({"conditioning":{"references":refs}},assets)
                guide = shot.get("keyframe") or shot.get("candidate_image") or {}
                opening.append({"id":shot["id"],"references":labels,
                                "summary":project["storyline"][i]["summary"] if i<len(project["storyline"]) else shot["motion_prompt"],
                                "guide":guide.get("path") if director.matching_references(guide,shot,assets,project["style"],scene) else None})
            project["opening"] = opening
        if latest and latest["status"] != "cancelled":
            try:
                active_cut=project.get("director") or {}
                checkpoint=active_cut.get("checkpoint") if active_cut.get("job")==latest["id"] else None
                project["screening"] = director.screening(root/"jobs"/(checkpoint or latest["id"]), latest)
            except (OSError, ValueError, KeyError):
                project["screening"] = {**latest, "clips":[], "saved":False,
                                        "error":"Could not read the director checkpoint."}
        if project.get("director"):
            project["director"]["current"] = project["director"]["basis"] == director.basis(project)
        mapping = project["music"].get("alignment") or {}
        project['release_audit']=release_control.audit(project)
        project["preparation"]=preparation.readiness(project)
        project['trainer_status']=lora_training.backend_status(getattr(self.engine,'config',{}).get('lora_training',{}))
        project['singing_status']=singing_voice.backend_status(getattr(self.engine,'config',{}))
        project['image_model']=getattr(self.engine,'config',{}).get('image',{}).get('unet_name','')
        project['series_vaults']=series_vault.list_vaults(self.store.root)
        project['novel_readiness']=series_vault.novel_readiness(project)
        for shot in project['shots']:
            try:
                release_control.require_keyframe(shot)
                shot['keyframe_review_current']=True
            except ValueError:
                shot['keyframe_review_current']=False
        project["song_timing_current"] = project["mode"] != "music" or not project["music"].get("lyrics_applicable") or bool(mapping.get("approved") and project.get("storyline_music_map") == music_map.signature(mapping))
        return {"project": project, "jobs": jobs,
                "capabilities": contracts.CAPABILITIES}

    def create(self, data: dict, imported=None) -> dict:
        music = copy.deepcopy(data.get("music"))
        if data.get("mode") == "music":
            if not isinstance(music, dict) or music.get("source") not in {"external", "generate"}:
                raise ValueError("Music intake: choose external music or generation first.")
            if music.get("lyrics_applicable") and not str(music.get("lyrics", "")).strip():
                raise ValueError("Provide lyrics, or mark lyrics not applicable.")
            if music["source"] == "external" and not music.get("input_path"):
                raise ValueError("Choose the external music file before visual planning.")
            if music["source"] == "generate" and not str(music.get("generation_prompt", "")).strip():
                raise ValueError("Describe the music to generate.")
            music["prepared"] = None
        story = str(data.get("story", ""))
        script_text = str(data.get("script_text", "") or "").strip()
        if len(story) > 12000 and not script_text:
            script_text = story.strip()
            story = story[:12000]
        script_pkg = None
        if script_text:
            chapters = scene_blueprint.split_chapters(script_text)
            active = max(1, min(len(chapters), int(data.get("active_chapter") or 1)))
            script_pkg = {"text": script_text, "chapters": chapters, "active_chapter": active, "source": "ui"}
            if not story.strip() and chapters:
                story = chapters[active - 1]["text"][:12000]
        def initialize(project):
            project["preparation_required"]=data.get("preparation_required") is True
            if data.get("workflow_mode") == "simple":
                project.update(workflow_mode="simple", autobuild=True, preparation_required=True)
            elif data.get("workflow_mode") == "advanced":
                project["workflow_mode"] = "advanced"
            root = self.store.root / "projects" / project["id"]
            if project["mode"] == "music" and music["source"] == "external":
                music["input"] = media.import_file(root, music["input_path"], "audio")
            if imported:
                bible.apply(project, root, imported, data.get("publish_references") is True)
            if script_pkg:
                project["script"] = copy.deepcopy(script_pkg)
            if data.get("chapter_handoff"):
                project["chapter_handoff"] = copy.deepcopy(data["chapter_handoff"])
            if data.get("world_continuity"):
                project["world_continuity"] = copy.deepcopy(data["world_continuity"])
        project=self.store.create(data.get("title", ""), story, data.get("mode", "dialogue"), music, initialize)
        if (imported and data.get("workflow_mode") != "advanced"
                and data.get("publish_references") is True and data.get("prepare_views",True)
                and hasattr(self.engine,"client") and character_angles.inputs(project,"")):
            try:
                self.queue(project,"reference_views","",{})
            except (ValueError,OSError,Conflict) as exc:
                message="Bible imported. Reference views were not queued. "+str(exc)[:180]
                project=self.store.update(project["id"],project["revision"],lambda p:p.update(waiting=message))
        return project

    def _save_datasets(self, project, requests, *, batch):
        """Validate all selections within one store revision. Never queue a job here."""
        if not isinstance(requests, list) or not requests:
            raise ValueError("Choose one or more reviewed datasets.")
        busy = {j["target"] for j in self.store.summaries(project["id"])
                if j["kind"] in {"train_lora", "evaluate_lora"} and j["status"] in {"queued", "running", "uncertain"}}
        assets = project["assets"]
        for row in requests:
            target = row.get("target") if isinstance(row, dict) else None
            asset = assets.get(target) if isinstance(target, str) else None
            if not asset or asset["kind"] not in lora_training.TRAINABLE_KINDS or not asset.get("approved"):
                raise ValueError("Publish the character, location or prop design before preparing its training dataset.")
            if character_angles.shared_performer(project, target):
                raise ValueError("This role shares its performer. Use the original cast dataset.")
            if target in busy:
                raise ValueError("Wait for this asset training/evaluation job before editing its dataset or binding.")
            if batch and (asset.get("lora_training") or {}).get("dataset_reviewed"):
                raise ValueError(f"{asset['name']} already has a saved dataset. Edit it individually.")
            try:
                spec = lora_training.settings(row, asset)
            except ValueError as exc:
                raise ValueError(f"{asset['name']} · {exc}") from exc
            if any(other["id"] != target and spec["trigger"] in {
                    (other.get("lora_training") or {}).get("trigger"), (other.get("active_lora") or {}).get("trigger")}
                   for other in assets.values()):
                raise ValueError("Each asset needs a different LoRA trigger. This trigger belongs to another asset.")
            asset["lora_training"] = spec

    def command(self, project_id: str, data: dict) -> dict:
        project = self.store.get(project_id)
        # A new independently named asset does not overwrite any existing asset.
        # Validate and insert it against the current document, even if GPU results
        # advanced the revision while its form was open.
        if data.get("revision") != project["revision"] and data.get("action") != "add_asset":
            raise Conflict("Project changed. Refresh before applying this action.")
        action = data.get("action")
        if action == "resume_director":
            job = self.store.job(data["target"])
            if job["project_id"] != project_id or job["kind"] != "direct" or job["payload"]["basis"] != director.basis(project):
                raise Conflict("This cut no longer matches the production. Start a new cut.")
            return {"job":self.store.resume_director(project_id, job["id"], project["revision"])}
        if action not in {"pause","cancel_job","direct"} and any(
                j["kind"]=="direct" and j["status"] in {"queued","running","uncertain"}
                for j in self.store.summaries(project_id)):
            raise Conflict("A director cut is in progress. Pause it and remove the waiting job before editing the production.")
        if action in ("preview_direction","apply_direction","discard_direction","direct") and any(
                j["kind"]=="preview_direction" and j["status"] in ("queued","running","uncertain")
                for j in self.store.summaries(project_id)):
            raise Conflict("Wait for the direction preview to finish.")
        if action=="preview_direction":
            return {"job":self.queue(project,action,"",data)}
        if action=="apply_direction":
            return {"project":direction_prompt.apply(self,project,data.get("target"))}
        if action=="discard_direction":
            if (project.get("direction_preview") or {}).get("id")!=data.get("target"):
                raise Conflict("Refresh the current preview.")
            return {"project":self.store.update(project_id,project["revision"],lambda p:p.pop("direction_preview"))}
        if action == "direct":
            preparation.require_ready(project)
            return {"job": director.queue(self, project, data)}
        if action == "sign_off":
            return {"project": director.sign_off(self, project, data)}
        if action=='stop_lora_training':
            job=self.store.job(data.get('target',''))
            if job['project_id']!=project_id or job['kind']!='train_lora' or job['status']!='running':
                raise ValueError('Choose this project\'s running LoRA training job to stop.')
            atomic_write_json(str(self.project_root(project_id)/'jobs'/job['id']/'cancel_training.json'),{'requested_by':'user'})
            return {'project':project}
        if action in {'train_lora','evaluate_lora','reference_views'}:
            return {'job':self.queue(project,action,data.get('target',''),data)}
        if action == 'queue_keyframes':
            jobs, skipped = [], []
            with self._bulk_lock:
                project = self.store.get(project_id)
                for index, shot in enumerate(project['shots']):
                    active = any(j['kind']=='shot_image' and j['payload'].get('target')==shot['id'] and j['status'] in {'queued','running','uncertain'} for j in self.store.jobs(project_id))
                    reason = ('already generated' if shot.get('candidate_image') or shot.get('keyframe') or shot.get('accepted') else
                              'already queued' if active else 'shot plan needs approval' if not shot.get('planning_approved') else
                              'needs preceding accepted clip' if index and shot['relation']=='continue' and not project['shots'][index-1].get('accepted') else '')
                    if reason:
                        skipped.append({'id':shot['id'],'reason':reason})
                        continue
                    jobs.append(self.queue(project,'shot_image',shot['id'],{}))
            return {'jobs':jobs,'skipped':skipped,'project':project}
        if action == "create_next_chapter":
            return {"project": self.create_next_chapter(project, data)}
        if action == "cancel_job":
            self.store.cancel_queued(project_id, data.get("target", ""))
            return {"project": project}
        if action in {"analyze", "expand_bible", "plan", "detail_plan", "replace_storyline", "prepare_music", "align_music", "voice_sample", "asset_image", "shot_audio", "shot_image", "shot_video", "review", "export", "generate_ost_theme", "convert_song_vocals"}:
            return {"job": self.queue(project, action, data.get("target", ""), data)}

        def mutate(p: dict) -> None:
            if action == "set_singing_model":
                asset = p["assets"].get(data.get("target"))
                if not asset or asset.get("kind") != "character":
                    raise ValueError("Select a character to attach a singing voice model.")
                spec = singing_voice.build_singing_model(asset, data)
                asset["singing_model"] = spec
                if asset.get("approved"):
                    asset["approved"]["singing_model"] = copy.deepcopy(spec)
                p["waiting"] = f"Locked {spec['backend']} singing voice model for {asset['name']}."
                return
            if action == "restore_original_music":
                orig = p.get("music", {}).get("original_prepared")
                if not orig:
                    raise ValueError("No original soundtrack backup is saved.")
                p["music"]["prepared"] = copy.deepcopy(orig)
                p["music"]["character_vocals_active"] = False
                for shot in p.get("shots") or []:
                    shot["audio"] = None
                p["waiting"] = "Restored original song soundtrack."
                return
            if action == "save_series_vault":
                res = series_vault.save_to_vault(self.store.root, p, series_id=data.get("series_id", ""), series_name=data.get("series_name", ""))
                p["series_id"] = res["series_id"]
                p["series_name"] = res["name"]
                p["waiting"] = f"Saved {len(res['saved_assets'])} locked assets and {res['ost_themes']} OST themes to Series Vault '{res['name']}'."
                return
            if action == "import_series_vault":
                sid = str(data.get("series_id") or data.get("target") or "").strip()
                if not sid:
                    raise ValueError("Choose a Series Vault to import.")
                res = series_vault.import_from_vault(self.store.root, p, self.project_root(project_id), sid)
                p["waiting"] = f"Imported {len(res['imported_assets'])} locked assets and {len(res['imported_themes'])} OST themes from Series Vault '{res['name']}'."
                return
            if action == "auto_cast_voices":
                report = voice_casting.auto_cast_project(p)
                p["waiting"] = f"Updated voice profiles for {len(report)} characters."
                return
            if action == "save_ost_theme":
                palette = ost_score.normalize_palette(p.get("ost_palette") or [])
                entry = ost_score.normalize_palette([{
                    "id": data.get("theme_id") or data.get("target") or data.get("name"),
                    "name": data.get("name") or data.get("target") or "Theme",
                    "mood": data.get("mood") or "cinematic",
                    "instruments": data.get("instruments") or "",
                    "prompt": data.get("prompt") or f"Instrumental cinematic score: {data.get('name', 'Theme')}",
                    "usage": data.get("usage") or "",
                    "gain_db": float(data.get("gain_db", -14.0)),
                }])[0]
                existing = next((t for t in palette if t["id"] == entry["id"]), None)
                if existing:
                    entry["audio"] = existing.get("audio")
                    palette[palette.index(existing)] = entry
                else:
                    palette.append(entry)
                p["ost_palette"] = palette[:16]
                p["waiting"] = f"Saved OST theme '{entry['name']}'."
                return
            if action == "import_ost_audio":
                tid = str(data.get("target") or data.get("theme_id") or "").strip()
                palette = ost_score.normalize_palette(p.get("ost_palette") or [])
                theme = next((t for t in palette if t["id"] == tid), None)
                if not theme:
                    raise ValueError("OST theme not found.")
                imported = media.import_file(self.project_root(project_id), str(data.get("path", "")), "audio")
                theme["audio"] = imported
                p["ost_palette"] = palette
                p["waiting"] = f"Attached audio track to OST theme '{theme['name']}'."
                return
            if action == "delete_ost_theme":
                tid = str(data.get("target") or data.get("theme_id") or "").strip()
                p["ost_palette"] = [t for t in ost_score.normalize_palette(p.get("ost_palette") or []) if t["id"] != tid]
                return
            if action in {'save_lora_dataset', 'save_lora_datasets'}:
                batch = action == 'save_lora_datasets'
                self._save_datasets(p, data.get('datasets') if batch else [data], batch=batch)
                return
            if action in {'import_training_image','publish_lora'}:
                if character_angles.shared_performer(p,data.get("target")):
                    raise ValueError("This role shares its performer. Use the original cast dataset.")
                asset=p['assets'].get(data.get('target'))
                if not asset or asset['kind'] not in lora_training.TRAINABLE_KINDS or not asset.get('approved'):
                    raise ValueError('Publish the character, location or prop design before preparing its training dataset.')
                if any(j['kind'] in {'train_lora','evaluate_lora'} and j['payload'].get('target')==asset['id'] and j['status'] in {'queued','running','uncertain'} for j in self.store.jobs(project_id)):
                    raise ValueError('Wait for this asset training/evaluation job before editing its dataset or binding.')
                if action=='import_training_image':
                    item=media.import_file(self.project_root(project_id),str(data.get('path','')),'image')
                    if any(i['sha256']==item['sha256'] for i in asset.get('training_images',[])):
                        raise ValueError('This training image is already imported.')
                    asset.setdefault('training_images',[]).append({**item,'role':'training_reference'})
                else:
                    if not all(data.get(key) is True for key in ('reviewed_identity','reviewed_anatomy','reviewed_consistency')):
                        raise ValueError('Review identity, anatomy/structure and all four evaluation scenes before publishing a LoRA.')
                    if any(s.get('accepted') and asset['id'] in s['asset_ids'] for s in p['shots']):
                        raise ValueError('Accepted clips use this asset. Start a new storyline revision before changing its LoRA.')
                    run=next((r for r in asset.get('lora_runs',[]) if r['job_id']==data.get('run_id')),None)
                    if not run or run['source_basis']!=lora_training.fingerprint(asset):
                        raise ValueError('The dataset changed; train and evaluate its current version first.')
                    binding=lora_training.publish(self.engine.config,asset,run)
                    asset.setdefault('lora_versions',[]).append(binding)
                    asset['active_lora']=binding
                    for shot in p['shots']:
                        if asset['id'] in shot['asset_ids']:
                            shot.update(keyframe=None,candidate_image=None,candidate_video=None)
                return
            if action in {"save_music_alignment", "approve_music_alignment"}:
                mapping = copy.deepcopy(p["music"].get("alignment"))
                if not mapping:
                    raise ValueError("Run vocal separation and lyric alignment first.")
                if "lines" in data:
                    edits = {row["id"]: row for row in data["lines"]}
                    if set(edits) != {row["id"] for row in mapping["lines"]}:
                        raise ValueError("Keep all supplied lyric lines when editing their timestamps.")
                    for row in mapping["lines"]:
                        edit = edits[row["id"]]
                        if row["start"] != float(edit["start"]) or row["end"] != float(edit["end"]):
                            row.update(start=float(edit["start"]),end=float(edit["end"]),source="human_timing_edit",word_times_stale=True)
                            row["review_flags"] = [flag for flag in row.get("review_flags",[]) if flag not in {"collapsed_lyric_timing","zero_duration","no_acoustic_word_anchor"}]
                        if "vocal_gender" in edit and edit["vocal_gender"] is not None:
                            updated_gender = str(edit["vocal_gender"]).strip().lower()
                            if updated_gender and updated_gender != str(row.get("vocal_gender") or "").strip().lower():
                                row["vocal_gender"] = updated_gender
                                row["vocal_gender_source"] = "human_vocal_edit"
                                row["review_flags"] = [flag for flag in row.get("review_flags",[]) if flag != "verify_vocal_gender"]
                if "sections" in data:
                    edits = {row["id"]: row for row in data["sections"]}
                    if set(edits) != {row["id"] for row in mapping["sections"]}:
                        raise ValueError("Keep section IDs when adjusting section names and boundaries.")
                    for row in mapping["sections"]:
                        edit = edits[row["id"]]
                        if any(str(row[key]) != str(edit[key]) for key in ("label","start","end")):
                            row.update(label=str(edit["label"]),start=float(edit["start"]),end=float(edit["end"]),source="human_section_edit")
                mapping = music_map.validate(mapping,p["music"]["prepared"]["analysis"]["duration"])
                if action == "approve_music_alignment" and any(row.get("review_flags") for row in mapping["lines"]) and not data.get("reviewed_flags"):
                    raise ValueError("Listen to the flagged lyric lines, then tick the reviewed-flags checkbox before approving this map.")
                mapping["approved"] = action == "approve_music_alignment"
                mapping["uncertainty_reviewed"] = bool(data.get("reviewed_flags"))
                p["music"]["alignment"] = mapping
                p["waiting"] = "Song map approved. Replan the storyline with actual lyric timing; the existing plot is kept as a guide." if mapping["approved"] else "Review lyric timing and proposed song sections, then approve the song map."
                return
            if action == "new_storyline_revision":
                music_map.require_approved(p)
                if p["paused"]:
                    raise ValueError("Resume the production before starting a storyline revision.")
                if any(j["status"] in {"queued", "running", "uncertain"} for j in self.store.jobs(project_id)):
                    raise ValueError("Finish or reconcile active jobs before starting a new storyline revision.")
                p.setdefault("plan_history", []).append({"shots": copy.deepcopy(p["shots"]),
                    "storyline": copy.deepcopy(p.get("storyline", [])), "plan_approved": p["plan_approved"],
                    "storyline_approved": p.get("storyline_approved", False), "export": copy.deepcopy(p.get("export")),
                    "revision": project["revision"], "reason": "User requested a revised complete storyline"})
                p.update(shots=[], storyline=[], plan_approved=False, storyline_approved=False, export=None,
                         waiting="Planning a complete storyline revision; the previous plan is retained in history.")
                return
            if action == "set_script":
                if p["shots"] or p.get("storyline_approved"):
                    raise ValueError("Script and chapter selection are locked after planning. Create the next chapter or start a storyline revision first.")
                raw_text = str(data.get("script_text", "") or "").strip()
                if raw_text:
                    chapters = scene_blueprint.split_chapters(raw_text)
                    active = max(1, min(len(chapters), int(data.get("active_chapter") or 1)))
                    p["script"] = {"text": raw_text, "chapters": chapters, "active_chapter": active, "source": "ui"}
                    if not p.get("story", "").strip() or data.get("sync_story") is not False:
                        p["story"] = chapters[active - 1]["text"][:12000]
                elif data.get("active_chapter") is not None and (p.get("script") or {}).get("chapters"):
                    chapters = p["script"]["chapters"]
                    active = max(1, min(len(chapters), int(data["active_chapter"])))
                    p["script"]["active_chapter"] = active
                    p["story"] = chapters[active - 1]["text"][:12000]
                else:
                    raise ValueError("Provide script text or choose a valid chapter.")
                p.update(storyline=[], storyline_approved=False, shots=[], plan_approved=False)
                p["waiting"] = f"Script ready · Chapter {p['script']['active_chapter']} of {len(p['script']['chapters'])} selected."
                return
            if action in {"approve_storyline", "approve_storyline_shot", "edit_storyline_shot"}:
                if action != "edit_storyline_shot":
                    music_map.require_approved(p,planned=True)
                rows = p.get("storyline", [])
                if not rows:
                    raise ValueError("Generate the complete storyline first.")
                if action == "approve_storyline":
                    for row in rows:
                        row["approved"] = True
                elif action == "approve_storyline_shot":
                    row = next(row for row in rows if row["id"] == data["target"])
                    row["approved"] = True
                else:
                    index = next(i for i, row in enumerate(rows) if row["id"] == data["target"])
                    storyline.invalidate_after(p, index)
                    edited = storyline._raw_row(rows[index])
                    for key in ("summary", "location_id", "cast", "asset_ids", "relation"):
                        if key in data:
                            edited[key] = copy.deepcopy(data[key])
                    if "scene_plan" in data and isinstance(data["scene_plan"], dict):
                        edited["scene_plan"] = scene_blueprint.normalize_scene_plan(
                            data["scene_plan"], fallback_summary=edited["summary"],
                            bible_fields=(rows[index].get("scene_bible") or {}).get("direction"),
                        )
                    proposal = [storyline._raw_row(row) for row in rows]
                    proposal[index] = edited
                    if index+1 < len(rows) and (proposal[index+1]["location_id"] != edited["location_id"] or proposal[index+1]["cast"] != edited["cast"]):
                        proposal[index+1]["relation"] = "new_scene"
                    slots = [{"id":row["id"],**storyline.slot_metadata(row)} for row in rows]
                    checked = storyline.validate({"shots": proposal}, slots, p["assets"])
                    for i, row in enumerate(checked):
                        row["approved"] = rows[i].get("approved", False) if i != index and proposal[i] == storyline._raw_row(rows[i]) else False
                    p["storyline"] = checked
                    rows = checked
                p["storyline_approved"] = all(row.get("approved") for row in rows)
                p["waiting"] = "Storyline approved; detailed shot planning will follow." if p["storyline_approved"] else "Review each story beat; edit or replace any shot before approving."
                return
            if action == "approve_shot_plan":
                if p.get("storyline") and (not p.get("storyline_approved") or len(p["shots"]) != len(p["storyline"])):
                    raise ValueError("Finish the approved storyline's detailed sequence first.")
                shot = next(s for s in p["shots"] if s["id"] == data["target"])
                shot["planning_approved"] = True
                p["plan_approved"] = bool(p["shots"]) and all(s.get("planning_approved") for s in p["shots"])
                return
            if action == "add_asset":
                if p["shots"] or p.get("storyline_approved"):
                    raise ValueError("Add designs before shot planning; planned bibles are frozen.")
                name = str(data.get("name", "")).strip()
                kind = data.get("kind", "character")
                parent = str(data.get("identity_id", ""))
                form = str(data.get("form", "standard"))
                if not name or len(name) > 200 or kind not in contracts.KINDS or form not in {"standard", "shadow", "transformed"}:
                    raise ValueError("Provide a design name, valid asset kind and form.")
                if parent and (kind != "character" or parent not in p["assets"] or p["assets"][parent]["kind"] != "character"):
                    raise ValueError("A character variant must link to an existing character.")
                base = p["assets"].get(parent, {})
                key = "design_" + uuid.uuid4().hex[:12]
                p["assets"][key] = {"id": key, "name": name, "kind": kind,
                    "description": str(data.get("description", "")), "suggestions": "", "evidence": ["User-added design: " + name],
                    "design_notes": "", "design_spec": copy.deepcopy(base.get("design_spec", {})),
                    "identity_id": parent, "form": form, "images": [], "voice": copy.deepcopy(base.get("voice")),
                    "version": 0, "versions": [], "approved": None}
                if base.get("voice_sample"):
                    p["assets"][key]["voice_sample"] = copy.deepcopy(base["voice_sample"])
                return
            if action=="set_preparation":
                p["preparation_required"]=data.get("enabled") is True
                p["autobuild"]=False
                return
            if action == "autobuild":
                if data.get("workflow_mode") in {"simple", "advanced"}:
                    p["workflow_mode"] = data["workflow_mode"]
                    if p["workflow_mode"] == "simple":
                        p["preparation_required"] = True
                p["autobuild"] = bool(data.get("enabled", True))
                jobs = self.store.jobs(project_id)
                p["auto_ack"] = jobs[0]["id"] if jobs else ""
                p["waiting"] = ""
                return
            if action == "pause":
                p["paused"] = bool(data.get("paused", True))
                return
            if action == "answers":
                if p["shots"] or p.get("storyline_approved"):
                    raise ValueError("Answers are frozen after planning. Create a new project/plan revision for story changes.")
                answers = data.get("answers", {})
                ids = {q["id"] for q in p["questions"]}
                if not isinstance(answers, dict) or any(k not in ids or not isinstance(v, str) for k, v in answers.items()):
                    raise ValueError("Answer the known clarification questions with text.")
                p["answers"].update(answers)
                style = str(data.get("style", p["style"]))
                for asset in p["assets"].values():
                    clarifications = {q["id"]: {"question": q["text"], "answer": p["answers"][q["id"]]}
                        for q in p["questions"] if q["asset_id"] in {asset["id"], ""} and p["answers"].get(q["id"])}
                    if clarifications != asset.get("clarifications", {}) or style != p["style"]:
                        asset["approved"] = None
                    asset["clarifications"] = clarifications
                p["style"] = style
                return
            if action in {"edit_published_asset", "edit_asset", "approve_asset", "import_reference", "approve_asset_candidate", "approve_voice", "apply_prop_label"}:
                if p["shots"] or p.get("storyline_approved"):
                    raise ValueError("Assets are frozen for this planned project. Fork a new project for a new bible revision.")
                asset = p["assets"][data["target"]]
                if action == "edit_published_asset":
                    asset["approved"] = None
                    return
                if action == "edit_asset":
                    asset["description"] = str(data.get("description", asset["description"]))
                    asset["design_notes"] = str(data.get("design_notes", asset.get("design_notes", "")))
                    if "design_spec" in data:
                        spec = data["design_spec"]
                        allowed = {"species", "gender", "face", "body", "hair", "outfit", "voice_style", "rendering", "layout", "landmarks", "materials", "lighting", "access", "exact_text", "label_box", "text_font", "text_layout"}
                        if not isinstance(spec, dict) or set(spec) - allowed or any(not isinstance(v, str) or len(v) > 3000 for v in spec.values()):
                            raise ValueError("Use short text in the supported character or location design fields.")
                        asset["design_spec"] = copy.deepcopy(spec)
                        if spec.get("text_font", "kaishu") not in {"kaishu", "heiti", "sans"} or spec.get("text_layout", "horizontal") not in {"horizontal", "vertical"}:
                            raise ValueError("Choose a supported font and horizontal or vertical text layout.")
                        if spec.get("exact_text"):
                            if len(spec["exact_text"]) > 120 or len(spec["exact_text"].splitlines()) > 4:
                                raise ValueError("Exact label text supports up to 120 characters and four lines.")
                            from .prop_design import label_box
                            label_box(spec.get("label_box") or "0.25,0.18,0.5,0.16")
                    if "voice" in data:
                        voice = copy.deepcopy(data["voice"])
                        if voice.get("engine") not in {"windows_sapi", "macos_say", "comfy_reference", "local_voxcpm", "none"}:
                            raise ValueError("Unsupported voice source.")
                        if voice.get("engine") in {"comfy_reference", "local_voxcpm"}:
                            path = voice.pop("reference_path", "")
                            if path:
                                voice["reference"] = media.import_file(self.project_root(project_id), path, "audio")
                            elif asset.get("voice", {}) and asset["voice"].get("reference"):
                                voice["reference"] = copy.deepcopy(asset["voice"]["reference"])
                            elif not voice.get("reference"):
                                raise ValueError("Reference voice needs your audio sample file.")
                        voice["adapter_fingerprint"] = self.engine.voice_fingerprint(voice)
                        old = {k: v for k, v in (asset.get("voice") or {}).items() if k not in {"approved", "audition_sha256"}}
                        if voice != old:
                            voice["approved"] = False
                            asset["voice"] = voice
                            asset.pop("voice_sample", None)
                elif action == "apply_prop_label":
                    from .prop_design import render_label
                    from . import platform_utils
                    candidate = asset.get("candidate") or next((i for i in asset["images"] if i.get("unlettered_path")), {})
                    spec = asset.get("design_spec") or {}
                    if asset["kind"] != "prop" or not candidate.get("unlettered_path") or not spec.get("exact_text", "").strip():
                        raise ValueError("Generate a blank prop candidate and save exact label text first.")
                    media.verify(candidate)
                    root = self.project_root(project_id).resolve()
                    source = Path(candidate["unlettered_path"]).resolve()
                    if not source.is_relative_to(root) or not source.is_file():
                        raise ValueError("The original blank prop image is not available in this project.")
                    output = root / ("label_" + uuid.uuid4().hex + ".png")
                    box = spec.get("label_box") or "0.25,0.18,0.5,0.16"
                    font = platform_utils.resolve_font("sans", getattr(self.engine, "config", {}))
                    render_label(source, output, spec["exact_text"], box, font)
                    asset["candidate"] = {**candidate, **self._managed(project_id, {"path": str(output)}, "image"),
                        "exact_text": spec["exact_text"], "label_box": box, "text_method": "font_composite",
                        "design_basis": self.basis(p, "asset_image", asset["id"])}
                elif action == "import_reference":
                    image = media.import_file(self.project_root(project_id), data["path"], "image")
                    image["role"] = str(data.get("view", "main"))
                    asset["images"] = [i for i in asset["images"] if i["role"] != image["role"]] + [image]
                elif action == "approve_asset_candidate":
                    candidate = asset.get("candidate")
                    if candidate and candidate.get("handoff"):
                        raise ValueError("Complete the outstanding design views before accepting the set.")
                    if not candidate:
                        raise ValueError("Generate a candidate first.")
                    if candidate.get("design_basis") and candidate["design_basis"] != self.basis(p, "asset_image", asset["id"]):
                        raise ValueError("This candidate uses older design inputs. Generate a new set using your saved design edits.")
                    image = copy.deepcopy(candidate)
                    views = image.pop("views", [])
                    image["role"] = "design_sheet" if views else str(data.get("view", "main"))
                    replacements = [image] + views
                    roles = {item["role"] for item in replacements}
                    for item in replacements:
                        media.verify(item)
                    asset["images"] = replacements + [i for i in asset["images"] if i["role"] not in roles]
                    asset.pop("candidate", None)
                elif action == "approve_voice":
                    if not asset.get("voice_sample"):
                        raise ValueError("Generate and listen to a voice audition before approving it.")
                    media.verify(asset["voice_sample"])
                    asset["voice"]["approved"] = True
                    asset["voice"]["audition_sha256"] = asset["voice_sample"]["sha256"]
                elif action == "approve_asset":
                    if asset.get("approved"):
                        return  # Publishing an already-published version is idempotent.
                    if not asset["description"].strip():
                        raise ValueError("Write a fixed visual description first.")
                    if asset["kind"] != "mechanism" and not asset["images"]:
                        raise ValueError("Approve at least one visual reference first.")
                    if asset["kind"] in {"character", "location"} and not any(i["role"] == "design_sheet" or i.get("source")=="bible" for i in asset["images"]):
                        raise ValueError("Review a multi-angle design set before publishing this character or location. Generate the design set or import a reviewed design_sheet.")
                    for image in asset["images"]:
                        media.verify(image)
                    asset["version"] += 1
                    snapshot = {key: copy.deepcopy(asset.get(key)) for key in
                                ("id", "kind", "name", "description", "design_notes", "design_spec", "identity_id", "form", "clarifications", "images", "voice", "version")}
                    asset["approved"] = snapshot
                    asset["versions"].append(copy.deepcopy(snapshot))
                    return
                asset["approved"] = None
                return
            if action == "save_plan":
                if p["plan_approved"] or any(s.get("candidate_video") for s in p["shots"]):
                    raise ValueError("An approved/rendered plan is frozen. Start a new project to replan.")
                checked = contracts.plan(data["plan"], p["assets"])
                if p.get("storyline"):
                    storyline.match_details(checked, p["storyline"])
                p["shots"] = self.initialize_shots(checked)
                return
            if action == "approve_plan":
                music_map.require_approved(p,planned=bool(p.get("storyline")))
                if not p["shots"]:
                    raise ValueError("Generate a shot plan first.")
                self.validate_voice_and_mode(p)
                if p.get("storyline") and (not p.get("storyline_approved") or len(p["shots"]) != len(p["storyline"])):
                    raise ValueError("Approve the complete storyline and finish all detailed shots first.")
                for shot in p["shots"]:
                    shot["planning_approved"] = True
                p["plan_approved"] = True
                return
            shot = next((s for s in p["shots"] if s["id"] == data.get("target")), None)
            if not shot:
                raise ValueError("Unknown project action or shot.")
            if action == "edit_shot_prompts":
                index = p["shots"].index(shot)
                if any(s.get("accepted") for s in p["shots"][index:]):
                    raise ValueError("Accepted clips depend on this shot. Revise only unaccepted shots.")
                for key in ("image_prompt", "motion_prompt"):
                    value = data.get(key, shot[key])
                    if not isinstance(value, str) or not value.strip() or len(value) > 20000:
                        raise ValueError("Image and motion prompts need nonempty text.")
                    shot[key] = value
                shot["planning_approved"] = False
                p["plan_approved"] = False
                for following in p["shots"][index:]:
                    following.update(keyframe=None, candidate_image=None, candidate_video=None)
            elif action == "adjust_timing":
                index = p["shots"].index(shot)
                if any(s["accepted"] for s in p["shots"][index:]):
                    raise ValueError("Accepted clips depend on this timing. Start a new project before changing it.")
                shot["duration"] = data["duration"]
                shot["dialogue"] = data.get("dialogue", shot["dialogue"])
                keys = {"id", "relation", "duration", "asset_ids", "image_prompt", "motion_prompt", "dialogue", "incoming", "outgoing"}
                contracts.plan({"shots": [{k: v for k, v in item.items() if k in keys} for item in p["shots"]]}, p["assets"])
                self.validate_voice_and_mode(p)
                for item in p["shots"][index:]:
                    item["audio"] = None
                    item["candidate_video"] = None
                shot["history"].append({"event": "timing_adjusted_by_user", "duration": shot["duration"], "dialogue": copy.deepcopy(shot["dialogue"])})
            elif action == "approve_image":
                if not shot.get("candidate_image"):
                    raise ValueError("Generate a shot image first.")
                media.verify(shot["candidate_image"])
                image_quality.require_approval(shot['candidate_image'],data.get('reviewed_image_quality') is True)
                shot["keyframe"] = copy.deepcopy(shot["candidate_image"])
                shot['keyframe']['human_quality_reviewed'] = data.get('reviewed_image_quality') is True
                shot['keyframe']['quality_review'] = release_control.record(shot,shot['candidate_image'],{'image_quality':True})
            elif action == "approve_video":
                candidate = shot.get("candidate_video")
                if not candidate:
                    raise ValueError("Render a clip before reviewing it.")
                if not data.get("reviewed_identity") or not data.get("reviewed_boundary") or not data.get("reviewed_audio"):
                    raise ValueError("Review identity, incoming/outgoing continuity and audio before accepting.")
                media.verify(candidate)
                image_quality.require_approval(shot.get('keyframe') or {},(shot.get('keyframe') or {}).get('human_quality_reviewed') is True)
                release_control.require_keyframe(shot)
                if (candidate.get('machine_review') or {}).get('decision')=='repair':
                    raise ValueError('The clip failed automated review. Regenerate it before accepting.')
                actual = data.get("actual_outgoing", shot["outgoing"])
                if actual != shot["outgoing"]:
                    raise ValueError("The observed ending differs from the plan. Reject/regenerate this shot rather than falsely declaring continuity.")
                shot["accepted"] = {**copy.deepcopy(candidate), "actual_outgoing": copy.deepcopy(actual),
                                    "review_notes": str(data.get("notes", "")), "reviewed_by": "user",
                                    'quality_review':release_control.record(shot,candidate,{'identity':True,'boundary':True,'audio':True})}
            elif action == "reject_video":
                if not str(data.get("notes", "")).strip():
                    raise ValueError("Record what failed so the retry has a repair direction.")
                index = p["shots"].index(shot)
                if any(s.get("accepted") for s in p["shots"][index+1:]):
                    raise ValueError("Later accepted clips already depend on this one. Start a new project to revise their input.")
                shot["repair_notes"] = data["notes"]
                shot["accepted"] = None
                shot["candidate_video"] = None
            else:
                raise ValueError("Unknown project action.")

        updated = self.store.update(project_id, project["revision"], mutate)
        if action == "new_storyline_revision":
            return {"project": updated, "job": self.queue(updated, "plan", "", {})}
        if action in {"approve_storyline", "approve_storyline_shot"} and updated.get("storyline_approved") and len(updated["shots"]) < len(updated["storyline"]):
            active = any(j["kind"] == "detail_plan" and j["status"] in {"queued", "running", "uncertain"} for j in self.store.jobs(project_id))
            if not active and not updated["paused"]:
                return {"project": updated, "job": self.queue(updated, "detail_plan", "", {})}
        return {"project": updated}

    @staticmethod
    def initialize_shots(shots: list) -> list:
        for shot in shots:
            shot.update({"keyframe": None, "audio": None, "candidate_image": None,
                         "candidate_video": None, "accepted": None, "attempts": 0, "repair_notes": "", "history": [], "planning_approved": False})
        return shots

    @staticmethod
    def validate_voice_and_mode(project: dict) -> None:
        if project["mode"] == "music" and project["music"].get("prepared"):
            if sum(s["duration"] for s in project["shots"]) > project["music"]["prepared"]["analysis"]["duration"] + 0.05:
                raise ValueError("Shot plan is longer than the prepared music. Replan timing before rendering.")
        for shot in project["shots"]:
            if project["mode"] in {"silent", "music"} and shot["dialogue"]:
                raise ValueError("Silent/music mode does not add character speech. Select dialogue mode for spoken lines.")
            for line in shot["dialogue"]:
                voice = project["assets"][line["speaker_id"]]["approved"].get("voice")
                if not voice or not voice.get("approved") or voice.get("engine") == "none":
                    raise ValueError(f"Approve a locked voice audition for {line['speaker_id']} before rendering dialogue.")

    def create_next_chapter(self, project: dict, data: dict) -> dict:
        """Create the next linked chapter project keeping all published references and end-of-chapter continuity."""
        script = copy.deepcopy(project.get("script") or {})
        chapters = script.get("chapters") or []
        handoff = scene_blueprint.build_chapter_handoff(project)
        next_index = data.get("chapter_index")
        if next_index is not None:
            next_index = int(next_index)
        elif chapters:
            next_index = int(script.get("active_chapter", 1)) + 1
        else:
            next_index = 2
        if chapters:
            if not 1 <= next_index <= len(chapters):
                raise ValueError(f"Choose a chapter between 1 and {len(chapters)}.")
            script["active_chapter"] = next_index
            chapter = chapters[next_index - 1]
            story = chapter["text"][:12000]
            base_title = re.sub(r"\s*·\s*Chapter\s+\d+.*$", "", project["title"]).strip() or project["title"]
            title = str(data.get("title") or f"{base_title} · Chapter {next_index} ({chapter['title']})").strip()[:160]
        else:
            story = str(data.get("story") or project["story"]).strip()[:12000]
            base_title = re.sub(r"\s*·\s*Part\s+\d+.*$", "", project["title"]).strip() or project["title"]
            title = str(data.get("title") or f"{base_title} · Part {next_index}").strip()[:160]

        def initialize(new_project):
            new_root = self.store.root / "projects" / new_project["id"]
            copied_assets = {}
            for key, asset in project["assets"].items():
                cloned = copy.deepcopy(asset)
                # Re-import media into the new project's sandboxed root so /api/media serves cleanly.
                def reimport_list(items, kind):
                    out = []
                    for item in items or []:
                        path = item.get("path")
                        if path and Path(path).is_file():
                            imported_item = media.import_file(new_root, path, kind)
                            out.append({**item, **imported_item})
                        else:
                            out.append(copy.deepcopy(item))
                    return out
                cloned["images"] = reimport_list(cloned.get("images"), "image")
                if cloned.get("approved"):
                    cloned["approved"]["images"] = reimport_list(cloned["approved"].get("images"), "image")
                    voice = cloned["approved"].get("voice")
                    if voice and (voice.get("reference") or {}).get("path") and Path(voice["reference"]["path"]).is_file():
                        voice["reference"] = {**voice["reference"], **media.import_file(new_root, voice["reference"]["path"], "audio")}
                if cloned.get("voice") and (cloned["voice"].get("reference") or {}).get("path") and Path(cloned["voice"]["reference"]["path"]).is_file():
                    cloned["voice"]["reference"] = {**cloned["voice"]["reference"], **media.import_file(new_root, cloned["voice"]["reference"]["path"], "audio")}
                if cloned.get("voice_sample") and cloned["voice_sample"].get("path") and Path(cloned["voice_sample"]["path"]).is_file():
                    cloned["voice_sample"] = {**cloned["voice_sample"], **media.import_file(new_root, cloned["voice_sample"]["path"], "audio")}
                cloned.pop("candidate", None)
                copied_assets[key] = cloned
            new_project.update(
                analyzed=True,
                style=project.get("style", ""),
                answers=copy.deepcopy(project.get("answers", {})),
                questions=copy.deepcopy(project.get("questions", [])),
                assets=copied_assets,
            )
            if project.get("world_continuity"):
                new_project["world_continuity"] = copy.deepcopy(project["world_continuity"])
            if project.get("series_id"):
                new_project["series_id"] = project["series_id"]
                new_project["series_name"] = project.get("series_name", "")
            if project.get("ost_palette"):
                copied_ost = []
                for raw_t in ost_score.normalize_palette(project["ost_palette"]):
                    t = copy.deepcopy(raw_t)
                    if (t.get("audio") or {}).get("path") and Path(t["audio"]["path"]).is_file():
                        t["audio"] = {**t["audio"], **media.import_file(new_root, t["audio"]["path"], "audio")}
                    copied_ost.append(t)
                new_project["ost_palette"] = copied_ost
            if script:
                new_project["script"] = script
            if handoff:
                new_project["chapter_handoff"] = handoff
            new_project["parent_project_id"] = project["id"]
            new_project["waiting"] = (
                f"Chapter {next_index} ready with {len(copied_assets)} carried bible references"
                + (" and outgoing continuity from the previous chapter." if handoff else ".")
            )

        music = copy.deepcopy(project["music"]) if project["mode"] == "music" else None
        if music:
            music["prepared"] = None
            music.pop("alignment", None)
        return self.store.create(title, story, project["mode"], music, initialize)

    @staticmethod
    def basis(project: dict, kind: str, target: str) -> str:
        if kind=="preview_direction":
            return direction_prompt.signature(project)
        if kind == "direct":
            return director.basis(project)
        if kind == "prepare_music":
            return contracts.digest({k: v for k, v in project["music"].items() if k != "prepared"})
        if kind == "align_music":
            return contracts.digest(project["music"])
        if kind == "convert_song_vocals":
            return contracts.digest([project["music"].get("alignment"), {k: a.get("singing_model") for k, a in project["assets"].items() if a.get("kind") == "character"}])
        if kind == "generate_ost_theme":
            return contracts.digest([t for t in (project.get("ost_palette") or []) if t.get("id") == target])
        if kind == "analyze":
            return contracts.digest([project["story"], project["answers"], project["mode"], project["music"]])
        if kind == "expand_bible":
            return contracts.digest([project["story"], project.get("script"), project["answers"], project["style"], project["assets"], project["mode"]])
        if kind == "plan":
            return contracts.digest([project["story"], project.get("script"), project.get("chapter_handoff"), project.get("world_continuity"), project["answers"], project["assets"], project["style"], project["music"]])
        if kind in {"detail_plan", "replace_storyline"}:
            return contracts.digest([project.get("storyline"), project.get("chapter_handoff"), project.get("world_continuity"), project["assets"], project["style"], project["mode"], project["answers"], project["music"]])
        if kind in {"asset_image", "voice_sample"}:
            asset = project["assets"][target]
            return contracts.digest({k: v for k, v in asset.items() if k not in {"candidate", "voice_sample"}})
        if kind=="reference_views":
            return contracts.digest(character_angles.inputs(project,target))
        if kind in {'train_lora','evaluate_lora'}:
            asset=project['assets'][target]
            return contracts.digest([lora_training.fingerprint(asset),[(r['job_id'],r['weights']['sha256']) for r in asset.get('lora_runs',[])] if kind=='evaluate_lora' else None])
        if kind == "export":
            return contracts.digest([s["accepted"] for s in project["shots"]])
        shot = next(s for s in project["shots"] if s["id"] == target)
        if kind == "review":
            return contracts.digest([shot["candidate_video"], shot["incoming"], shot["outgoing"]])
        return contracts.digest([{k: v for k, v in shot.items() if k not in {"candidate_image", "candidate_video", "audio", "history"}},
                                 {k:project['assets'][k].get('active_lora') for k in shot['asset_ids']}])

    def queue(self, project: dict, kind: str, target: str, options: dict) -> dict:
        if project["paused"]:
            raise ValueError("Resume this project before queueing new work.")
        if kind in ("shot_image","shot_video","shot_audio","export"):
            preparation.require_ready(project)
        if kind=="preview_direction":
            direction_prompt.source(project)
            note=str(options.get("instruction","")).strip()
            if not 1<=len(note)<=4000:
                raise ValueError("Describe the change in up to 4,000 characters.")
            options={"instruction":note}
        elif kind=="reference_views":
            from . import still_models
            if not character_angles.inputs(project,target):
                raise ValueError("Publish a character portrait or location view first.")
            if any(j["kind"]=="reference_views" and j["status"] in ("running","queued","uncertain")
                   for j in self.store.summaries(project["id"])):
                raise ValueError("Reference generation is already queued.")
            model=next((m for m in ("flux2","flux3") if still_models.installed(self.engine.client,m)),None)
            if not model:
                raise ValueError("Install FLUX 2 Klein or FLUX 3 for reference studies.")
            look=options.get("look") or ""
            if look and not (look=="body" and not target) and (not target or look not in character_angles.LOOKS
                         or character_angles.category(project["assets"][target])!="portrait"):
                raise ValueError("Alternate looks require one published character portrait.")
            options={"study_model":model,"look":look}
        elif kind in {'train_lora','evaluate_lora'}:
            if character_angles.shared_performer(project,target):
                raise ValueError("This role shares its performer. Train the original cast member only.")
            asset=project['assets'].get(target)
            if not asset or asset['kind'] not in lora_training.TRAINABLE_KINDS or not asset.get('approved') or not asset.get('lora_training'):
                raise ValueError('Save a reviewed training dataset for this published asset first.')
            if any(j['kind'] in {'train_lora','evaluate_lora'} and j['target']==target and j['status'] in {'queued','running','uncertain'} for j in self.store.summaries(project['id'])):
                raise ValueError('This asset already has a queued/running training task.')
            if kind=='train_lora':
                if not lora_training.backend_status(getattr(self.engine,'config',{}).get('lora_training',{}))['ready']:
                    raise ValueError('The local LoRA trainer is not ready. Complete trainer setup first.')
                lora_training.settings({**asset['lora_training'],'reviewed_dataset':True},asset)
                lora_training.require_models(self.engine.config['lora_training'],asset['lora_training']['family'])
            elif not any(r['job_id']==options.get('run_id') for r in asset.get('lora_runs',[])):
                raise ValueError('Choose a completed training run for evaluation.')
        elif kind == "analyze":
            if project.get("bible"):
                raise ValueError("This production already has an imported bible. Edit its designs directly.")
            if any(a.get("approved") for a in project["assets"].values()):
                raise ValueError("Analysis cannot overwrite approved bibles. Create a new project for a changed story.")
            if project["mode"] == "music" and not project["music"].get("prepared"):
                raise ValueError("Prepare/analyze the music before visual planning.")
        elif kind == "expand_bible":
            if project["shots"] or project.get("storyline_approved"):
                raise ValueError("Bible designs are frozen after planning. Start a new revision or chapter to add new assets.")
            if project["mode"] == "music" and not project["music"].get("prepared"):
                raise ValueError("Prepare/analyze the music before expanding the visual bible.")
        elif kind == "plan":
            music_map.require_approved(project)
            if project["plan_approved"]:
                raise ValueError("Approved plans are frozen.")
            if any(not project["answers"].get(q["id"], "").strip() for q in project["questions"]):
                raise ValueError("Answer the clarification questions before planning.")
            if not project["assets"] or any(not a.get("approved") for a in project["assets"].values()):
                raise ValueError("Approve the bibles before planning.")
            if project["mode"] == "dialogue":
                for asset in project["assets"].values():
                    if asset["kind"] == "character" and not (asset["approved"].get("voice") or {}).get("approved"):
                        raise ValueError("Approve character voice auditions before planning a dialogue production.")
        elif kind in {"detail_plan", "replace_storyline"}:
            music_map.require_approved(project,planned=True)
            if not project.get("storyline"):
                raise ValueError("Generate a complete storyline first.")
            if kind == "detail_plan" and not project.get("storyline_approved"):
                raise ValueError("Approve the storyline shots before detailed planning.")
            if kind == "replace_storyline":
                index = next(i for i, row in enumerate(project["storyline"]) if row["id"] == target)
                if not str(options.get("notes", "")).strip():
                    raise ValueError("Describe what should change in this story beat.")
                if any(s.get("accepted") for s in project["shots"][index:]):
                    raise ValueError("Later accepted clips depend on this story beat.")
        elif kind == "align_music":
            if project["mode"] != "music" or not project["music"].get("prepared") or not project["music"].get("lyrics", "").strip():
                raise ValueError("Prepare music and supply its lyrics before vocal/lyric alignment.")
        elif kind == "prepare_music":
            if project["mode"] != "music" or project["shots"]:
                raise ValueError("Music preparation belongs before music-video shot planning.")
        elif kind == "convert_song_vocals":
            alignment = project.get("music", {}).get("alignment") or {}
            if project["mode"] != "music" or not (alignment.get("vocal_audio") or alignment.get("vocals_hq_audio")) or not alignment.get("instrumental_audio"):
                raise ValueError("Run vocal separation and lyric alignment first so isolated vocals and instrumental stems exist.")
        elif kind == "generate_ost_theme":
            if not any(t.get("id") == target for t in (project.get("ost_palette") or [])):
                raise ValueError("OST theme not found.")
        elif kind in {"asset_image", "voice_sample"}:
            if project["shots"] or project.get("storyline_approved"):
                raise ValueError("Assets are frozen after planning.")
            asset = project["assets"].get(target)
            if not asset:
                raise ValueError("Unknown asset.")
            if kind == "voice_sample" and (project["mode"] != "dialogue" or asset["kind"] != "character"):
                raise ValueError("Voice auditions apply only to dialogue characters.")
        elif kind == "export":
            if not project["shots"] or not all(s["accepted"] for s in project["shots"]):
                raise ValueError("Accept every clip before exporting the sequence.")
            release_control.require_ready(project)
        else:
            music_map.require_approved(project,planned=bool(project.get("storyline")))
            self.validate_voice_and_mode(project)
            index = next((i for i, shot in enumerate(project["shots"]) if shot["id"] == target), -1)
            if index < 0:
                raise ValueError("Unknown shot.")
            shot = project["shots"][index]
            if not shot.get("planning_approved"):
                raise ValueError("Approve this shot's plan first; other shots can remain unapproved.")
            if shot["accepted"]:
                raise ValueError("Accepted shots are immutable. Start a new project to revise them.")
            if index and shot["relation"] == "continue" and kind in {"shot_image", "shot_video"} and not project["shots"][index-1]["accepted"]:
                raise ValueError("Accept the preceding clip before building the next shot.")
            if kind == "shot_video":
                if not shot["keyframe"] or not shot["audio"]:
                    raise ValueError("Approve the keyframe and prepare audio before rendering video.")
                image_quality.require_approval(shot['keyframe'],shot['keyframe'].get('human_quality_reviewed') is True)
                release_control.require_keyframe(shot)
                attempts = sum(j["kind"] == "shot_video" and j["payload"].get("target") == target for j in self.store.jobs(project["id"]))
                if attempts >= 3:
                    raise ValueError("Three render attempts used. Review/replan instead of looping automatically.")
            if kind == "review" and not shot["candidate_video"]:
                raise ValueError("Render a candidate before requesting visual review.")
        options = copy.deepcopy(options)
        if kind=="asset_image":
            options.pop("selected_bundle",None)
            options.pop("replacement",None)
            if options.get("assisted") is True:
                if asset["kind"]!="character" or asset.get("form")=="shadow":
                    raise ValueError("Directed turnaround requires a physical character.")
                candidate = asset.get("candidate") or {}
                handoff = candidate.get("handoff") or {}
                if handoff and candidate.get("design_basis") != self.basis(project,kind,target):
                    asset.pop("candidate",None)
                    handoff = {}
                options["local_only"] = options.get("local_only") is not False
                if options.get("model"):
                    options["selected_bundle"] = director.select_model(self.engine,"image",options["model"])
                if options.get("replacement_path"):
                    if not handoff:
                        raise ValueError("Choose an outstanding view to replace.")
                    options["replacement"] = media.import_file(self.project_root(project["id"]),options["replacement_path"],"image")
        if kind in {"plan","detail_plan"}:
            options.pop("resume_from",None)
            previous=next((j for j in self.store.jobs(project["id"]) if j["kind"]==kind and j["status"]=="failed" and j["payload"].get("basis")==self.basis(project,kind,"")),None)
            if previous:
                options["resume_from"]=previous["id"]
        if kind in {"asset_image", "shot_image"}:
            options["seed"] = secrets.randbits(48)
        payload = {"target": target, "options": options, "basis": self.basis(project, kind, target),
                   "snapshot": copy.deepcopy(project)}
        return self.store.enqueue(project["id"], kind, payload)

    def _managed(self, project_id: str, output: dict, kind: str) -> dict:
        imported = media.import_file(self.project_root(project_id), output["path"], kind)
        return {**output, **imported}

    def execute(self, job: dict) -> Any:
        project, target = job["payload"]["snapshot"], job["payload"]["target"]
        kind = job["kind"]
        if kind == "direct":
            try:
                result = director.run(self, job)
            except Pending:
                # Keep the shared weights through checkpoint and scheduler
                # waits. A deliberate project pause returns the GPU.
                if getattr(self.engine,"session",None) and self.store.get(job["project_id"])["paused"]:
                    self.engine.session.release()
                raise
            except Exception:
                if getattr(self.engine,"session",None):
                    self.engine.session.release()
                raise
            if getattr(self.engine,"session",None):
                self.engine.session.release()
            return result
        if getattr(self.engine,"session",None):
            self.engine.session.release()
        if kind=="preview_direction":
            return direction_prompt.draft(self,job)
        if kind=="reference_views":
            return character_angles.run(self,job)
        if kind=='train_lora':
            return lora_training.train(self.engine,job,project['assets'][target])
        if kind=='evaluate_lora':
            asset=project['assets'][target]
            run=next(r for r in asset['lora_runs'] if r['job_id']==job['payload']['options']['run_id'])
            return lora_training.evaluate(self.engine,job,asset,run)
        if kind in {"plan", "detail_plan", "replace_storyline"} and self.basis(self.store.get(job["project_id"]), kind, target) != job["payload"]["basis"]:
            raise Conflict("Storyline inputs changed. Saved planning work was retained; submit a new planning job for the revised shots.")
        if kind == "analyze":
            source = project["story"]
            if project["answers"]:
                source += "\n\nUser clarification answers:\n" + "\n".join(f"{key}: {value}" for key, value in project["answers"].items())
            result = self.engine.text(job, contracts.prompt("analyze", {"story_and_user_clarifications": source, "mode": project["mode"], "music": music_summary(project["music"])}))
            return contracts.analysis(contracts.parse_reply(result["text"]), source)
        if kind == "expand_bible":
            return bible_expander.expand(self.engine, job, project)
        if kind == "plan":
            if getattr(self.engine, "supports_storyline", False):
                return storyline.generate(self.engine, job, project)
            data = plan_context(project, contracts.CAPABILITIES)
            result = self.engine.text(job, contracts.prompt("plan", data))
            try:
                parsed = contracts.parse_reply(result["text"])
                shots = contracts.plan(parsed, project["assets"])
            except ValueError as exc:
                # A separate durable ID keeps the correction's subprocess and
                # result distinct across polls/restarts. Never loop indefinitely.
                repair = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), "plan_correction_1"))}
                correction = {**data, "draft_to_correct": result["text"], "validation_error": str(exc),
                    "instruction": "Correct this draft against the exact schema using only approved asset IDs. Return the entire corrected shots object. Do not use none/null for a scene location. Both state locations must be included in that shot's asset_ids. Preserve story facts."}
                revised = self.engine.text(repair, contracts.prompt("plan", correction))
                try:
                    shots = contracts.plan(contracts.parse_reply(revised["text"]), project["assets"])
                except ValueError as failed:
                    raise ValueError(f"Planner correction still needs review: {failed}. The original and correction are retained in the job files.") from failed
            return self.initialize_shots(shots)
        if kind == "detail_plan":
            return storyline.detailed(self.engine, job, project)
        if kind == "replace_storyline":
            return storyline.replace(self.engine, job, project)
        if kind == "prepare_music":
            return self._managed(project["id"], self.engine.music(job, project["music"]), "audio")
        if kind == "align_music":
            result = self.engine.align_music(job,project["music"])
            result["vocal_audio"] = self._managed(project["id"],result["vocal_audio"],"audio")
            return result
        if kind == "voice_sample":
            asset = project["assets"][target]
            voice = asset.get("voice") or {}
            profile = voice_casting.build_voice_profile(asset) or {}
            text = job["payload"]["options"].get("text") or profile.get("audition_line") or "This is my voice. I will remain the same character throughout this story."
            result = self.engine.speech(job, [{"speaker_id": target, "text": text}], {target: voice})
            managed = self._managed(project["id"], result, "audio")
            voice_model = (getattr(self.engine, "config", None) or {}).get("music_analysis", {}).get("voice_gender_model") or None
            managed["voice_check"] = voice_casting.verify_audition(asset, managed["path"], model_path=voice_model)
            return managed
        if kind == "generate_ost_theme":
            palette = ost_score.normalize_palette(project.get("ost_palette") or [])
            theme = next((t for t in palette if t["id"] == target), None)
            if not theme:
                raise ValueError("OST theme not found.")
            result = self.engine.music(job, {"source": "generate", "generation_prompt": theme["prompt"], "lyrics": ""})
            return self._managed(project["id"], result, "audio")
        if kind == "convert_song_vocals":
            alignment = project.get("music", {}).get("alignment") or {}
            vocals_path = (alignment.get("vocals_hq_audio") or alignment.get("vocal_audio") or {}).get("path")
            inst_path = (alignment.get("instrumental_audio") or {}).get("path")
            if not vocals_path or not Path(vocals_path).is_file() or not inst_path or not Path(inst_path).is_file():
                raise ValueError("Run vocal separation and lyric alignment first so isolated vocals and instrumental stems exist.")
            options = job["payload"]["options"]
            cast_map = {
                "all": options.get("all_character", ""),
                "female": options.get("female_character", ""),
                "male": options.get("male_character", ""),
                "lines": options.get("line_characters") or {},
            }
            spans = singing_voice.plan_vocal_cast(alignment, cast_map)
            if not spans:
                raise ValueError("Assign at least one character to sing the song's female, male, or full vocal lines.")
            total_dur = float(alignment.get("duration") or (project.get("music", {}).get("prepared") or {}).get("analysis", {}).get("duration") or 0.0)
            job_dir = self.engine.directory(job)
            ffmpeg = getattr(self.engine, "ffmpeg", "ffmpeg")
            converted_spans, report_spans = [], []
            for idx, span in enumerate(spans):
                cid = span["character_id"]
                asset = project["assets"].get(cid)
                if not asset or asset.get("kind") != "character":
                    raise ValueError(f"Unknown character '{cid}' in vocal cast.")
                sm = copy.deepcopy(asset.get("singing_model") or (asset.get("approved") or {}).get("singing_model") or {})
                backend = sm.get("backend") or singing_voice.backend_status(getattr(self.engine, "config", {})).get("backend", "seed_vc")
                ref_wav = sm.get("reference_path") or singing_voice.character_voice_reference(asset)
                if backend != "rvc" and (not ref_wav or not Path(ref_wav).is_file()):
                    raise ValueError(f"{asset['name']} needs a locked voice reference WAV (or an RVC singing model) before converting vocals.")
                slice_path = singing_voice.slice_wav(vocals_path, span["start"], span["end"], job_dir / f"guide_{idx:03d}.wav", ffmpeg=ffmpeg)
                raw_pitch = options.get("pitch_shift", sm.get("pitch_shift", "auto"))
                if raw_pitch == "auto" or raw_pitch == "" or raw_pitch is None:
                    pitch_shift = singing_voice.recommended_semitones(
                        slice_path,
                        target_wav=ref_wav if ref_wav else None,
                        source_gender=span.get("vocal_gender"),
                        target_gender=voice_casting.build_voice_profile(asset).get("gender") if voice_casting.build_voice_profile(asset) else None,
                    )
                else:
                    pitch_shift = max(-12, min(12, int(raw_pitch)))
                sub_job = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), f"svc-{idx}-{cid}"))}
                conv = self.engine.convert_singing_voice(sub_job, {
                    "backend": backend,
                    "source_audio": slice_path,
                    "reference_audio": ref_wav,
                    "model_path": sm.get("model_path", ""),
                    "index_path": sm.get("index_path", ""),
                    "pitch_shift": pitch_shift,
                    "f0_method": sm.get("f0_method", "rmvpe"),
                    "index_rate": sm.get("index_rate", 0.55),
                    "protect": sm.get("protect", 0.33),
                })
                converted_spans.append({**span, "path": conv["path"]})
                report_spans.append({
                    "character_id": cid, "character_name": asset["name"],
                    "start": span["start"], "end": span["end"],
                    "backend": backend, "pitch_shift": pitch_shift,
                    "lyric_count": len(span.get("lyric_ids") or []),
                })
            stitched = singing_voice.stitch_vocal_track(vocals_path, converted_spans, total_dur, job_dir / "character_vocals.wav", ffmpeg=ffmpeg)
            remixed = singing_voice.remix_vocals_with_instrumental(
                stitched, inst_path, job_dir / "character_master.wav",
                ffmpeg=ffmpeg,
                vocal_gain_db=float(options.get("vocal_gain_db", 0.0)),
                inst_gain_db=float(options.get("inst_gain_db", 0.0)),
                duration=total_dur if total_dur > 0 else None,
            )
            managed_mix = self._managed(project["id"], {"path": remixed, "analysis": media.music_analysis(remixed)}, "audio")
            managed_vocals = self._managed(project["id"], {"path": stitched}, "audio")
            return {"prepared": managed_mix, "converted_vocal": managed_vocals, "spans": report_spans}
        if kind == "asset_image":
            asset = project["assets"][target]
            if asset["kind"] == "character":
                from .character_design import generate
                return generate(self.engine, job, asset, project, self._managed)
            if asset["kind"] == "location":
                from .location_design import generate
                return generate(self.engine, job, asset, project, self._managed)
            if asset["kind"] == "prop":
                from .prop_design import generate
                return generate(self.engine, job, asset, project, self._managed)
            if asset["kind"] == "style" and (asset.get("design_spec") or {}).get("exact_text"):
                from .typography import generate
                return generate(self.engine, job, asset, project, self._managed)
            refs = asset["images"][:1]
            prompt = (f"Create a single clean {job['payload']['options'].get('view', 'main')} reference view. "
                      f"Asset: {asset['name']}. Fixed description: {asset['description']}. "
                      f"Design direction: {asset.get('design_notes', '')}. Shared style: {project['style']}. "
                      f"User clarifications: {json.dumps(asset.get('clarifications', {}), ensure_ascii=False)}. "
                      "If a reference is provided, preserve that exact individual's identity or location landmarks. No text labels or collage.")
            prompt += " Requested changes: " + str(job["payload"]["options"].get("correction", ""))
            result = self.engine.image(job, prompt, refs, seed=job["payload"]["options"].get("seed", 42))
            return self._managed(project["id"], result, "image")
        if kind == "export":
            release_report=release_control.require_ready(project)
            music = media.verify(project["music"]["prepared"]) if project["mode"] == "music" else ""
            seconds=sum(float(s["duration"]) for s in project["shots"])
            result = self.engine.export({**job,"film_seconds":seconds}, [media.verify(s["accepted"]) for s in project["shots"]], music)
            ost_cues = []
            if project["mode"] in {"dialogue", "silent"} and project.get("ost_palette") and hasattr(self.engine, "ffmpeg"):
                ost_cues = ost_score.map_shots_to_cues(project["shots"], project.get("storyline") or [], project["ost_palette"])
                if ost_cues:
                    total_dur = sum(float(s["duration"]) for s in project["shots"])
                    job_dir = self.engine.directory(job)
                    score_wav = job_dir / "ost_score_bed.wav"
                    scored_mp4 = job_dir / "film_scored.mp4"
                    ost_score.render_score_bed(ost_cues, total_dur, str(score_wav), ffmpeg=self.engine.ffmpeg)
                    ost_score.mix_score_into_film(result["path"], str(score_wav), str(scored_mp4), ffmpeg=self.engine.ffmpeg, duck=project["mode"] == "dialogue")
                    result = {**result, "path": str(scored_mp4)}
            result = self._managed(project["id"], result, "video")
            if ost_cues:
                result["ost_cues"] = ost_cues
            manifest = {"schema_version": 2, "project": project, "film": result,'release_quality':release_report}
            target_path = self.project_root(project["id"]) / "production_manifest.json"
            atomic_write_json(str(target_path), manifest)
            result["manifest_path"] = str(target_path)
            return result
        return self.render_shot(job, project, target)

    def render_shot(self, job, project, target, previous_take=None):
        kind = job["kind"]
        index = next(i for i, s in enumerate(project["shots"]) if s["id"] == target)
        shot = project["shots"][index]
        from . import film_skills
        approved = copy.deepcopy(film_skills.cast_for_shot(shot,project))
        if kind == "review":
            references = [a["images"][0] for a in approved.values() if a["images"]]
            return contracts.video_review(self.engine.review(job, shot["candidate_video"], references, shot))
        if kind == "shot_image":
            if shot["relation"] == "continue":
                previous = media.verify(previous_take or project["shots"][index-1]["accepted"])
                result = self._managed(project["id"], self.engine.context_preview(job, previous), "image")
                if previous_take:
                    result["source"] = "director_previous_take"
                result["asset_snapshot"] = approved
                return result
            scene = bible.scene_for(project,index)
            if job.get("director") and shot.get("composition_reference"):
                scene = {**scene,"use":"reference","image":shot["composition_reference"]}
            if shot_conditioning.restage_body(shot,approved):
                scene = {}
            prompt, references = shot_conditioning.image_inputs(shot, approved, project['style'],int(bool(scene.get("image"))))
            if scene.get("image"):
                if len(references)>=contracts.CAPABILITIES["image_references"]:
                    raise ValueError("A scene guide needs one free image slot. Use at most three other pictured assets.")
                references.append(scene["image"])
                prompt += f"\nReference {len(references)} guides composition and lighting. Keep each character's own identity reference."
                if shot.get("physical_plan",{}).get("props"):
                    prompt += " Written prop assignments override the reference pose, including the anatomical hand. Show the point of contact clearly."
                if shot.get("wall_plate"):
                    prompt += (" This last reference is the filmed wall. Preserve every crack, texture, angle and "
                               "screen position edge to edge. Change only the specified light and shadow.")
                elif shot.get("surface_parent"):
                    prompt += (" This is the preceding filmed frame. Carry its viewpoint, landmark positions and "
                               "ongoing gesture into the next phase. Keep the current cast and scripted action.")
                elif shot.get("physical_plan",{}).get("wall"):
                    prompt += " Match this scene picture's shadow attachment, orientation, light falloff and visible masonry. Extend the wall laterally into widescreen without stretching the design."
            previous_quality=(shot.get('candidate_image') or {}).get('quality') or {}
            if previous_quality.get('decision')=='repair' and not job.get("director"):
                prompt+='\nCorrect the previous failed candidate. Observed defects: '+json.dumps(previous_quality.get('issues',[]),ensure_ascii=False)
            if getattr(self.engine,'requires_single_view_references',False):
                if any(ref.get('role')=='design_sheet' and any(ref in a.get('images',[]) and a['kind'] in {'character','location'} for a in approved.values()) for ref in references):
                    raise ValueError('Single-view approved references are required for scene generation. A multi-view design sheet cannot be used as a scene reference.')
            manifest=image_quality.manifest(shot,approved,references)
            atomic_write_json(str(self.engine.directory(job)/'conditioning_manifest.json'),manifest)
            image_job = {**job, 'image_size': workflows.SHOT_STILL_SIZE}
            visible=set(shot['incoming']['cast'])|set(shot['outgoing']['cast'])
            active_locations={shot['incoming'].get('location_id'),shot['outgoing'].get('location_id')}
            bindings=[]
            for key in shot['asset_ids']:
                source=character_angles.shared_performer(project,key) or key
                asset_obj=project['assets'].get(source) or {}
                binding=asset_obj.get('active_lora')
                if not binding: continue
                kind=asset_obj.get('kind')
                if (kind=='character' and key in visible) or (kind=='location' and key in active_locations) or kind=='prop':
                    bindings.append((kind,binding))
            if bindings:
                overrides={'use_custom_loras':True,'lora_count':len(bindings)}
                for idx,(kind,binding) in enumerate(bindings,1):
                    if binding['family']!=lora_training.model_family(self.engine.config['image']['unet_name']):
                        raise ValueError('Asset LoRA is incompatible with the selected image model family.')
                    media.verify(binding)
                    overrides.update({f'lora_{idx}':binding['name'],f'strength_{idx}':binding['strength']})
                    label='Location trigger' if kind=='location' else 'Prop trigger' if kind=='prop' else 'Identity trigger'
                    prompt+=f'\n{label}: '+binding['trigger']
                image_job={**image_job,'image_overrides':overrides}
            if job.get("director") and (job.get("still_profile") or "flux3" in self.engine.config.get("image",{}).get("unet_name","").lower()):
                from . import flux_caption
                image_job={**image_job,"caption_context":flux_caption.constraints(shot,approved,references)}
                if job.get("prepare_flux"):
                    return self.engine.prepare_flux_caption(image_job,prompt,references)
                profile=job.get("flux_profile")
                if profile and not bindings:
                    image_job["image_overrides"]={**image_job.get("image_overrides",{}),
                        "unet_name":profile["unet_name"],"flux3_steps":profile["steps"],"flux3_cfg":profile["cfg"]}
                    atomic_write_json(str(self.engine.directory(job)/"flux3_profile.json"),profile)
            result = self._managed(project["id"], self.engine.image(image_job, prompt, references, seed=job["payload"]["options"].get("seed", 42)), "image")
            result["asset_snapshot"] = approved
            result['conditioning']=manifest
            if not job.get("director"):
                result['quality']=self.engine.review_image(job,result,references,{**shot,'image_prompt':prompt}) if hasattr(self.engine,'review_image') else {'decision':'not_checked','issues':[],'reason':'Human review required.'}
            return result
        if kind == "shot_audio":
            if project["mode"] == "music":
                start = sum(s["duration"] for s in project["shots"][:index])
                source = media.verify(project["music"]["prepared"])
                if start + shot["duration"] > project["music"]["prepared"]["analysis"]["duration"] + 0.05:
                    raise ValueError("The shot plan extends past the supplied music. Replan or provide a longer track.")
                result = self.engine.music_segment(job, source, start, shot["duration"])
            elif shot["dialogue"]:
                voices = {line["speaker_id"]: approved[line["speaker_id"]]["voice"] for line in shot["dialogue"]}
                result = self.engine.speech(job, shot["dialogue"], voices, duration=shot["duration"])
                result["voice_snapshot"] = copy.deepcopy(voices)
            else:
                path = self.engine.directory(job) / "silent.wav"
                media.silence(str(path), shot["duration"])
                result = {"path": str(path), "duration": shot["duration"]}
            return self._managed(project["id"], result, "audio")
        if kind == "shot_video":
            previous = media.verify(previous_take or project["shots"][index-1]["accepted"]) if index and shot["relation"] == "continue" else ""
            request = copy.deepcopy(shot)
            if previous and job.get("director"):
                request["previous_clip"] = previous_take or project["shots"][index-1]["accepted"]
            if job.get("director") and index+1<len(project["shots"]):
                request["extend_motion"] = project["shots"][index+1]["relation"]=="continue"
            if job.get("director"):
                request["seed"] = job["payload"]["options"]["seed"]
            request["motion_prompt"] = shot_conditioning.video_prompt(shot, approved)
            result = self.engine.video(job, request, shot["keyframe"], media.verify(shot["audio"]), previous)
            result = self._managed(project["id"], result, "video")
            result["asset_snapshot"] = approved
            result["audio_snapshot"] = copy.deepcopy(shot["audio"])
            result["review_frames"] = [media.import_file(self.project_root(project["id"]), p, "image") for p in result.get("review_frames", [])]
            return result
        raise ValueError("Unknown job kind.")

    def apply_result(self, job: dict, result: Any) -> None:
        project = self.store.get(job["project_id"])
        if job["id"] in project["events"]:
            return
        if job["kind"] in {"plan", "detail_plan"} and project.get("plan_approved"):
            raise Conflict("This plan was approved while planning ran. The newer draft is retained without replacing it.")
        if self.basis(project, job["kind"], job["payload"]["target"]) != job["payload"]["basis"]:
            raise Conflict("Project inputs changed while this job ran. Result is retained in job files but not applied.")

        def mutate(p: dict) -> None:
            kind, target = job["kind"], job["payload"]["target"]
            if kind == "direct":
                p.pop("direction_preview",None)
                p["director"] = result
                p["autobuild"] = False
                p["waiting"] = result["message"]
            elif kind=="preview_direction":
                p["direction_preview"]=result
            elif kind=="reference_views":
                for actor,views in result.items():
                    character_angles.add_views(p["assets"][actor],views)
            elif kind=='train_lora':
                p['assets'][target].setdefault('lora_runs',[]).append(result)
            elif kind=='evaluate_lora':
                run=next(r for r in p['assets'][target]['lora_runs'] if r['job_id']==result['job_id'])
                run['evaluation']=result
            elif kind == "analyze":
                p["assets"] = {a["id"]: {**a, "design_notes": "", "images": [], "voice": None,
                    "version": 0, "versions": [], "approved": None} for a in result["assets"]}
                p["questions"], p["style"] = result["questions"], result["style"]
                p["analyzed"] = True
                p["analysis_answers_hash"] = contracts.digest(p["answers"])
            elif kind == "expand_bible":
                summary = bible_expander.merge_into_project(p, result)
                p["full_story_extracted"]=True
                p["analysis_answers_hash"] = contracts.digest(p["answers"])
                p["waiting"] = (
                    f"Bible expanded · {len(summary['added'])} new asset(s), "
                    f"{len(summary['enriched'])} enriched draft(s), "
                    f"{len(p.get('world_continuity') or [])} continuity rule(s). "
                    "Review and publish draft designs before planning scenes."
                )
            elif kind == "plan":
                if isinstance(result, dict) and result.get("stage") == "storyline":
                    if p["shots"] or p.get("storyline"):
                        p.setdefault("plan_history", []).append({"shots": copy.deepcopy(p["shots"]), "storyline": copy.deepcopy(p.get("storyline", [])), "job_id": job["id"]})
                    p["storyline"] = result["storyline"]
                    p["shots"] = self.initialize_shots(copy.deepcopy(result.get("arranged_shots",[])))
                    p["storyline_music_map"] = result.get("music_map_signature")
                    p["storyline_approved"], p["plan_approved"] = False, False
                    p["waiting"] = "Complete storyline ready. Review, edit, replace or approve individual story beats."
                else:
                    p["shots"] = result
            elif kind == "detail_plan":
                existing = {s["id"]: s for s in p["shots"]}
                p["shots"] = self.initialize_shots(result["shots"])
                for index, shot in enumerate(p["shots"]):
                    if shot["id"] in existing:
                        p["shots"][index] = existing[shot["id"]]
                p["waiting"] = "Detailed shot sequence ready. Review and approve individual shots or the whole plan."
            elif kind == "replace_storyline":
                index = next(i for i, row in enumerate(p["storyline"]) if row["id"] == target)
                storyline.invalidate_after(p, index)
                p["storyline"][index] = result["shot"]
                if index+1 < len(p["storyline"]):
                    following = p["storyline"][index+1]
                    if following["location_id"] != result["shot"]["location_id"] or following["cast"] != result["shot"]["cast"]:
                        following.update(relation="new_scene", approved=False)
                p["waiting"] = "Replacement ready. Review this shot; unchanged story beats retain their approvals."
            elif kind == "prepare_music":
                p["music"]["prepared"] = result
            elif kind == "generate_ost_theme":
                palette = ost_score.normalize_palette(p.get("ost_palette") or [])
                for t in palette:
                    if t["id"] == target:
                        t["audio"] = result
                        p["waiting"] = f"OST theme '{t['name']}' audio ready."
                        break
                p["ost_palette"] = palette
            elif kind == "align_music":
                p["music"]["alignment"] = result
                p["waiting"] = "Vocal and lyric timing map ready for review. Existing story beats are unchanged until you approve timing and replan."
            elif kind == "convert_song_vocals":
                if not p["music"].get("original_prepared") and p["music"].get("prepared"):
                    p["music"]["original_prepared"] = copy.deepcopy(p["music"]["prepared"])
                p["music"]["prepared"] = result["prepared"]
                p["music"]["character_vocals"] = {"converted_vocal": result["converted_vocal"], "spans": result["spans"]}
                p["music"]["character_vocals_active"] = True
                for shot in p.get("shots") or []:
                    shot["audio"] = None
                names = ", ".join(dict.fromkeys(s["character_name"] for s in result.get("spans", [])))
                p["waiting"] = f"Song vocals tuned to character voice ({names}) and remixed with the instrumental."
            elif kind == "voice_sample":
                p["assets"][target]["voice_sample"] = result
                p["assets"][target]["voice"]["approved"] = False
                p["assets"][target]["approved"] = None
            elif kind == "asset_image":
                p["assets"][target]["candidate"] = {**result, "design_basis": job["payload"]["basis"]}
            elif kind == "export":
                p["export"] = result
            else:
                shot = next(s for s in p["shots"] if s["id"] == target)
                if kind == "shot_image":
                    shot["candidate_image"] = result
                elif kind == "shot_audio":
                    shot["audio"] = result
                elif kind == "shot_video":
                    shot["attempts"] += 1
                    shot["candidate_video"] = result
                    shot["history"].append({"job_id": job["id"], "result": result})
                elif kind == "review":
                    shot["candidate_video"]["machine_review"] = result
                    if result["decision"] == "repair":
                        shot["repair_notes"] = "\n".join(issue["category"] + ": " + issue["detail"] for issue in result["issues"])
                        shot["candidate_video"] = None
            p["events"].append(job["id"])
        self.store.update(project["id"], project["revision"], mutate)

    def tick(self) -> bool:
        job = self.store.claim()
        if not job:
            return self.auto_next()
        try:
            if job["id"] in self.store.get(job["project_id"])["events"]:
                self.store.finish(job["id"], "completed", {"recovered": True})
                return True
            result = self.execute(job)
            self.apply_result(job, result)
            self.store.finish(job["id"], "completed", result)
        except Pending:
            return False
        except lora_training.TrainingCancelled as exc:
            self.store.finish(job['id'],'cancelled',error=str(exc))
        except Uncertain as exc:
            self.store.finish(job["id"], "uncertain", error=str(exc))
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if job["kind"] == "direct" and not isinstance(exc, urllib.error.HTTPError):
                return False
            self.store.finish(job["id"], "failed", error=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            self.store.finish(job["id"], "failed", error=f"{type(exc).__name__}: {exc}")
        return True

    def next_stage(self, project: dict) -> tuple:
        if project.get("workflow_mode") == "simple":
            return preparation.simple_task(project)
        if project["mode"] == "music" and not project["music"].get("prepared"):
            return "prepare_music", "", ""
        if project["mode"] == "music" and project["music"].get("lyrics_applicable"):
            if not project["music"].get("alignment"):
                return "align_music", "", ""
            if not project["music"]["alignment"].get("approved"):
                return "", "", "Review and approve the lyric timing and section map."
            if project.get("storyline") and project.get("storyline_music_map") != music_map.signature(project["music"]["alignment"]):
                return "", "", "Replan the storyline using the approved song map. The current plot is retained as a guide."
        if not project.get("analyzed"):
            return "analyze", "", ""
        if any(not project["answers"].get(q["id"], "").strip() for q in project["questions"]):
            return "", "", "Answer the clarification questions, then save answers and style."
        if (project.get("preparation_required") and not project.get("bible") and not project.get("full_story_extracted")
                and not project["shots"] and not project.get("storyline_approved") and (project.get("script") or project.get("story"))):
            return "expand_bible","",""
        if not project["assets"]:
            if contracts.digest(project["answers"]) != project.get("analysis_answers_hash"):
                return "analyze", "", ""
            return "", "", "No reusable assets were confirmed. Add clarification answers or create a project with a fuller story."
        for asset in project["assets"].values():
            if project["mode"] == "dialogue" and asset["kind"] == "character":
                voice = asset.get("voice") or {}
                if not voice.get("approved"):
                    if voice.get("engine") not in {"windows_sapi", "macos_say", "comfy_reference", "local_voxcpm"}:
                        return "", "", f"Choose a voice or import a voice sample for {asset['name']}."
                    if not asset.get("voice_sample"):
                        return "voice_sample", asset["id"], ""
                    return "", "", f"Listen to and approve {asset['name']}'s voice audition."
            if not asset.get("approved"):
                if asset["kind"] in {"character", "location"} and not any(i["role"] == "design_sheet" for i in asset["images"]):
                    if not (asset.get("candidate") or {}).get("views"):
                        return "asset_image", asset["id"], ""
                    return "", "", f"Review all angles and accept {asset['name']}'s complete design set."
                if not asset["images"] and asset["kind"] != "mechanism":
                    if not asset.get("candidate"):
                        return "asset_image", asset["id"], ""
                    return "", "", f"Review and accept {asset['name']}'s candidate image."
                return "", "", f"Review and publish the approved bible for {asset['name']}."
        if project.get("preparation_required"):
            task=preparation.next_task(project)
            if task:
                return task
        if project.get("storyline"):
            if not project.get("storyline_approved"):
                if all(r.get("directed_action") for r in project["storyline"]):
                    return "", "", "Music sequence ready. Use Direct and render full film to run the entire sequence, or review it in the production library."
                return "", "", "Review the full storyline; approve, edit or replace individual story beats."
            if len(project["shots"]) < len(project["storyline"]):
                return "detail_plan", "", ""
        if not project["shots"]:
            return "plan", "", ""
        for shot in project["shots"]:
            if shot["accepted"]:
                continue
            if not shot.get("planning_approved"):
                return "", "", f"Review and approve {shot['id']}'s plan; the rest of the plan can remain unapproved."
            if not shot["audio"]:
                return "shot_audio", shot["id"], ""
            if not shot["candidate_image"]:
                return "shot_image", shot["id"], ""
            if not shot["keyframe"]:
                return "", "", f"Review and approve {shot['id']}'s starting frame."
            if not shot["candidate_video"]:
                return "shot_video", shot["id"], ""
            if getattr(self.engine, "can_review", False) and not shot["candidate_video"].get("machine_review"):
                return "review", shot["id"], ""
            return "", "", f"Review identity, continuity and audio for {shot['id']}; accept or record a repair."
        if not project["export"]:
            report=release_control.audit(project)
            if not report['ready']:
                return '', '', 'Release quality gate: '+report['issues'][0]['reason']
            return "export", "", ""
        return "", "", "Accepted sequence exported."

    def auto_next(self) -> bool:
        for summary in self.store.list():
            project = self.store.get(summary["id"])
            if not project.get("autobuild") or project["paused"]:
                continue
            jobs = self.store.summaries(project["id"])
            if any(j["status"] in {"running", "queued", "uncertain"} for j in jobs):
                continue
            if jobs and jobs[0]["status"] == "failed" and jobs[0]["id"] != project.get("auto_ack"):
                waiting = "The last job failed. Review its error; retry manually or explicitly run until review again."
            else:
                kind, target, waiting = self.next_stage(project)
                if kind:
                    try:
                        if kind=="body_views":
                            self.queue(project,"reference_views","",{"look":"body"})
                        else:
                            self.queue(project, kind, target, {})
                        return True
                    except (ValueError, KeyError) as exc:
                        waiting = str(exc)
            if waiting != project.get("waiting"):
                self.store.update(project["id"], project["revision"], lambda p: p.update(waiting=waiting))
                return True
        return False
