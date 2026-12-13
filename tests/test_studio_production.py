"""Internal production test with deterministic, explicitly simulated GPU adapters."""

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from studio import contracts, media
from studio.comfy import Pending, Uncertain
from studio.service import Studio
from studio.store import Conflict, Store


STORY = "Lin wears a red coat. She enters the lighthouse carrying a brass key. She says: I found it."


def extracted():
    return {"assets": [
        {"id": "lin", "kind": "character", "name": "Lin", "description": "Red coat", "suggestions": "Review face design", "evidence": ["Lin wears a red coat."]},
        {"id": "tower", "kind": "location", "name": "Lighthouse", "description": "Lighthouse", "suggestions": "Blue door", "evidence": ["the lighthouse"]},
        {"id": "key", "kind": "prop", "name": "Brass key", "description": "Brass key", "suggestions": "", "evidence": ["a brass key"]},
    ], "questions": [{"id": "look", "asset_id": "lin", "text": "Which visual treatment should we use?"}], "style": "Natural photography"}


def shot_plan(dialogue=True):
    def state(position):
        return {"location_id": "tower", "cast": ["lin"], "outfits": {"lin": "red coat"},
                "positions": {"lin": position}, "held_props": {"key": "Lin's right hand"}, "mechanisms": {}}
    shots = []
    for i, (relation, start, end) in enumerate((("new_scene", "outside", "inside"), ("continue", "inside", "by door"), ("cut", "by door", "by window"))):
        shots.append({"id": f"shot_{i+1}", "relation": relation, "duration": 2,
                      "asset_ids": ["lin", "tower", "key"], "image_prompt": "Lin in a red coat holds the key at the lighthouse.",
                      "motion_prompt": "Lin takes one step, keeping the key in her right hand.",
                      "dialogue": [{"speaker_id": "lin", "text": "I found it."}] if dialogue else [],
                      "incoming": state(start), "outgoing": state(end)})
    return {"shots": shots}


class FakeEngine:
    """Tests orchestration, not visual/voice quality. No fake score claims identity."""
    def __init__(self, root, dialogue=True):
        self.root, self.dialogue = Path(root), dialogue
        self.video_calls, self.speech_calls, self.text_calls = [], [], []
        self.pending_once = False
        self.uncertain = False
        self.can_review = False
        self.review_decisions = []

    def directory(self, job):
        path = self.root / "jobs" / job["id"]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def voice_fingerprint(self, voice):
        return "fake-adapter-fixed-version"

    def text(self, job, instruction):
        self.text_calls.append(instruction)
        return {"text": json.dumps(extracted() if job["kind"] == "analyze" else shot_plan(self.dialogue))}

    def speech(self, job, lines, voices, duration=None):
        self.speech_calls.append(copy.deepcopy(voices))
        path = self.directory(job) / "speech.wav"
        media.silence(str(path), duration or 0.5)
        return {"path": str(path), "duration": duration or 0.5}

    def image(self, job, instruction, references, seed=42):
        if self.pending_once:
            self.pending_once = False
            raise Pending("Test render still running")
        if self.uncertain:
            raise Uncertain("Test submission response lost")
        path = self.directory(job) / "image.png"
        Image.new("RGB", (32, 24), "red").save(path)
        return {"path": str(path), "simulated": True}

    def video(self, job, shot, keyframe, audio, previous=""):
        self.video_calls.append({"shot": copy.deepcopy(shot), "previous": previous, "audio": audio})
        path = self.directory(job) / "clip.mp4"
        path.write_bytes(b"SIMULATED_VIDEO_NOT_A_REAL_RENDER_" + job["id"].encode())
        frame = self.directory(job) / "frame.png"
        Image.new("RGB", (32, 24), "red").save(frame)
        return {"path": str(path), "duration": shot["duration"], "review_frames": [str(frame)],
                "checks": {"identity": "human_review_required"}, "simulated": True}

    def context_preview(self, job, previous):
        self.assert_previous = previous
        path = self.directory(job) / "context.png"
        Image.new("RGB", (32, 24), "red").save(path)
        return {"path": str(path), "source": "accepted_previous_clip", "context_frames": 9}

    def music(self, job, specification):
        path = self.directory(job) / "song.wav"
        media.silence(str(path), 8)
        return {"path": str(path), "analysis": media.music_analysis(str(path))}

    def music_segment(self, job, source, start, duration):
        path = self.directory(job) / "segment.wav"
        media.silence(str(path), duration)
        return {"path": str(path), "duration": duration}

    def export(self, job, clips, music=""):
        path = self.directory(job) / "film.mp4"
        path.write_bytes(b"SIMULATED_ASSEMBLY")
        return {"path": str(path), "simulated": True, "source_music": music}

    def review(self, job, candidate, references, shot):
        decision = self.review_decisions.pop(0) if self.review_decisions else "pass"
        return {"decision": decision, "issues": [{"category": "face", "detail": "Face differs from the supplied approved reference during the turn."}] if decision == "repair" else []}


class ProductionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)
        self.engine = FakeEngine(self.temp.name)
        self.studio = Studio(self.store, self.engine)
        self.project = self.studio.create({"title": "Continuity test", "story": STORY, "mode": "dialogue"})
        self.pid = self.project["id"]
        self.reference = Path(self.temp.name) / "reference.png"
        Image.new("RGB", (32, 24), "red").save(self.reference)
        self.voice_sample = Path(self.temp.name) / "my_voice.wav"
        media.silence(str(self.voice_sample), 1)

    def action(self, action, target="", **kwargs):
        project = self.store.get(self.pid)
        return self.studio.command(self.pid, {"revision": project["revision"], "action": action, "target": target, **kwargs})

    def job(self, kind, target="", **kwargs):
        result = self.action(kind, target, **kwargs)["job"]
        self.studio.tick()
        return self.store.job(result["id"])

    def ready(self, reference_voice=True):
        self.assertEqual(self.job("analyze")["status"], "completed")
        self.action("answers", answers={"look": "Natural photography"}, style="Natural photography")
        for asset_id in ("lin", "tower", "key"):
            self.action("import_reference", asset_id, path=str(self.reference), view="design_sheet")
            if asset_id == "lin":
                voice = {"engine": "comfy_reference" if reference_voice else "windows_sapi", "voice_id": "LinVoice",
                         "model_version": "fixed-test-1", "language": "en", "rate": 0, "seed": 42}
                if reference_voice:
                    voice["reference_path"] = str(self.voice_sample)
                self.action("edit_asset", asset_id, description="Red coat", voice=voice)
                self.assertEqual(self.job("voice_sample", asset_id)["status"], "completed")
                self.action("approve_voice", asset_id)
            self.action("approve_asset", asset_id)
        self.assertEqual(self.job("plan")["status"], "completed")
        self.action("approve_plan")

    def produce(self, target):
        self.assertEqual(self.job("shot_audio", target)["status"], "completed")
        self.assertEqual(self.job("shot_image", target)["status"], "completed")
        self.action("approve_image", target, reviewed_image_quality=True)
        result = self.job("shot_video", target)
        self.assertEqual(result["status"], "completed", result["error"])

    def accept(self, target):
        return self.action("approve_video", target, reviewed_identity=True, reviewed_boundary=True, reviewed_audio=True)

    def test_individual_shot_can_produce_while_other_plans_are_unapproved(self):
        self.ready()
        p = self.store.get(self.pid)
        def unapprove(project):
            project['plan_approved'] = False
            for shot in project['shots']:
                shot['planning_approved'] = False
        self.store.update(self.pid, p['revision'], unapprove)
        with self.assertRaisesRegex(ValueError, "Approve this shot"):
            self.action('shot_image', 'shot_1')
        self.action('approve_shot_plan', 'shot_1')
        self.assertFalse(self.store.get(self.pid)['plan_approved'])
        self.produce('shot_1')
        self.action('approve_shot_plan', 'shot_3')
        self.produce('shot_3')
        self.action('approve_shot_plan', 'shot_2')
        self.assertEqual(self.job('shot_audio', 'shot_2')['status'], 'completed')
        with self.assertRaisesRegex(ValueError, 'Accept the preceding'):
            self.action('shot_image', 'shot_2')

    def test_bulk_keyframes_append_once_and_skip_continuity_dependencies(self):
        self.ready()
        previous = self.action('shot_audio', 'shot_1')['job']
        result = self.action('queue_keyframes')
        self.assertEqual([j['payload']['target'] for j in result['jobs']], ['shot_1','shot_3'])
        self.assertEqual(result['skipped'], [{'id':'shot_2','reason':'needs preceding accepted clip'}])
        again = self.action('queue_keyframes')
        self.assertEqual(again['jobs'], [])
        self.assertEqual([j['payload']['target'] for j in reversed(self.store.jobs(self.pid)) if j['status']=='queued'], ['shot_1','shot_1','shot_3'])
        self.studio.tick()
        self.assertEqual(self.store.job(previous['id'])['status'],'completed')

    def test_complete_dialogue_flow_resumes_and_locks_external_voice(self):
        self.ready()
        initial = copy.deepcopy(self.store.get(self.pid)["assets"]["lin"]["approved"]["voice"])
        self.produce("shot_1")
        with self.assertRaisesRegex(ValueError, "Accept the preceding"):
            self.action("shot_image", "shot_2")
        self.accept("shot_1")
        # Reopen database and service as on the following day.
        self.store = Store(self.temp.name)
        self.studio = Studio(self.store, self.engine)
        self.produce("shot_2")
        self.assertTrue(self.engine.video_calls[-1]["previous"].endswith(".mp4"))
        self.assertEqual(self.engine.video_calls[-1]["shot"]["relation"], "continue")
        self.action("reject_video", "shot_2", notes="Face drifted during the turn; retain the approved face.")
        result = self.job("shot_video", "shot_2")
        self.assertEqual(result["status"], "completed")
        self.assertIn("Face drifted", self.engine.video_calls[-1]["shot"]["motion_prompt"])
        self.accept("shot_2")
        self.produce("shot_3")
        self.accept("shot_3")
        result = self.job("export")
        self.assertEqual(result["status"], "completed")
        for call in self.engine.speech_calls[1:]:
            self.assertEqual(call["lin"], initial)
        manifest = json.loads(Path(result["result"]["manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["project"]["shots"]), 3)
        self.assertEqual(manifest["project"]["assets"]["lin"]["approved"]["voice"]["reference"]["sha256"], initial["reference"]["sha256"])
        self.assertEqual(len(self.engine.video_calls), 4, "Retry must not rebuild the accepted first shot")

    def test_approvals_and_missing_voice_are_not_bypassed(self):
        self.job("analyze")
        with self.assertRaisesRegex(ValueError, "clarification"):
            self.action("plan")
        self.action("answers", answers={"look": "Photo"})
        for asset_id in ("lin", "tower", "key"):
            self.action("import_reference", asset_id, path=str(self.reference), view="design_sheet")
            self.action("approve_asset", asset_id)
        with self.assertRaisesRegex(ValueError, "voice auditions"):
            self.action("plan")

    def test_stale_edits_pause_and_uncertainty_do_not_launch_duplicate_work(self):
        old_revision = self.store.get(self.pid)["revision"]
        self.action("pause", paused=True)
        with self.assertRaises(Conflict):
            self.studio.command(self.pid, {"revision": old_revision, "action": "analyze"})
        self.action("pause", paused=False)
        queued = self.action("analyze")["job"]
        self.action("pause", paused=True)
        self.assertFalse(self.studio.tick())
        self.assertEqual(self.store.job(queued["id"])["status"], "queued")
        self.action("pause", paused=False)
        self.studio.tick()
        self.engine.uncertain = True
        result = self.job("asset_image", "lin")
        self.assertEqual(result["status"], "uncertain")
        self.assertFalse(self.studio.tick())
        with self.assertRaises(Conflict):
            self.action("asset_image", "lin")
        self.engine.uncertain = False
        self.store.reconcile(result["id"])
        self.studio.tick()
        self.assertEqual(self.store.job(result["id"])["status"], "completed")

    def test_voice_change_after_plan_and_unreviewed_video_are_rejected(self):
        self.ready()
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.action("edit_asset", "lin", description="Changed face")
        self.produce("shot_1")
        with self.assertRaisesRegex(ValueError, "Review identity"):
            self.action("approve_video", "shot_1")
        with self.assertRaisesRegex(ValueError, "observed ending"):
            self.action("approve_video", "shot_1", reviewed_identity=True, reviewed_boundary=True,
                        reviewed_audio=True, actual_outgoing={"wrong": "state"})

    def test_evidence_whitespace_is_restored_from_source_without_changing_words(self):
        value = extracted()
        source = STORY.replace("a red coat", "a  red\ncoat")
        result = contracts.analysis(value, source)
        self.assertEqual(result["assets"][0]["evidence"], ["Lin wears a  red\ncoat."])

    def test_character_design_set_resumes_and_publishes_all_angles(self):
        self.job("analyze")
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append((job["id"], prompt, copy.deepcopy(refs)))
            if len(calls) == 2:
                raise Pending("Second view queued")
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        job = self.job("asset_image", "lin")
        self.assertEqual(job["status"], "running")
        self.studio.tick()
        self.assertEqual(self.store.job(job["id"])["status"], "completed")
        candidate = self.store.get(self.pid)["assets"]["lin"]["candidate"]
        self.assertEqual(len(candidate["views"]), 5)
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[1][0], calls[2][0])
        for call in calls[1:]:
            self.assertEqual(call[2][0]["sha256"], candidate["views"][0]["sha256"])
        self.action("approve_asset_candidate", "lin")
        asset = self.store.get(self.pid)["assets"]["lin"]
        self.assertEqual(asset["images"][0]["role"], "design_sheet")
        self.assertEqual(len(asset["images"]), 6)
        self.action("approve_asset", "lin")
        self.assertEqual(len(self.store.get(self.pid)["assets"]["lin"]["approved"]["images"]), 6)

    def test_single_view_character_cannot_be_published(self):
        self.job("analyze")
        self.action("import_reference", "lin", path=str(self.reference), view="front")
        with self.assertRaisesRegex(ValueError, "multi-angle"):
            self.action("approve_asset", "lin")

    def test_opening_scene_can_restore_its_only_explicit_selected_location(self):
        self.ready()
        assets = self.store.get(self.pid)["assets"]
        value = shot_plan()
        value["shots"][0]["incoming"]["location_id"] = "none"
        result = contracts.plan(value, assets)
        self.assertEqual(result[0]["incoming"]["location_id"], "tower")
        self.assertEqual(value["shots"][0]["incoming"]["location_id"], "none")
        value["shots"][0]["incoming"]["location_id"] = "invented_place"
        with self.assertRaisesRegex(ValueError, "incoming.location_id"):
            contracts.plan(value, assets)
        value["shots"][0]["incoming"]["location_id"] = "none"
        assets["other_place"] = {**copy.deepcopy(assets["tower"]), "id": "other_place"}
        value["shots"][0]["asset_ids"].append("other_place")
        with self.assertRaisesRegex(ValueError, "incoming.location_id"):
            contracts.plan(value, assets)

    def test_explicit_approved_location_is_added_when_model_omits_reference_slot(self):
        self.ready()
        assets = self.store.get(self.pid)["assets"]
        value = shot_plan()
        value["shots"][0]["asset_ids"].remove("tower")
        value["shots"][0]["incoming"]["location_id"] = "none"
        result = contracts.plan(value, assets)
        self.assertIn("tower", result[0]["asset_ids"])
        self.assertEqual(result[0]["incoming"]["location_id"], "tower")
        self.assertNotIn("tower", value["shots"][0]["asset_ids"])

    def test_invalid_plan_gets_one_durable_correction_attempt(self):
        from unittest.mock import patch
        self.ready()
        project = self.store.get(self.pid)
        self.store.update(self.pid, project["revision"], lambda p: p.update(shots=[], plan_approved=False))
        invalid = shot_plan()
        invalid["shots"][0]["incoming"]["location_id"] = "invented_place"
        replies = [{"text": json.dumps(invalid)}, {"text": json.dumps(shot_plan())}]
        with patch.object(self.engine, "text", side_effect=replies) as run:
            result = self.job("plan")
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(run.call_count, 2)
        self.assertNotEqual(run.call_args_list[0].args[0]["id"], run.call_args_list[1].args[0]["id"])

    def test_failed_plan_correction_does_not_loop(self):
        from unittest.mock import patch
        self.ready()
        project = self.store.get(self.pid)
        self.store.update(self.pid, project["revision"], lambda p: p.update(shots=[], plan_approved=False))
        invalid = shot_plan()
        invalid["shots"][0]["incoming"]["location_id"] = "invented_place"
        with patch.object(self.engine, "text", return_value={"text": json.dumps(invalid)}) as run:
            result = self.job("plan")
        self.assertEqual(result["status"], "failed")
        self.assertIn("correction still needs review", result["error"])
        self.assertEqual(run.call_count, 2)

    def test_lettering_can_be_reapplied_after_candidate_was_accepted(self):
        self.job("analyze")
        blank = self.studio.project_root(self.pid)/"blank-book.png"
        Image.new("RGB", (1024, 1024), "brown").save(blank)
        imported = self.studio._managed(self.pid, {"path": str(blank)}, "image")
        project = self.store.get(self.pid)
        self.store.update(self.pid, project["revision"], lambda p: p["assets"]["key"].update(images=[{**imported, "role": "main", "unlettered_path": imported["path"]}]))
        self.action("edit_asset", "key", design_spec={"exact_text": "记录", "label_box": "0.25,0.18,0.5,0.16"})
        self.action("apply_prop_label", "key")
        asset = self.store.get(self.pid)["assets"]["key"]
        self.assertEqual(asset["candidate"]["exact_text"], "记录")
        self.assertEqual(asset["images"][0]["sha256"], imported["sha256"])
        self.assertNotEqual(asset["candidate"]["sha256"], imported["sha256"])
        self.action("approve_asset_candidate", "key")
        self.assertIsNone(self.store.get(self.pid)["assets"]["key"].get("candidate"))
        self.action("apply_prop_label", "key")
        self.assertEqual(self.store.get(self.pid)["assets"]["key"]["candidate"]["exact_text"], "记录")

    def test_shadow_design_uses_only_full_body_silhouettes(self):
        self.action("add_asset", name="Wolf shadow", kind="character", form="shadow", description="Wolf-shaped shadow")
        asset = next(a for a in self.store.get(self.pid)["assets"].values() if a["name"] == "Wolf shadow")
        self.action("edit_asset", asset["id"], design_spec={"species": "wolf"})
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append((prompt, copy.deepcopy(refs)))
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        self.assertEqual(self.job("asset_image", asset["id"])["status"], "completed")
        candidate = self.store.get(self.pid)["assets"][asset["id"]]["candidate"]
        self.assertEqual(len(candidate["views"]), 4)
        self.assertNotIn("face_closeup", [v["role"] for v in candidate["views"]])
        for prompt, refs in calls:
            self.assertIn("SHADOW SILHOUETTE", prompt)
            self.assertIn("solid black", prompt)
            self.assertIn("ENTIRE silhouette", prompt)
            self.assertNotIn("Tight animal head portrait", prompt)
            self.assertNotIn("realistic photographic", prompt)
        for _, refs in calls[1:]:
            self.assertEqual(refs[0]["sha256"], candidate["views"][0]["sha256"])

    def test_new_location_can_be_added_after_background_revision_changes(self):
        self.job("analyze")
        stale_revision = self.store.get(self.pid)["revision"]
        self.job("asset_image", "key")
        result = self.studio.command(self.pid, {"revision": stale_revision, "action": "add_asset", "name": "Village square", "kind": "location", "description": "A stone square"})
        added = next(a for a in result["project"]["assets"].values() if a["name"] == "Village square")
        self.assertEqual(added["kind"], "location")
        self.assertIn("key", result["project"]["assets"])
        self.assertTrue(result["project"]["assets"]["key"]["candidate"])
        with self.assertRaises(Conflict):
            self.studio.command(self.pid, {"revision": stale_revision, "action": "edit_asset", "target": "key", "description": "Stale overwrite"})

    def test_published_design_can_be_reopened_and_replaced_without_losing_history(self):
        self.job("analyze")
        self.action("import_reference", "lin", path=str(self.reference), view="design_sheet")
        self.action("approve_asset", "lin")
        published = copy.deepcopy(self.store.get(self.pid)["assets"]["lin"]["approved"])
        self.action("approve_asset", "lin")
        self.assertEqual(len(self.store.get(self.pid)["assets"]["lin"]["versions"]), 1)
        self.action("edit_published_asset", "lin")
        self.action("edit_asset", "lin", description="New red coat design")
        draft = self.store.get(self.pid)["assets"]["lin"]
        self.assertIsNone(draft["approved"])
        self.assertEqual(draft["versions"][0], published)
        self.action("approve_asset", "lin")
        replacement = self.store.get(self.pid)["assets"]["lin"]
        self.assertEqual(replacement["approved"]["version"], 2)
        self.assertEqual(replacement["versions"][0], published)
        self.assertEqual(len(replacement["versions"]), 2)

    def test_animal_design_preserves_species_without_a_human_handler(self):
        from studio.character_design import species_of
        self.assertEqual(species_of({"description": "Yellow dog, chained."}), "dog")
        self.assertEqual(species_of({"description": "A person", "design_spec": {"species": "dragon"}}), "dragon")
        self.job("analyze")
        self.action("edit_asset", "lin", description="Yellow dog, chained.", design_spec={"species": "dog", "body": "Medium quadruped"})
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append(prompt)
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        self.assertEqual(self.job("asset_image", "lin")["status"], "completed")
        for prompt in calls:
            self.assertIn("The only subject is one dog", prompt)
            self.assertIn("Animal-only", prompt)
            self.assertIn("four legs", prompt)
            self.assertNotIn("relaxed brows and cheeks", prompt)

    def test_manual_character_variant_and_physical_design_are_saved(self):
        self.job("analyze")
        self.action("edit_asset", "lin", design_spec={"body": "Tall, broad shoulders", "face": "Long oval face", "outfit": "Red coat"})
        self.action("add_asset", name="Lin shadow", kind="character", identity_id="lin", form="shadow", description="Featureless silhouette")
        variant = next(a for a in self.store.get(self.pid)["assets"].values() if a["name"] == "Lin shadow")
        self.assertEqual(variant["identity_id"], "lin")
        self.assertEqual(variant["design_spec"]["body"], "Tall, broad shoulders")
        self.assertEqual(variant["form"], "shadow")
        self.assertEqual(variant["images"], [])
        with self.assertRaisesRegex(ValueError, "existing character"):
            self.action("add_asset", name="Bad variant", kind="character", identity_id="missing")

    def test_design_prompt_excludes_scene_acting_and_checks_stale_candidate(self):
        self.job("analyze")
        self.action("answers", answers={"look": "smiling in heavy rain"}, style="Fog and rainy landscapes")
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append(prompt)
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        self.job("asset_image", "lin")
        for prompt in calls:
            self.assertNotIn("smiling in heavy rain", prompt)
            self.assertNotIn("Fog and rainy landscapes", prompt)
            self.assertIn("neutral resting face", prompt)
        self.action("edit_asset", "lin", design_spec={"body": "Stocky and short"})
        with self.assertRaisesRegex(ValueError, "older design"):
            self.action("approve_asset_candidate", "lin")

    def test_fifo_queue_survives_restart_pause_and_cancellation(self):
        self.job("analyze")
        first = self.action("asset_image", "tower")["job"]
        second = self.action("asset_image", "key")["job"]
        third = self.action("asset_image", "tower")["job"]
        self.assertEqual(self.store.queue_positions()[first["id"]], 1)
        self.assertEqual(self.store.queue_positions()[second["id"]], 2)
        self.action("cancel_job", third["id"])
        self.assertEqual(self.store.job(third["id"])["status"], "cancelled")
        self.engine.pending_once = True
        self.studio.tick()
        self.assertEqual(self.store.job(first["id"])["status"], "running")
        self.assertEqual(self.store.job(second["id"])["status"], "queued")
        fourth = self.action("asset_image", "tower")["job"]
        self.action("pause", paused=True)
        self.store = Store(self.temp.name)
        self.studio = Studio(self.store, self.engine)
        self.studio.tick()  # Active work completes even when paused.
        self.assertEqual(self.store.job(first["id"])["status"], "completed")
        self.assertFalse(self.studio.tick())
        self.assertEqual(self.store.job(second["id"])["status"], "queued")
        self.action("pause", paused=False)
        self.studio.tick()
        self.assertEqual(self.store.job(second["id"])["status"], "completed")
        self.assertEqual(self.store.job(fourth["id"])["status"], "queued")
        self.studio.tick()
        self.assertEqual(self.store.job(fourth["id"])["status"], "completed")

    def test_failed_queued_job_does_not_block_independent_next_job(self):
        self.job("analyze")
        first = self.action("asset_image", "tower")["job"]
        second = self.action("asset_image", "key")["job"]
        self.action("edit_asset", "tower", description="Updated tower")
        self.studio.tick()
        self.assertEqual(self.store.job(first["id"])["status"], "failed")
        self.studio.tick()
        self.assertEqual(self.store.job(second["id"])["status"], "completed")
        with self.assertRaises(Conflict):
            self.action("cancel_job", second["id"])

    def test_regeneration_changes_seed_and_preserves_approved_reference(self):
        self.job("analyze")
        self.action("import_reference", "tower", path=str(self.reference))
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append((job["id"], seed, prompt, refs))
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        first = self.job("asset_image", "tower")
        second = self.job("asset_image", "tower", correction="Use natural stone")
        self.assertEqual(second["status"], "completed")
        self.assertNotEqual(first["id"], second["id"])
        self.assertNotEqual(calls[0][1], calls[4][1])
        self.assertIn("Use natural stone", calls[4][2])
        self.assertEqual(calls[0][3], calls[4][3])
        self.assertFalse(self.store.get(self.pid)["assets"]["tower"]["approved"])

    def test_evidence_rejects_changed_words(self):
        value = extracted()
        source = STORY.replace("a red coat", "a  red\ncoat")
        result = contracts.analysis(value, source)
        self.assertEqual(result["assets"][0]["evidence"], ["Lin wears a  red\ncoat."])
        self.assertEqual(value["assets"][0]["evidence"], ["Lin wears a red coat."])
        value["assets"][0]["evidence"] = ["Lin wears a blue coat."]
        with self.assertRaisesRegex(ValueError, "exact source"):
            contracts.analysis(value, source)

    def test_location_set_resumes_with_one_spatial_anchor_and_publishes_sheet(self):
        self.job("analyze")
        self.action("edit_asset", "tower", design_spec={"layout": "Door faces the path", "landmarks": "One blue door"})
        calls = []
        original = self.engine.image
        def recording(job, prompt, refs, seed=42):
            calls.append((job["id"], prompt, copy.deepcopy(refs)))
            if len(calls) == 2:
                raise Pending("Reverse view queued")
            return original(job, prompt, refs, seed)
        self.engine.image = recording
        job = self.job("asset_image", "tower")
        self.assertEqual(job["status"], "running")
        self.studio.tick()
        self.assertEqual(self.store.job(job["id"])["status"], "completed")
        candidate = self.store.get(self.pid)["assets"]["tower"]["candidate"]
        self.assertEqual([v["role"] for v in candidate["views"]], ["establishing_wide", "reverse_view", "left_side", "right_side"])
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[1][0], calls[2][0])
        for _, prompt, refs in calls[1:]:
            self.assertEqual(refs[0]["sha256"], candidate["views"][0]["sha256"])
            self.assertIn("Door faces the path", prompt)
        self.action("approve_asset_candidate", "tower")
        self.action("approve_asset", "tower")
        approved = self.store.get(self.pid)["assets"]["tower"]["approved"]
        self.assertEqual(approved["images"][0]["role"], "design_sheet")
        self.assertEqual(len(approved["images"]), 5)
        self.assertEqual(approved["design_spec"]["landmarks"], "One blue door")

    def test_malformed_model_output_and_broken_state_chain_fail_validation(self):
        value = extracted()
        value["assets"][0]["evidence"] = ["invented person"]
        with self.assertRaisesRegex(ValueError, "exact source"):
            contracts.analysis(value, STORY)
        self.ready()
        value = shot_plan()
        value["shots"][1]["incoming"]["held_props"] = {"key": "on floor"}
        with self.assertRaisesRegex(ValueError, "Continuity state mismatch"):
            contracts.plan(value, self.store.get(self.pid)["assets"])
        value = shot_plan()
        with self.assertRaisesRegex(ValueError, "cannot continue"):
            contracts.plan(value, self.store.get(self.pid)["assets"], {**contracts.CAPABILITIES, "multi_frame_context": False})

    def test_silent_and_music_modes_skip_character_voices(self):
        for mode in ("silent", "music"):
            self.engine.dialogue = False
            project = self.studio.create({"title": mode, "story": STORY, "mode": mode,
                "music": {"source": "external", "input_path": str(self.voice_sample), "lyrics_applicable": False, "lyrics": "", "generation_prompt": ""}})
            self.pid = project["id"]
            if mode == "music":
                with self.assertRaisesRegex(ValueError, "music before"):
                    self.action("analyze")
                self.assertEqual(self.job("prepare_music")["status"], "completed")
            self.job("analyze")
            self.action("answers", answers={"look": "Photo"})
            for key in ("lin", "tower", "key"):
                self.action("import_reference", key, path=str(self.reference), view="design_sheet")
                self.action("approve_asset", key)
            self.assertEqual(self.job("plan")["status"], "completed")
            self.action("approve_plan")
            self.assertEqual(self.job("shot_audio", "shot_1")["status"], "completed")
            self.assertFalse(self.engine.speech_calls)

    def test_music_lyrics_and_generation_intake_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "lyrics"):
            self.studio.create({"title": "Music", "story": STORY, "mode": "music",
                               "music": {"source": "generate", "lyrics_applicable": True, "lyrics": "", "generation_prompt": "Piano"}})
        self.pid = self.studio.create({"title": "Music", "story": STORY, "mode": "music",
            "music": {"source": "generate", "lyrics_applicable": True, "lyrics": "灯塔的光", "generation_prompt": "Piano ballad"}})["id"]
        self.assertEqual(self.job("prepare_music")["status"], "completed")
        self.assertEqual(self.store.get(self.pid)["music"]["lyrics"], "灯塔的光")

    def test_autobuild_stops_at_clarification_and_review_and_finishes_after_acceptance(self):
        self.action("autobuild")
        self.assertTrue(self.studio.tick(), "Automatic dispatcher queues analysis")
        self.assertTrue(self.studio.tick(), "Worker applies analysis")
        self.studio.tick()
        self.assertIn("clarification", self.store.get(self.pid)["waiting"])
        self.ready()
        self.action("autobuild")
        for _ in range(10):
            self.studio.tick()
            shot = self.store.get(self.pid)["shots"][0]
            if shot["candidate_image"]:
                break
        self.studio.tick()
        self.assertIn("starting frame", self.store.get(self.pid)["waiting"])
        self.action("approve_image", "shot_1", reviewed_image_quality=True)
        for _ in range(5):
            self.studio.tick()
        self.assertIsNotNone(self.store.get(self.pid)["shots"][0]["candidate_video"])
        self.assertIsNone(self.store.get(self.pid)["shots"][0]["accepted"])

    def test_optional_machine_review_requests_bounded_repair_without_changing_identity(self):
        self.ready()
        self.produce("shot_1")
        original = copy.deepcopy(self.store.get(self.pid)["assets"]["lin"]["approved"])
        self.engine.can_review = True
        self.engine.review_decisions = ["repair", "pass"]
        self.assertEqual(self.job("review", "shot_1")["status"], "completed")
        self.assertIsNone(self.store.get(self.pid)["shots"][0]["candidate_video"])
        self.assertEqual(self.job("shot_video", "shot_1")["status"], "completed")
        self.assertIn("Face differs", self.engine.video_calls[-1]["shot"]["motion_prompt"])
        self.assertEqual(self.job("review", "shot_1")["status"], "completed")
        self.assertIsNone(self.store.get(self.pid)["shots"][0]["accepted"], "A model may not approve its own clip")
        self.assertEqual(self.store.get(self.pid)["assets"]["lin"]["approved"], original)

    def test_render_attempts_are_bounded(self):
        self.ready()
        self.produce("shot_1")
        for _ in range(2):
            self.action("reject_video", "shot_1", notes="Fix face drift without changing identity.")
            self.assertEqual(self.job("shot_video", "shot_1")["status"], "completed")
        self.action("reject_video", "shot_1", notes="Still drifting.")
        with self.assertRaisesRegex(ValueError, "Three render attempts"):
            self.action("shot_video", "shot_1")

    def test_setting_only_analysis_does_not_require_invented_cast(self):
        value = {"assets": [{"id": "tower", "kind": "location", "name": "Lighthouse", "description": "Lighthouse", "suggestions": "", "evidence": ["lighthouse"]}], "questions": [], "style": "Photo"}
        result = contracts.analysis(value, "A lighthouse at dawn.")
        self.assertEqual([a["kind"] for a in result["assets"]], ["location"])

    def test_spoken_timing_can_be_corrected_without_replacing_the_locked_voice(self):
        self.ready()
        voice = copy.deepcopy(self.store.get(self.pid)["assets"]["lin"]["approved"]["voice"])
        self.job("shot_audio", "shot_1")
        self.action("adjust_timing", "shot_1", duration=3, dialogue=[{"speaker_id": "lin", "text": "I have found the key."}])
        self.assertIsNone(self.store.get(self.pid)["shots"][0]["audio"])
        self.assertEqual(self.store.get(self.pid)["assets"]["lin"]["approved"]["voice"], voice)
        self.assertEqual(self.job("shot_audio", "shot_1")["status"], "completed")

    def test_empty_extraction_waits_for_chat_answers_instead_of_reanalyzing_forever(self):
        from unittest.mock import patch
        reply = {"assets": [], "questions": [{"id": "who", "asset_id": "", "text": "Who is the story about?"}], "style": ""}
        with patch.object(self.engine, "text", return_value={"text": json.dumps(reply)}):
            self.action("autobuild")
            self.studio.tick()
            self.studio.tick()
            self.studio.tick()
            self.assertIn("clarification", self.store.get(self.pid)["waiting"])
            jobs_before = len(self.store.jobs(self.pid))
            self.studio.tick()
            self.assertEqual(len(self.store.jobs(self.pid)), jobs_before)
            self.action("answers", answers={"who": "Lin in a red coat at a lighthouse with a brass key."})
            self.assertEqual(self.studio.next_stage(self.store.get(self.pid))[0], "analyze")


if __name__ == "__main__":
    unittest.main()
