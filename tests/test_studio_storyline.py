"""Complete timeline, individual review/replacement and detailed batching tests."""
import copy
import json
from pathlib import Path
import tempfile
import uuid
import unittest
from studio import storyline
from studio.planning_context import PlanningOverflow
from studio.service import Studio
from studio.store import Store
from tests.test_studio_production import FakeEngine, extracted, STORY


class StoryEngine(FakeEngine):
    supports_storyline = True

    def directory(self, job):
        directory = self.root/"projects"/job["project_id"]/"jobs"/job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def text(self, job, instruction):
        self.text_calls.append((job["id"], instruction))
        data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
        if instruction.startswith("TASK: storyline"):
            rows = [{"id": slot["id"], "summary": ("Replacement: "+data["instructions"] if data.get("replace_only") else f"Story beat {slot['id']}: Lin searches the lighthouse."),
                     "location_id": "tower", "cast": ["lin"], "asset_ids": ["tower", "lin"],
                     "relation": "new_scene" if index == 0 else "cut"} for index, slot in enumerate(data["timeline"])]
            if data.get("replace_only"):
                rows[0]["relation"] = data["current"]["relation"]
            self.last_schema = job.get("json_schema")
            self.schemas=getattr(self,"schemas",[])+[job.get("json_schema")]
            return {"text": json.dumps({"shots": rows})}
        rows = []
        for item in data["approved_storyline_batch"]:
            state = {"location_id": item["location_id"], "cast": item["cast"], "outfits": {"lin": "red coat"},
                     "positions": {"lin": "inside"}, "held_props": {}, "mechanisms": {}}
            rows.append({"id": item["id"], "relation": item["relation"], "duration": item["duration"], "asset_ids": item["asset_ids"],
                         "image_prompt": "Lin in the lighthouse", "motion_prompt": item["summary"], "dialogue": [],
                         "incoming": copy.deepcopy(state), "outgoing": copy.deepcopy(state)})
        return {"text": json.dumps({"shots": rows})}


class StorylineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)
        self.engine = StoryEngine(self.temp.name)
        self.studio = Studio(self.store, self.engine)
        p = self.store.create("Full MV", STORY, "music", {"source": "external", "lyrics": "", "lyrics_applicable": False,
                    "prepared": {"analysis": {"duration": 243.64, "bpm_estimate": 88.2}}})
        self.pid = p["id"]
        assets = {}
        for a in extracted()["assets"]:
            approved = {**a, "version": 1, "images": [{"role": "design_sheet"}], "voice": None}
            assets[a["id"]] = {**a, "approved": approved, "images": approved["images"]}
        self.store.update(self.pid, p["revision"], lambda value: value.update(assets=assets))

    def action(self, action, target="", **extra):
        return self.studio.command(self.pid, {"revision": self.store.get(self.pid)["revision"], "action": action, "target": target, **extra})

    def generate(self):
        job = self.action("plan")["job"]
        self.finish_plan(job["id"])
        self.assertEqual(self.store.job(job["id"])["status"], "completed", self.store.job(job["id"])["error"])
        return self.store.get(self.pid)

    def finish_plan(self,job_id):
        for _ in range(50):
            if self.store.job(job_id)["status"] not in {"running","queued"}:
                break
            self.studio.tick()

    def finish_details(self):
        for _ in range(50):
            active = [j for j in self.store.jobs(self.pid) if j["kind"] == "detail_plan" and j["status"] in {"queued", "running"}]
            if not active:
                break
            self.studio.tick()
        latest = next(j for j in self.store.jobs(self.pid) if j["kind"] == "detail_plan")
        self.assertEqual(latest["status"], "completed", latest["error"])

    def test_auto_split_storyline_and_details_keep_all_ids_and_continuity(self):
        original = self.engine.text
        small = []
        def limited(job, prompt):
            count = job["json_schema"]["properties"]["shots"]["maxItems"]
            if count > 2:
                raise PlanningOverflow({"required":18000,"context_max":16384})
            small.append(job["id"])
            return original(job,prompt)
        self.engine.text = limited
        p = self.generate()
        self.action("approve_storyline")
        self.finish_details()
        shots = self.store.get(self.pid)["shots"]
        self.assertEqual(len(shots),41)
        self.assertEqual([s["id"] for s in shots], [r["id"] for r in p["storyline"]])
        self.assertEqual(len(set(small)),42)

    def test_full_music_timeline_is_reviewed_then_expanded_in_resumable_batches(self):
        p = self.generate()
        self.assertEqual(len(p["storyline"]), 41)
        self.assertEqual(p["shots"], [])
        self.assertAlmostEqual(sum(r["duration"] for r in p["storyline"]), 243.64, delta=1/24)
        self.assertTrue(all(1 <= r["duration"] <= 8 for r in p["storyline"]))
        self.assertTrue(all(schema["properties"]["shots"]["minItems"]<=8 for schema in self.engine.schemas))
        self.assertEqual(sum(schema["properties"]["shots"]["minItems"] for schema in self.engine.schemas),41)
        self.action("approve_storyline_shot", p["storyline"][0]["id"])
        self.assertFalse(self.store.get(self.pid)["storyline_approved"])
        result = self.action("approve_storyline")
        self.assertEqual(result["job"]["kind"], "detail_plan")
        self.studio.tick()
        job = self.store.job(result["job"]["id"])
        self.assertEqual(job["status"], "running")
        progress = self.studio.status(self.pid)["jobs"][0]["progress"]
        self.assertEqual(progress["completed_shots"], 4)
        self.store = Store(self.temp.name)
        self.studio = Studio(self.store, self.engine)
        self.finish_details()
        p = self.store.get(self.pid)
        self.assertEqual(len(p["shots"]), 41)
        detail_calls = [text for _, text in self.engine.text_calls if "DETAILED BATCH" in text]
        self.assertEqual(len(detail_calls), 11)
        for shot in p["shots"][:-1]:
            self.action("approve_shot_plan", shot["id"])
        self.assertFalse(self.store.get(self.pid)["plan_approved"])
        self.action("approve_shot_plan", p["shots"][-1]["id"])
        self.assertTrue(self.store.get(self.pid)["plan_approved"])

    def test_edit_one_story_beat_preserves_other_approvals_and_rebuilds_only_suffix(self):
        self.generate()
        self.action("approve_storyline")
        self.finish_details()
        p = self.store.get(self.pid)
        first = copy.deepcopy(p["shots"][0])
        target = p["storyline"][1]["id"]
        self.action("edit_storyline_shot", target, summary="Lin opens the blue door.")
        p = self.store.get(self.pid)
        self.assertEqual(p["shots"], [first])
        self.assertFalse(p["storyline"][1]["approved"])
        self.assertTrue(p["storyline"][0]["approved"])
        self.assertTrue(p["storyline"][2]["approved"])
        self.action("approve_storyline_shot", target)
        self.finish_details()
        self.assertEqual(self.store.get(self.pid)["shots"][0], first)
        self.assertIn("opens the blue door", self.store.get(self.pid)["shots"][1]["motion_prompt"])

    def test_ai_replacement_changes_only_requested_story_beat(self):
        before = self.generate()["storyline"]
        target = before[1]["id"]
        job = self.action("replace_storyline", target, notes="Show the brass key instead")["job"]
        self.studio.tick()
        self.assertEqual(self.store.job(job["id"])["status"], "completed", self.store.job(job["id"])["error"])
        after = self.store.get(self.pid)["storyline"]
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[2:], after[2:])
        self.assertNotEqual(before[1]["summary"], after[1]["summary"])
        self.assertEqual(before[1]["start"], after[1]["start"])
        self.assertEqual(before[1]["duration"], after[1]["duration"])
        self.assertEqual(before[1]["relation"], after[1]["relation"])

    def test_partial_opening_is_rejected_instead_of_being_published_as_full_plan(self):
        project = self.store.get(self.pid)
        slots = storyline.timeline(project)
        value = {"shots": [{"id": slots[0]["id"], "summary": "Opening", "location_id": "tower", "cast": [], "asset_ids": ["tower"], "relation": "new_scene"}]}
        with self.assertRaisesRegex(ValueError, "all 41"):
            storyline.validate(value, slots, project["assets"])

    def test_retry_reuses_only_complete_valid_shots_and_replans_blank_padding(self):
        previous=self.action("plan")["job"]
        p=previous["payload"]["snapshot"]
        slots=storyline.timeline(p)
        response=self.engine.text(previous,storyline._prompt(p,slots))
        parsed=json.loads(response["text"])
        parsed["shots"][-1]["summary"]=""
        child={**previous,"id":str(uuid.uuid5(uuid.UUID(previous["id"]),"storyline"))}
        (self.engine.directory(child)/"reply.json").write_text(json.dumps({"text":json.dumps(parsed)}),encoding="utf-8")
        self.store.finish(previous["id"],"failed",error="Truncated correction after invalid blank summaries")
        retried=self.action("plan")["job"]
        self.assertEqual(retried["payload"]["options"]["resume_from"],previous["id"])
        self.finish_plan(retried["id"])
        result=self.store.job(retried["id"])
        self.assertEqual(result["status"],"completed",result["error"])
        recovery=json.loads((self.engine.directory(retried)/"recovered_prefix.json").read_text())
        self.assertEqual(recovery["complete_shots"],40)
        self.assertEqual(len(self.store.get(self.pid)["storyline"]),41)
        self.assertTrue(all(row["summary"] for row in self.store.get(self.pid)["storyline"]))

    def test_storyline_batch_checkpoints_survive_restart_without_publishing_a_prefix(self):
        job=self.action("plan")["job"]
        self.studio.tick()
        self.assertEqual(self.store.job(job["id"])["status"],"running")
        self.assertEqual(self.store.get(self.pid)["storyline"],[])
        first_id=self.engine.text_calls[0][0]
        self.store=Store(self.temp.name)
        self.studio=Studio(self.store,self.engine)
        self.finish_plan(job["id"])
        self.assertEqual(self.store.job(job["id"])["status"],"completed")
        self.assertEqual(sum(call[0]==first_id for call in self.engine.text_calls),1)

    def test_partial_json_keeps_only_objects_closed_before_the_cutoff(self):
        text='{"shots":[{"id":"shot_001","summary":"a {shape} and \\"quote\\""},{"id":"shot_002","summary":"unfinished'
        rows=storyline.complete_shot_objects(text)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["id"],"shot_001")

    def test_failed_details_resume_checkpoint_and_valid_cached_batch(self):
        from studio.comfy import Pending
        project = self.generate()
        old = {'id': str(uuid.uuid4()), 'project_id': self.pid, 'kind': 'detail_plan', 'payload': {'options': {}}}
        for _ in range(2):
            with self.assertRaises(Pending):
                storyline.detailed(self.engine, old, project)
        checkpoint = self.engine.directory(old)/'detailed_plan.json'
        saved = json.loads(checkpoint.read_text(encoding='utf-8'))
        checkpoint.write_text(json.dumps(saved[:4]), encoding='utf-8')
        child = {**old, 'id': str(uuid.uuid5(uuid.UUID(old['id']), 'details_4_correction'))}
        (self.engine.directory(child)/'reply.json').write_text(json.dumps({'text': json.dumps({'shots': saved[4:]})}), encoding='utf-8')
        retry = {**old, 'id': str(uuid.uuid4()), 'payload': {'options': {'resume_from': old['id']}}}
        before = len(self.engine.text_calls)
        with self.assertRaises(Pending):
            storyline.detailed(self.engine, retry, project)
        recovered = json.loads((self.engine.directory(retry)/'detailed_plan.json').read_text(encoding='utf-8'))
        self.assertEqual(len(recovered), 12)
        self.assertEqual(recovered[:8], saved)
        self.assertEqual(len(self.engine.text_calls)-before, 1)

    def test_new_storyline_revision_retains_the_previously_approved_plan(self):
        self.generate()
        self.action("approve_storyline")
        self.finish_details()
        self.action("approve_plan")
        old = copy.deepcopy(self.store.get(self.pid)["shots"])
        result = self.action("new_storyline_revision")
        self.assertEqual(result["job"]["kind"], "plan")
        current = self.store.get(self.pid)
        self.assertEqual(current["shots"], [])
        self.assertFalse(current["plan_approved"])
        self.assertEqual(current["plan_history"][-1]["shots"], old)
        self.assertTrue(current["plan_history"][-1]["plan_approved"])
        self.finish_plan(result["job"]["id"])
        self.assertEqual(len(self.store.get(self.pid)["storyline"]), 41)
        self.assertEqual(self.store.get(self.pid)["plan_history"][-1]["shots"], old)


if __name__ == "__main__":
    unittest.main()
