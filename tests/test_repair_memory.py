import json
import unittest
import tempfile
from studio.service import Studio
from studio.store import Store
from tests.test_plan_doctor import RefiningDirectorEngine, make_project
from studio import bible, director, plan_doctor, production_bible, repair_memory, shot_conditioning, visual_review


class RetakeTests(unittest.TestCase):
    def setUp(self):
        self.shot = dict(id="a", asset_ids=["role"], incoming={"cast":["role"]}, outgoing={"cast":["role"]},
                         image_prompt="A dancer in profile.", motion_prompt="She lifts a wrist slowly.",
                         relation="new_scene", duration=5, face_policy={"role":{"mode":"hidden","name":"Dancer"}})
        self.state = dict(shots=[self.shot], rows=[], takes={"a":{"recovery":True}}, reviews=[])

    def test_history_survives_interleaved_jobs_and_rechecks(self):
        row = dict(id="a",stage="video",decision="repair",checks={"face_visibility":"fail"},
                   render_correction="Darken the cheek.",sha256="first")
        self.state["reviews"] = [row,dict(row,id="b"),dict(row,stage="image",checks={"cast":"fail"}),
                                 dict(row,sha256="second"),dict(row,sha256="second")]
        state = json.loads(json.dumps(self.state))
        result = plan_doctor.diagnose_failures(state,0,{},"video")
        self.assertEqual(result["action"],"enrich")
        self.assertEqual(result["repeated"],["face_visibility"])
        self.assertEqual(len(result["history"]),2)
        self.assertEqual(result["history"][0]["tried"],"Darken the cheek.")
        state["reviews"].append(dict(row,decision="pass"))
        self.assertFalse(repair_memory.failures(state,"a","video"))

    def test_other_scene_does_not_override_reveal(self):
        self.state["shots"].append(dict(self.shot,id="b"))
        self.state["reviews"] = [dict(id="b",stage="video",decision="repair",checks={"face_visibility":"fail"})]
        self.assertIn("face_visibility",repair_memory.precautions(self.state,self.shot,{}))
        self.shot["face_policy"]["role"]["mode"]="reveal"
        self.assertFalse(repair_memory.precautions(self.state,self.shot,{}))

    def test_recovery_does_not_recycle_failed_guide(self):
        self.state["reviews"] = [dict(id="a",stage="image",decision="repair",sha256="bad")]
        scene = {"use":"start","image":{"path":"a","sha256":"bad"}}
        project = {"bible":{"scenes":{"1":scene}},"assets":{"role":{"approved":{}}}}
        item = {}
        director.prepare_recovery(item,self.shot,project,0,self.state)
        self.assertTrue(item["fresh"])
        self.assertNotIn("image",item)

    def test_recheck_does_not_restore_an_opening_that_still_fails(self):
        self.shot["image_prompt"]="POV close-up of the right hand."
        row=dict(id="a",stage="video",sha256="take",guide_sha256="guide",decision="repair")
        self.state["reviews"]=[row]
        item=self.state["takes"]["a"]
        item.update(rejected={"sha256":"take"},blocking={"opening":"old"})
        scene={"use":"start","image":{"path":"a","sha256":"guide"}}
        candidate=dict(image=scene["image"],image_pass=True,video=item["rejected"])
        outcome=dict(decision="repair",checks=dict(opening_contact="fail",hand_continuity="fail"),
                     evidence="Wrong wrist at frame one.",
                     correction="Right hand. Show the connected wrist, elbow and shoulder through the motion.")
        director.apply_recheck(self.state,row,candidate,outcome,self.shot)
        self.assertTrue(item["fresh"])
        self.assertNotIn("image",item)
        self.assertNotIn("blocking",item)
        self.assertNotIn("shoulder",item["repair"])
        project={"bible":{"scenes":{"1":scene}},"assets":{"role":{"approved":{}}}}
        director.prepare_recovery(item,self.shot,project,0,self.state)
        self.assertNotIn("image",item)
        self.assertEqual(scene["image"]["sha256"],"guide")
        self.assertEqual(repair_memory.treatment(self.state,self.shot,"image")["focus"],"hands")
        scene["image"]={"path":"b","sha256":"other"}
        director.prepare_recovery(item,self.shot,project,0,self.state)
        self.assertNotIn("image",item)

    def test_old_guide_link_ends_at_script_change(self):
        self.state["reviews"]=[dict(id="a",stage="image",sha256="guide",decision="pass"),
                               dict(id="a",stage="video",sha256="take",decision="repair",
                                    checks=dict(opening_contact="fail"))]
        self.assertTrue(repair_memory.failed_guide(self.state,"a","guide"))
        self.state["reviews"][-1]["superseded_by_split"]=True
        self.assertFalse(repair_memory.failed_guide(self.state,"a","guide"))

    def test_late_switch_keeps_opening_and_preserves_face_safeguard(self):
        row=dict(id="a",stage="video",sha256="one",guide_sha256="guide",decision="repair",
                 checks=dict(hand_continuity="fail"))
        self.state["reviews"]=[row]
        first=repair_memory.treatment(self.state,self.shot,"video")
        self.state["reviews"] += [dict(row,sha256="two",checks=dict(face_continuity="fail")),
                                  dict(row,sha256="three")]
        second=repair_memory.treatment(self.state,self.shot,"video")
        self.assertNotEqual(first["cue"],second["cue"])
        self.assertEqual(second["occurrences"],2)
        self.assertIn("facial",second["cue"])
        self.assertNotIn("transfer",second["cue"])
        self.assertFalse(repair_memory.failed_guide(self.state,"a","guide"))
        self.assertFalse(repair_memory.treatment(self.state,self.shot,"image"))
        self.state["reviews"].append(dict(row,decision="pass"))
        self.assertFalse(repair_memory.treatment(self.state,self.shot,"video"))

    def test_batch_adapts_saved_rejections_before_render(self):
        with tempfile.TemporaryDirectory() as root:
            engine = RefiningDirectorEngine(root)
            engine.maps_production = True
            studio = Studio(Store(root), engine)
            pid = make_project(studio)
            p = studio.store.get(pid)
            end = {"location_id":"tower","cast":["lin"],"outfits":{},"positions":{},"held_props":{},"mechanisms":{}}
            shot = dict(self.shot,id="shot_001",asset_ids=["tower","lin"],incoming=end,outgoing=end,
                        dialogue=[],image_prompt="Lin stands near the lantern.",motion_prompt="Lin raises the lantern.")
            studio.store.update(pid,p["revision"],lambda doc:doc.update(shots=studio.initialize_shots([shot]),
                                storyline_approved=True,plan_approved=True))
            job = studio.command(pid, {"revision":studio.store.get(pid)["revision"],"action":"direct"})["job"]
            state = director.start(engine,job,job["payload"]["snapshot"])
            state["takes"]={"shot_001":{"deferred":{"family":"image"},"attempts":{"image":3}}}
            state["reviews"]=[dict(id="shot_001",stage="image",attempt=i,decision="repair",
                                   sha256=str(i),checks={"framing":"fail"}) for i in (1,2,3)]
            state["direction"]={"camera_and_light":"Low key"}
            path = engine.directory(job)/"cut.json"
            path.write_text(json.dumps(state),encoding="utf8")
            for _ in range(5):
                studio.tick()
                if engine.refine_calls: break
            self.assertEqual(len(engine.refine_calls),1,studio.store.job(job["id"]).get("error"))
            self.assertEqual(engine.refine_calls[0]["repeated_faults"],["framing"])
            self.assertFalse(engine.image_prompts)
            saved=json.loads(path.read_text(encoding="utf8"))
            self.assertNotIn("pending_recovery",saved["takes"]["shot_001"])
            self.assertEqual(saved["takes"]["shot_001"]["refined_for"],"3")

    def test_role_and_visual_echo_are_distinct(self):
        data = br"{\rtf1 [Film]\par Title: Test\par Story: Rain\par [Character: Dancer]\par Resembles: Lin\par [Character: Lin]\par Description: Adult actor}"
        assets = bible.parse(data)["assets"]
        role, actor = assets.values()
        self.assertFalse(role["identity_id"])
        role["images"] = [dict(path="dress",role="full_body_front")]
        actor["images"] = [dict(path="portrait",role="identity_photo"),dict(path="body",role="full_body_back")]
        project = {"assets":{"role":{"approved":role},"actor":{"approved":actor}}}
        production_bible.bind_performers(self.state,project)
        prompt, refs = shot_conditioning.image_inputs(self.shot,{"role":role},"")
        self.assertEqual([r["path"] for r in refs],["dress","body"])
        self.assertIn("own identity",prompt)
        self.assertIn("performer_match",visual_review.instructions({"performers":["Dancer"]},True))
        self.assertIn("silhouette reference",shot_conditioning.reference_name(refs[1],{"role":role}))
        self.shot["face_policy"]["role"]["mode"]="insert"
        self.assertIsNone(shot_conditioning.performer_view(self.shot,"role",role))
        same = bible.parse(data.replace(b"Resembles", b"Performer"))["assets"]
        self.assertEqual(same["asset_001"]["identity_id"],"asset_002")
