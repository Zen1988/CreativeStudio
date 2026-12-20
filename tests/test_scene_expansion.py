import copy
import json
import unittest
import uuid
from unittest.mock import Mock

from studio import director, scene_expansion as expand, scene_blueprint, shot_conditioning, visual_review
from studio.planning_context import PlanningOverflow


class ShotDetailTests(unittest.TestCase):
    def setUp(self):
        self.job = {"id":str(uuid.uuid4())}
        self.project = {"assets":{"actor":{"name":"Lin","kind":"character"}}}
        self.state = {"shots":[],"rows":[]}
        for i in range(6):
            self.state["shots"].append(dict(id=f"S{i}",incoming={"cast":["actor"]},outgoing={"cast":["actor"]},
                relation="new_scene",image_prompt="Lin seated at a desk",motion_prompt="She lowers her hand.",
                asset_ids=["actor"],duration=4,scene_plan={"camera":"50 mm","story":"Lower hand"}))
            self.state["rows"].append({"scene_plan":{"look":"Cold side light"}})
        self.engine = Mock()
        self.engine.text.side_effect = self.reply

    def reply(self,job,prompt):
        shots = job["json_schema"]["properties"]
        return {"text":json.dumps({key:{**dict.fromkeys(spec["required"],"warm reflections"),
                                         "camera":"unwanted closeup"} for key,spec in shots.items()})}

    def step(self):
        return expand.step(self.engine,self.job,self.project,self.state,Mock())

    def test_only_gaps_change_and_restart_continues(self):
        before = copy.deepcopy(self.state)
        self.assertTrue(self.step())
        self.assertEqual(len(expand.prepare(self.state,self.project)),1)
        self.state = json.loads(json.dumps(self.state))
        self.assertTrue(self.step())
        self.assertFalse(self.step())
        self.assertEqual(self.engine.text.call_count,2)
        for i,s in enumerate(self.state["shots"]):
            plan = s["scene_plan"]
            self.assertTrue(all(plan[k] for k in scene_blueprint.SCENE_PLAN_KEYS))
            self.assertEqual(plan,self.state["rows"][i]["scene_plan"])
            self.assertEqual(plan["camera"],"50 mm")
            self.assertEqual(plan["look"],"Cold side light")
            self.assertEqual(plan["story"],"Lower hand")
            self.assertEqual({**s,"scene_plan":before["shots"][i]["scene_plan"]},before["shots"][i])
            self.assertIn("warm reflections",shot_conditioning.video_prompt(s,self.project["assets"]))
            self.assertIn("warm reflections",shot_conditioning.image_inputs(s,self.project["assets"],"")[0])

    def test_smaller_batch_and_invalid_data(self):
        def narrow(job,prompt):
            if len(job["json_schema"]["required"])>2:
                raise PlanningOverflow({"context_max":500,"required":800})
            return self.reply(job,prompt)
        self.engine.text.side_effect = narrow
        self.step()
        self.assertEqual(len(expand.prepare(self.state,self.project)),4)
        self.engine.text.side_effect = lambda *args: {"text":"{}"}
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            self.step()
        self.assertEqual(len(expand.prepare(self.state,self.project)),4)

    def test_scale_evidence_and_repair(self):
        shot = self.state["shots"][0]
        cue = expand.scale_cue(shot,self.project["assets"])
        self.assertIn("elbow",cue)
        self.assertIn("set_scale",visual_review.instructions({"scale_cue":cue},False))
        self.assertTrue(visual_review.build_problem({"set_scale":"fail"}))
        self.assertIn("torso",director.repair_direction(shot,{"checks":{"set_scale":"fail"}}))
        shot["image_prompt"] = "forced perspective at the desk"
        self.assertFalse(expand.scale_cue(shot,self.project["assets"]))

    def test_script_lock_and_cut_take_priority_over_inferred_camera_and_exit(self):
        data = {"action":"24mm wide. 锁机。窗户亮起，切到楼梯。","opening":"24mm wide.",
                "missing":["camera","continuity"]}
        extra = {"camera":"slow zoom","continuity":"Enter the stairwell."}
        protected = expand.protect(data,extra)
        self.assertIn("24mm",protected["camera"])
        self.assertNotIn("zoom",protected["camera"])
        self.assertIn("窗户亮起",protected["continuity"])
        self.assertNotIn("stairwell",protected["continuity"])
        self.assertEqual(expand.protect({**data,"missing":[]},extra),{})

    def test_lens_in_opening_survives_conflicting_inference(self):
        for opening in ("长焦全身，灯影立于桌旁。","Telephoto full shot.","85mm profile.","广角。"):
            data = {"opening":opening,"action":"Raise wrist.","missing":["camera"]}
            camera = expand.protect(data,{"camera":"35mm eye level, gentle pan"})["camera"]
            self.assertNotIn("35mm",camera)
            self.assertIn("eye level",camera)
            self.assertIn("gentle pan",camera)
            self.assertIn(opening.split()[0].strip("。")[:2],camera)
        data["opening"] = "锁定越肩机位，前景是肩。"
        self.assertIn("Locked camera",expand.protect(data,{"camera":"Dolly in."})["camera"])

    def test_same_space_insert_does_not_supply_new_action(self):
        from studio import staging
        shots = self.state["shots"]
        shots[0]["motion_prompt"] = "Macro insert. The pen rolls."
        shots[0]["outgoing"]["location_id"] = shots[1]["incoming"]["location_id"] = "office"
        self.state.update(takes={},reviews=[])
        current = {**shots[1],"physical_plan":{},"face_policy":{},"edit_direction":"change angle"}
        data = staging.context(self.state,1,current,self.project["assets"],{})
        self.assertEqual(data["previous"]["cut"],"same space")
        self.assertNotIn("pen rolls",json.dumps(data))
        self.assertIn("lowers her hand",data["current"]["motion_prompt"])
