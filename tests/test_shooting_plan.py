import json
import unittest
from unittest.mock import Mock

from studio import scene_expansion, shot_conditioning, staging


class ShootingPlanTests(unittest.TestCase):
    def setUp(self):
        self.opening = "85mm，陶铁独自迎雨，右手捂住口鼻。"
        self.assets = {"a":{"name":"陶铁","kind":"character","images":[]}}
        self.shot = dict(id="a",asset_ids=["a"],duration=4,relation="new_scene",
                         image_prompt=self.opening,motion_prompt=self.opening+" 他向前探一步。",
                         incoming={"cast":["a"]},outgoing={"cast":["a"]},
                         scene_plan={"story":"One step","camera":self.opening,"beat":"Fear","continuity":"Wrong finish"},
                         edit_direction="Keep moving",physical_plan={},face_policy={})
        self.row = {"lyric_text":"Song cue","scene_bible":{"part":1,"parts":2,"number":"3",
                    "direction":{"image_prompt":self.opening,"lighting":"Cool rim light"}}}
        self.state = {"shots":[self.shot],"rows":[self.row],"reviews":[],"takes":{},
                      "observations":{"scene_3":"Wet sleeve"},"direction":{"camera_and_light":"Low key"},
                      "edit_plans":{"a":{"kind":"continuation","exit":"Lean into the step"}}}
        self.proposal = dict(framing="35mm eye-level close-up",camera_move="Slow dolly back",axis="Moves left",
                             mood="Eyes narrow",light="Red light",air="Fine rain",opening="Hand over nose",
                             movement="Step on the second beat",exit="Settle in a crouch")

    def directed(self):
        data = staging.context(self.state,0,self.shot,self.assets,{})
        engine = Mock()
        engine.text.return_value = {"text":json.dumps(self.proposal)}
        result = staging.plan(engine,{},data)
        return staging.shooting_plan(result,self.shot,self.row,"",data["landing"])

    def test_song_arc_drives_a_visible_cue_without_publishing_the_twist(self):
        self.state["direction"].update(dramatic_question="What does he fear?",turn="Future reveal")
        data=staging.context(self.state,0,self.shot,self.assets,{})
        self.assertEqual(data["song_arc"]["turn"],"Future reveal")
        self.proposal.update(audience="Suspect a future reveal",visual_cue="His first step hesitates at the threshold.")
        plan=self.directed()
        caption=staging.caption(plan,self.shot["motion_prompt"],4)
        self.assertIn("hesitates",caption)
        self.assertNotIn("future reveal",caption.lower())
        self.assertNotIn("hesitates",staging.direction(plan,False))

    def test_copied_camera_is_incomplete_but_authored_camera_stays(self):
        request = scene_expansion.prepare(self.state,{"assets":self.assets})[0][1]
        self.assertIn("camera",request["missing"])
        self.assertEqual(request["opening"],self.opening)
        self.row["scene_bible"]["direction"]["camera"]=self.opening
        request = scene_expansion.prepare(self.state,{"assets":self.assets})[0][1]
        self.assertNotIn("camera",request["missing"])

    def test_landing_and_lens_survive_inference_and_no_future_action_leaks_into_still(self):
        plan = self.directed()
        self.assertEqual(plan["framing"],"85mm eye-level close-up")
        self.assertIn("Cool rim light",plan["light"])
        self.assertEqual(plan["exit"],"Lean into the step")
        shot = {**self.shot,"shooting_plan":plan,"edit_direction":"",
                "image_prompt":self.opening+" "+staging.direction(plan,False),
                "caption":staging.caption(plan,self.shot["motion_prompt"],4)}
        still = shot_conditioning.image_inputs(shot,self.assets,"")[0]
        video = shot_conditioning.video_prompt(shot,self.assets)
        for part in ("eye-level","Moves left","Cool rim light","Fine rain"):
            self.assertIn(part,still)
            self.assertIn(part,video)
        for part in ("Slow dolly back","Step on the second beat","Lean into the step"):
            self.assertNotIn(part,still)
            self.assertEqual(video.count(part),1)
        for part in ("crouch","Wrong finish","35mm","Red light"):
            self.assertNotIn(part,still+video)
        self.assertNotIn("Lean into",str(staging.review_plan(plan,"One step",False)))
        self.assertIn("Lean into",str(staging.review_plan(plan,"One step",True)))
        self.assertEqual(self.shot["scene_plan"]["camera"],self.opening)

    def test_locked_camera_and_planning_context(self):
        self.shot["motion_prompt"] += " 锁机。"
        self.assertIn("Locked camera",self.directed()["camera_move"])

    def test_motion_repair_changes_the_intermediate_action(self):
        self.state["reviews"]=[dict(id="a",stage="video",decision="repair",checks={"action_completion":"fail"},
                                    evidence="Foot never left the ground",blocking=self.proposal)]
        data=staging.context(self.state,0,self.shot,self.assets,{"image_pass":True})
        self.assertTrue(data["restage_motion"])
        engine=Mock()
        engine.text.return_value={"text":json.dumps(dict(self.proposal,midpoint="The toe passes the floor mark."))}
        plan=staging.plan(engine,{},data)
        self.assertIn("midpoint",engine.text.call_args.args[0]["json_schema"]["required"])
        caption=staging.caption(plan,"He steps forward.",4)
        self.assertLess(caption.index("toe passes"),caption.index("Settle"))
        self.assertNotIn("toe passes",staging.direction(plan,False))

    def test_cast_free_prop_retries_keep_scripted_motion(self):
        shot=dict(self.shot,incoming={"cast":[]},outgoing={"cast":[]},image_prompt="Cup to the left.",
                  motion_prompt="A pen rolls across the table.",scene_plan={},motion_retry=3,director_motion=True)
        caption=shot_conditioning.video_prompt(shot,{"pen":{"kind":"prop","name":"Pen"}})
        self.assertNotIn("architectural plate",caption)
        self.assertIn("pen rolls",caption)

    def test_planning_context(self):
        self.shot["motion_prompt"] += " 锁机。"
        data = staging.context(self.state,0,self.shot,self.assets,{})
        self.assertEqual(data["timing"]["lyrics"],"Song cue")
        self.assertEqual(data["composition"],"Wet sleeve")
        self.assertEqual(data["film_look"],"Low key")
        self.assertEqual(data["timing"]["parts"],2)

    def test_missing_details_cannot_pass_for_a_plan(self):
        del self.proposal["axis"]
        with self.assertRaisesRegex(ValueError,"complete shot"):
            self.directed()

    def test_planner_cannot_request_a_static_push_in(self):
        self.proposal["camera_move"]="Static shot with subtle push-in to emphasize the forward lean."
        self.assertEqual(self.directed()["camera_move"],"Subtle push-in to emphasize the forward lean.")
        self.shot["motion_prompt"] += " Locked camera, no zoom."
        move = self.directed()["camera_move"]
        self.assertIn("Locked camera",move)
        self.assertNotIn("push-in",move)
        self.proposal["camera_move"]="Static shot, then a gentle pan."
        self.shot["motion_prompt"]="Hold the frame, then pan left."
        self.assertEqual(self.directed()["camera_move"],self.proposal["camera_move"])

    def test_saved_legacy_take_can_still_be_reviewed(self):
        legacy = {k:self.proposal[k] for k in ("opening","movement","exit")}
        self.assertIn(legacy["opening"],staging.direction(legacy,False))
        self.assertIn(legacy["movement"],staging.direction(legacy,True))
