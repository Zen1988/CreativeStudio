import copy
import json
import unittest
from unittest.mock import Mock

from studio import director, edit_continuity as edit, physical_logic as physics, visual_review, shot_conditioning


def shot(opening,action,cast=None):
    return dict(id=opening,image_prompt=opening,motion_prompt=opening+" "+action,
                incoming={"cast":cast or []},outgoing={"cast":cast or []},
                relation="new_scene",duration=4.5,scene_plan={"story":action})


class CutPlanningTests(unittest.TestCase):
    def test_explicit_endpoint_wins_even_when_old_plan_leaks_next_action(self):
        a=shot("Alley","向内走两步，视线停在墙脚的反光。")
        b=shot("Wall","把裂纹移到中央。")
        state={"shots":[a,b],"edit_plans":{"Alley":dict(kind="same space",lead="Zoom to crack",exit="Center the crack",entry="Wall")}}
        _,lead,exit_cue=edit.boundary_cues(state,0)
        self.assertIn("墙脚的反光",exit_cue)
        self.assertNotIn("crack",lead+exit_cue)
        engine=Mock()
        engine.text.return_value={"text":json.dumps(dict(lead="Advance",exit="Arrive",entry="Wall"))}
        self.assertIn("反光",edit.plan_boundary(engine,{},a,b)["exit"])
        self.assertNotIn("裂纹",engine.text.call_args.args[1])

    def test_review_and_recovery_keep_destination_out_of_current_take(self):
        a=shot("高位远景","锁机。暖窗，切到巷口。")
        b=shot("灯在右","向内走两步。")
        a["scene_plan"]["beat"]="Transition to the alley"
        spec=copy.deepcopy(a)
        edit.stage_exit(spec,edit.arrival(a,b),render=False)
        self.assertNotIn("巷口",str(spec))
        self.assertNotIn("alley",str(spec))
        self.assertEqual(spec["image_prompt"],a["image_prompt"])
        self.assertNotIn("alley",edit.local_instruction("Hold warm windows before the cut to the alley."))
        self.assertEqual(edit.local_instruction("Cut to black."),"Cut to black")
        item=dict(image={"path":"old"},image_pass=True,motion_checks={"edit_exit":"fail"})
        director.prepare_recovery(item,{**a,"asset_ids":[]},{"shots":[a,b]},0)
        self.assertNotIn("image",item)
        self.assertIn("amber",item["motion_fix"])

    def test_locked_establishing_to_threshold(self):
        a = shot("24mm 高位远景。","锁机。最后只剩几扇暖窗，切到巷口。")
        b = shot("第一人称，眼高广角。灯在右。","向内走两步。")
        plan = edit.plan_boundary(None,{},a,b)
        self.assertIn("locked",plan["lead"])
        for side in ("exit","entry"):
            self.assertIn("screen right",plan[side])
        self.assertIn("outside",plan["entry"])
        render = copy.deepcopy(a)
        edit.stage_exit(render,edit.arrival(a,b))
        self.assertNotIn("巷口",str(render))
        self.assertIn("巷口",a["motion_prompt"])
        b["relation"]="continue"
        self.assertFalse(edit.arrival(a,b))
        b["relation"]="new_scene"
        a["motion_prompt"]+="硬切"
        self.assertEqual(edit.plan_boundary(None,{},a,b)["kind"],"hard cut")

    def test_cross_scene_causality_and_side_specific_prompts(self):
        a,b = shot("Door","Push the door open."),shot("Wrist in silhouette","Raise the wrist.")
        engine=Mock()
        engine.text.return_value={"text":json.dumps(dict(lead="Start push",exit="Light widens",entry="Wrist catches light"))}
        plan=edit.plan_boundary(engine,{},a,b,{"B opening":"vertical stripe at left"})
        prompt=engine.text.call_args.args[1]
        self.assertIn("vertical stripe at left",prompt)
        self.assertIn("INSIDE A",prompt)
        state={"shots":[a,b],"edit_plans":{a["id"]:plan}}
        self.assertEqual(edit.boundary_cues(state,0),("","Start push","Light widens"))
        self.assertEqual(edit.boundary_cues(state,1),("Wrist catches light","",""))
        a["motion_prompt"]="Slowly zoom into the village"
        self.assertIn("first third",edit.plan_boundary(engine,{},a,b)["lead"])
        self.assertFalse(shot_conditioning.camera_approach("Push the door inward"))

    def test_decline_last_frame_flash_and_missing_amber(self):
        cold,hot = bytes([20,24,26])*20,bytes([180,110,42])*20
        self.assertEqual(edit.edge_fault([cold]*47+[hot],2,"locked camera",{},{} )[0],"exit")
        self.assertIsNone(edit.edge_fault([cold]*47+[hot],2,"切全黑",{},{}))
        self.assertEqual(edit.edge_fault([cold]*48,2,"",{},{"warm":True})[0],"exit")
        self.assertIsNone(edit.edge_fault([hot]*48,2,"",{"warm":True},{"warm":True}))

    def test_blind_motion_evidence(self):
        for observed,expected in (("progressive","pass"),("static","fail"),("late_jump","fail"),("unclear","uncertain")):
            self.assertEqual(visual_review.verify_ending({"camera_approach":True},{"events":"landmark","approach":observed})[0],expected)

    def test_graphic_match_never_renders_next_object(self):
        a,b=shot("Dog","铁链绷直，切铁笼的横线。"),shot("铁格","提灯")
        a["scene_plan"]["look"]="Sunlight on the cage"
        self.assertEqual(edit.kind(a,b),"match cut")
        edit.stage_exit(a,{})
        self.assertNotIn("笼",a["motion_prompt"])
        self.assertNotIn("cage",a["scene_plan"]["look"])


class TetherTests(unittest.TestCase):
    def setUp(self):
        self.assets={"p":{"name":"锈链","kind":"prop","description":"右柱铁环到犬颈圈的旧铁链，失踪后末端落地。"},
                     "d":{"name":"Dog","kind":"character"}}
        self.plan=physics.resolve(shot("右柱旁","铁链绷直",["d"]),self.assets,{})
        self.frame=dict(near="fastened",span="continuous",far="right_post",evidence="Collar clasp at center to ring on right.")
        self.report=dict(tether={f"frame_{i+1}":dict(self.frame) for i in range(3)},anchor_motion="fixed",tension="taut",opening_curve="slack")

    def test_room_to_move_before_the_chain_tightens(self):
        self.assertTrue(self.plan["tether"]["opening_slack"])
        self.assertIn("deep loose U",physics.direction(self.plan,False))
        self.assertIn("opening_curve",physics.survey(self.plan,1,False)[1]["properties"])
        for curve,expected in (("slack","pass"),("straight","fail"),("strained","fail"),("unclear","uncertain")):
            report=dict(self.report,opening_curve=curve)
            self.assertEqual(physics.verify(self.plan,report,1,False)[0],expected)
            self.assertEqual(physics.verify(self.plan,report,3,True)[0],expected)
        self.assertFalse(physics.needs_slack(shot("Chain already taut.","It remains taut.",["d"]),{}))
        self.assertFalse(physics.needs_slack(shot("A short chain without slack.","It remains taut.",["d"]),{}))
        self.assertTrue(physics.needs_slack(shot("Chain taut.","A dog stands still.",["d"]),
                        {"image_prompt":"A watchdog at the post.","motion":"The chain pulls taut."}))

    def test_later_loose_chain_and_no_dog(self):
        self.assertFalse(physics.resolve(shot("右柱下留着垂链","雨落"),self.assets,{}))
        self.assertFalse(physics.resolve(shot("柱旁","断链",["d"]),self.assets,{}))

    def test_attachment_evidence_per_sample(self):
        self.assertIn("tether",physics.survey(self.plan,3,True)[1]["properties"])
        self.assertIn("right post",physics.direction(self.plan,False))
        self.assertEqual(physics.verify(self.plan,self.report,3,True)[0],"pass")
        for key,value in (("span","gap"),("far","offscreen"),("far","left_post"),("near","loose"),("near","hidden")):
            altered=copy.deepcopy(self.report)
            altered["tether"]["frame_2"][key]=value
            self.assertNotEqual(physics.verify(self.plan,altered,3,True)[0],"pass")
        for change in ({"anchor_motion":"slips"},{"tension":"slack"},{"tether":{}}):
            self.assertNotEqual(physics.verify(self.plan,{**self.report,**change},3,True)[0],"pass")
