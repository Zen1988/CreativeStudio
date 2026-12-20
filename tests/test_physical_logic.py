import copy
import unittest
from unittest.mock import Mock

from studio import director, edit_continuity as edit, physical_logic as logic, visual_review, staging, review_runtime
from studio.engine import LiveEngine
from studio.image_review_worker import physical_survey
from pathlib import Path
from unittest.mock import patch
import json


def shot(image, motion, cast=("actor",)):
    state = dict(cast=list(cast),held_props={},location_id="set")
    return dict(image_prompt=image,motion_prompt=image+" "+motion,relation="new_scene",
                incoming=copy.deepcopy(state),outgoing=copy.deepcopy(state))


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.assets = {"actor":{"kind":"character","name":"Lin"},
                       "item":{"kind":"prop","name":"黑伞","description":"旧伞，左手持。"}}
        self.shot = shot("背后跟拍黑伞","左手执伞缓步前行。伞沿微倾，停在门前三步。")
        self.plan = logic.resolve(self.shot,self.assets,{})
        self.report = {"item":{"path":"continuous",**{f"frame_{n}":{
            "evidence":"Bent elbow, left fingers circle the shaft","support":"left_hand","holder":"actor"}
            for n in range(1,4)}}, "ending":{"feet":"planted","evidence":"Both shoes remain beside step"}}

    def test_written_hand_drives_opening_and_video(self):
        self.assertIn("left hand",logic.direction(self.plan,False))
        self.assertTrue(self.plan["stop"])
        logic.bind_holds(self.shot,self.plan)
        for edge in ["incoming","outgoing"]:
            self.assertEqual(self.shot[edge]["held_props"],{"item":"Lin's left hand"})
        prompt,schema = logic.survey(self.plan,3,True)
        self.assertNotIn("Lin's left hand",prompt)
        self.assertIn("frame_3",schema["properties"]["item"]["required"])
        self.assertEqual(logic.verify(self.plan,self.report,3,True)[0],"pass")
        self.assertEqual(logic.verify(self.plan,self.report,1,False)[0],"pass")
        for support in ("absent","unsupported","right_hand","resting"):
            result = copy.deepcopy(self.report)
            result["item"]["frame_1"]["support"] = support
            self.assertEqual(logic.verify(self.plan,result,1,False)[0],"fail")
            self.assertEqual(logic.verify(self.plan,result,3,True)[0],"fail")

    def test_invented_opening_and_missed_stop_veto_general_pass(self):
        def answer(job,*args):
            return {"checks":dict.fromkeys(job["checks"],"pass"),
                    "findings":dict.fromkeys(job["findings"],"The actor steps in the alley"),
                    "evidence":"Passed","observation":{"events":"The actor walks"},"physical":self.report}
        engine = Mock(director_review=answer)
        self.report["item"]["path"] = "appeared"
        self.report["ending"]["feet"] = "moving"
        outcome=director.inspect(engine,{},[(f"Candidate frame {i}",{}) for i in range(1,4)],{"physical_plan":self.plan},True)
        self.assertEqual(outcome["decision"],"repair")
        self.assertIn("appeared",outcome["evidence"])
        self.assertIn("Still moving",outcome["evidence"])
        self.assertIn("left hand",outcome["correction"])

    def test_missing_contact_and_occlusion(self):
        del self.report["item"]["frame_2"]
        self.assertEqual(logic.verify(self.plan,self.report,3,True)[0],"uncertain")
        self.report["item"]["frame_2"] = {"evidence":"Hidden briefly by a post","support":"occluded"}
        self.assertEqual(logic.verify(self.plan,self.report,3,True)[0],"pass")
        self.report["item"]["frame_3"]["holder"]="unclear"
        self.assertEqual(logic.verify(self.plan,self.report,3,True)[0],"uncertain")

    def test_scripted_pickup_and_empty_table(self):
        s=shot("A book on the table","Lin picks up the book with her right hand.")
        self.assets["item"].update(name="Book",description="")
        plan=logic.resolve(s,self.assets,{})
        self.assertEqual(plan["props"]["item"]["mode"],"pickup")
        self.report["item"]["path"]="pickup"
        self.report["item"]["frame_1"].update(holder="none",support="resting")
        self.report["item"]["frame_3"]["support"]="right_hand"
        self.assertEqual(logic.verify(plan,self.report,3,True)[0],"pass")
        self.assertFalse(logic.resolve(shot("书在桌面","他放下手。"),self.assets,{}))
        self.assertFalse(logic.stop_required("林走向门边，镜头停在窗边。"))

    def test_wall_requires_textured_connected_anchor_and_light(self):
        s=shot("墙面占满。影子是平面投影","定机。角影沿裂缝拉长。止于白光。",("shadow",))
        plan=edit.physical_plan({"shots":[s]},0,{"shadow":{"kind":"character","form":"shadow","name":"影"}},{})
        wall=dict(surface="flat_on_wall",base="connected",texture="continuous",anchor="registered",
                  light="cast_light",boundary_evidence="Grazing light drops across the same pitted stone",
                  camera="locked",ending="white_light",evidence="Mortar stays visible at base")
        edge = {"change":"relit","evidence":"A fixed crack darkens at frame 3"}
        self.assertEqual(logic.verify(plan,{"wall":wall,"edge_motion":edge},5,True)[0],"pass")
        self.assertEqual(logic.verify(plan,{"wall":wall},5,True)[0],"uncertain")
        for change in ("static","moved_material"):
            self.assertEqual(logic.verify(plan,{"wall":wall,"edge_motion":{**edge,"change":change}},5,True)[0],"fail")
        for light in ("paint","cutout","black_fill"):
            self.assertEqual(logic.verify(plan,{"wall":{**wall,"light":light}},1,False)[0],"fail")
        for key,value in [("base","isolated"),("surface","solid"),("texture","opaque"),("anchor","sliding"),
                          ("anchor","flying"),("camera","moving"),("ending","other")]:
            report={"wall":{**wall,key:value}}
            self.assertEqual(logic.verify(plan,report,5,True)[0],"fail")
        self.assertEqual(logic.verify(plan,{"wall":{**wall,"base":"unclear"}},1,False)[0],"uncertain")

    def test_distortion_overrides_identity(self):
        result = {"observation":{"face_motion":"distorted","face_evidence":"Frame 4, right pupil slides"},
                  "evidence":"Matches Lin","checks":{"facial_naturalness":"pass","face_match":"pass"}}
        visual_review.check_face_motion(result)
        self.assertEqual(result["checks"]["facial_naturalness"],"fail")
        self.assertEqual(result["checks"]["face_match"],"pass")

    def test_conflicting_still_classification_is_rechecked_without_motion_questions(self):
        plan = {"props":{},"actors":{},"wall":True,"fixed":True,"stop":False}
        prompt,schema = logic.survey(plan,1,False)
        self.assertNotIn("flying",prompt)
        self.assertNotIn("anchor",schema["properties"]["wall"]["properties"])
        wall = {"light":"paint","texture":"continuous","surface":"solid","base":"isolated",
                "boundary_evidence":"Crack still visible","evidence":"Mortar visible through jaw"}
        second = {**wall,"light":"cast_light","surface":"flat_on_wall","base":"connected"}
        with patch("studio.image_review_worker.review_json",side_effect=[{"wall":wall},{"wall":second}]):
            result = physical_survey(None,plan,[{},{}],False)
        self.assertEqual(result["wall"]["light"],"cast_light")
        self.assertEqual(logic.verify(plan,result,1,False)[0],"fail")

    def test_gap_filling_uses_previous_ending_and_next_opening_and_failed_attempt(self):
        shots = [dict(shot("",""),id=k) for k in "abc"]
        shots[2]["image_prompt"]="The bell swings"
        s = dict(shots[1],physical_plan={},face_policy={},edit_direction="connect motion")
        state = {"shots":shots,"takes":{"a":{"video_pass":True,"video":{"sha256":"yes"}}},
                 "reviews":[{"id":"a","stage":"video","sha256":"yes","observation":{"end_detail":"rope taut"}},
                            {"id":"b","decision":"repair","evidence":"Missed rope","blocking":{"opening":"hands low"}}]}
        data = staging.context(state,1,s,self.assets,{"repair":"Raise elbow"})
        proposal = {**dict.fromkeys(staging.FIELDS,"Level view"),"opening":"Reach up","movement":"Tug rope","exit":"Hold tension"}
        engine = Mock()
        engine.text.return_value = {"text":json.dumps(proposal)}
        self.assertEqual(staging.plan(engine,{},data),proposal)
        for fact in ("rope taut","The bell swings","Missed rope","hands low","Raise elbow"):
            self.assertIn(fact,engine.text.call_args.args[1])
        self.assertNotIn("Hold tension",staging.direction(proposal,False))
        self.assertIn("Hold tension",staging.direction(proposal,True))
        self.assertFalse(shots[1]["image_prompt"])

    def test_inferred_staging_cannot_replace_protected_exit(self):
        proposal = {"opening":"On a wall","movement":"Drift away","exit":"Shrink to a line"}
        locked = staging.constrain(proposal,{"fixed":True,"white_end":True})
        self.assertIn("broad base",locked["movement"])
        self.assertIn("connected",locked["exit"])
        self.assertIn("white light",locked["exit"])
        self.assertEqual(staging.constrain(locked,{"fixed":True,"white_end":True}),locked)
        self.assertEqual(staging.constrain(proposal,{}),proposal)
        self.assertIn("planted",staging.constrain(proposal,{"stop":True})["exit"])
        self.assertIn("focus",staging.constrain(proposal,{"door":True,"soft_exit":True})["exit"])

    def test_offload_and_refusal_keep_candidate(self):
        gb = review_runtime.GIB
        self.assertEqual(review_runtime.layer_budget(24*gb,12*gb,gb,30),-1)
        self.assertTrue(0<review_runtime.layer_budget(15*gb,20*gb,gb,30)<30)
        self.assertTrue(review_runtime.declines({"reason":"I cannot assist with this request."}))
        self.assertFalse(review_runtime.declines("I cannot see the grip behind the pillar"))
        engine = Mock()
        engine._vision_once.side_effect=[{"review_declined":True},{"evidence":"Hand visible"}]
        config = {"model":"a","fallback":{"model":__file__,"mmproj":__file__}}
        result = LiveEngine._vision(engine,{"id":"00000000-0000-0000-0000-000000000000"},config,"inspect",["frame"],True)
        self.assertEqual(result["review_model"],Path(__file__).name)
        self.assertEqual(engine._vision_once.call_args.args[3],["frame"])
        engine._vision_once.side_effect=[{"review_declined":True}]
        with self.assertRaisesRegex(ValueError,"candidate is saved"):
            LiveEngine._vision(engine,{},{"model":"a"},"inspect",[],True)

    def test_door_match_needs_gap_and_soft_foreground(self):
        s = shot("门缝","门只开一掌宽。暖光接上下一镜的手腕。")
        b = shot("手腕","抬手")
        assets = {"actor":self.assets["actor"]}
        plan = edit.physical_plan({"shots":[s,b]},0,assets,{})
        self.assertTrue(plan["soft_exit"])
        for gap,focus,expected in [("unchanged","soft","fail"),("widened","sharp","fail"),("widened","soft","pass")]:
            report={"door":{"evidence":"Wider band of light at end","gap":gap,"foreground":focus}}
            self.assertEqual(logic.verify(plan,report,6,True)[0],expected)
        s["motion_prompt"]+="硬切到室内。"
        self.assertEqual(edit.kind(s,b),"hard cut")
        self.assertFalse(edit.physical_plan({"shots":[s,b]},0,assets,{}).get("soft_exit"))

    def test_edit_repair_preserves_audio_and_unrelated_passes(self):
        shots=[{**shot("",""),"id":k} for k in "abcd"]
        shots[2]["relation"]="continue"
        state={"shots":shots,"takes":{k:{"audio":k,"video_pass":True,"video":{"sha256":k}} for k in "abcd"},
               "reviews":[{"stage":"video","id":k,"sha256":k,"attempt":1} for k in "abcd"]}
        i,pair=next(edit.pending(state))
        director.record_edit(state,i,pair,{"decision":"repair_entry","connection":"B flips screen direction"})
        for k in "bc":
            self.assertNotIn("video_pass",state["takes"][k])
            self.assertEqual(state["takes"][k]["audio"],k)
        for k in "ad":
            self.assertTrue(state["takes"][k]["video_pass"])
        state["takes"]["b"].update(video_pass=True,video={"sha256":"new"})
        i,pair=next(edit.pending(state))
        director.record_edit(state,i,pair,{"decision":"pass","connection":"matches"})
        self.assertEqual(list(edit.pending(state)),[])
        state["takes"]["b"]["video"]["sha256"]="changed"
        self.assertEqual(next(edit.pending(state))[0],0)
