import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from studio import director, face_scan, face_visibility as fv, shot_conditioning as sc
from studio.store import Conflict


def observed(peak, first=None):
    return {"first":first or peak, "most_visible":peak, "evidence":"Sample 2, upper left edge"}


class OptionalScannerTests(unittest.TestCase):
    def test_opencv_data_without_cascade_api_keeps_vision_review(self):
        cv2 = SimpleNamespace(data=SimpleNamespace(haarcascades="models"),VideoCapture=Mock())
        with patch.dict("sys.modules",cv2=cv2):
            self.assertIsNone(face_scan.scan("clip.mp4"))
        cv2.VideoCapture.assert_not_called()

    def test_broken_detector_initialization_is_optional(self):
        cv2 = SimpleNamespace(data=SimpleNamespace(haarcascades="models"),VideoCapture=Mock(),
                              CascadeClassifier=Mock(side_effect=OSError),error=RuntimeError)
        with patch.dict("sys.modules",cv2=cv2):
            self.assertIsNone(face_scan.scan("clip.mp4"))
        cv2.VideoCapture.assert_not_called()


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.assets = {"a":{"name":"舞影", "kind":"character","description":"成年舞者。脸始终隐在暗处。",
                            "images":[{"role":"identity_photo","path":"portrait"},{"role":"full_body_front","path":"body"}]},
                       "b":{"name":"阿明","kind":"character","description":"坐在桌旁。"}}

    def policy(self,image="",action="",people=("a",),**fields):
        return fv.resolve({"image_prompt":image,"motion_prompt":image+" "+action},self.assets,people,{"fields":fields})

    def test_character_rule_survives_movement_and_reference_caption(self):
        self.assets["a"]["description"] += " Visible reference details: face clearly visible"
        policy = self.policy("低位全景","转半周")
        self.assertEqual(policy["a"]["mode"],"hidden")
        self.assertEqual(self.policy("侧脸局部，眼睛藏在画外。唇缘只有一点金光。")["a"]["mode"],"mouth")
        self.assertEqual(self.policy("镜中脸疲惫。","真人静止，只有镜里的嘴角缓缓微笑。",("b",)),{})
        self.assertEqual(self.policy("灯影从肩后绕过，舞者脸在画外，坐者双眼沉暗。","",("a","b"))["a"]["mode"],"out")

    def test_split_insert_overrides_expression_and_portrait(self):
        policy = self.policy("微距，黑缎袖口","食指弯曲",motion="食指弯曲。光带退回。镜头不找脸。")
        self.assertEqual(policy["a"]["mode"],"insert")
        shot = {"image_prompt":"微距，黑缎袖口","motion_prompt":"食指弯曲","relation":"continue",
                "face_policy":policy,"incoming":{"cast":["a"]},"outgoing":{"cast":["a"]},"asset_ids":["a"]}
        prompt, refs = sc.image_inputs(shot,{"a":self.assets["a"]},"film")
        self.assertEqual([r["path"] for r in refs],["body"])
        for text in (prompt,sc.video_prompt(shot,{"a":self.assets["a"]})):
            self.assertIn("entire head outside",text)
            self.assertNotIn("expression from the previous",text)
        self.assertEqual(fv.verify(policy,{"a":observed("obscured")},True)[0],"fail")

    def test_separate_roles_and_shared_likeness(self):
        self.assets["a"].update(name="舞影显面",description="只用于揭面。")
        image = "左边舞影显面穿黑缎，右边只见阿明后脑。"
        motion = "舞者转向光。露出阿明的眉眼与胡茬。"
        policy = self.policy(image,motion,("a","b"),image_prompt=image,motion=motion)
        self.assertEqual([r["mode"] for r in policy.values()],["visible","hidden"])
        self.assertEqual(fv.verify(policy,{"a":observed("clear"),"b":observed("absent")},True)[0],"pass")
        self.assertEqual(fv.verify(policy,{"b":observed("clear"),"a":observed("absent")},True)[0],"fail")
        both = self.policy("两人都是阿明的脸。","",("a","b"))
        self.assertEqual([r["mode"] for r in both.values()],["visible","visible"])

    def test_reveal_on_action_only(self):
        shots = [{"image_prompt":"walking","motion_prompt":m} for m in ("walk","reveal her face","halt")]
        project = {"shots":shots,"storyline":[{"scene_bible":{"part":i+1,"parts":3}} for i in range(3)]}
        scene = {"fields":{"motion":"walk then reveal her face and halt"}}
        policies = [fv.resolve(s,self.assets,["a"],scene,project,i) for i,s in enumerate(shots)]
        self.assertEqual([p["a"]["mode"] for p in policies],["hidden","reveal","visible"])
        for first,peak,temporal,expected in [("clear","clear",False,"fail"),("obscured","obscured",False,"pass"),
                                             ("clear","clear",True,"fail"),("obscured","absent",True,"fail"),
                                             ("obscured","clear",True,"pass")]:
            self.assertEqual(fv.verify(policies[1],{"a":observed(peak,first)},temporal)[0],expected)

    def test_structured_overrides_and_missing_evidence(self):
        self.assets["b"]["design_notes"] = "face visibility: hidden"
        self.assertEqual(self.policy(people=("b",))["b"]["mode"],"hidden")
        policy = self.policy(people=("a","b"),face_visibility="舞影=mouth; 阿明=visible")
        self.assertEqual(fv.verify(policy,{"a":observed("mouth_only"),"b":observed("clear")},True)[0],"pass")
        self.assertEqual(fv.verify(policy,{"a":observed("features"),"b":observed("clear")},True)[0],"fail")
        for missing in (None,{},{"a":observed("uncertain")},{"a":{"first":"clear"}}):
            self.assertEqual(fv.verify(policy,missing,True)[0],"uncertain")

    def test_survey_distinguishes_rim_light_without_disclosing_target(self):
        policy = self.policy()
        question, schema = fv.survey(policy,True)
        self.assertEqual((question,schema),fv.survey({"a":{"mode":"visible"}},True))
        self.assertIn("rim light only",question)
        for level, decision in (("obscured","pass"),("features","fail"),("clear","fail")):
            self.assertEqual(fv.verify(policy,{"a":observed(level)},True)[0],decision)

    def test_blind_report_can_veto_otherwise_passing_take(self):
        engine = Mock()
        policy = self.policy()
        for peak,decision in [("features","repair"),("uncertain","uncertain"),("obscured","pass")]:
            engine.director_review.side_effect = lambda job,*_: {
                "visibility":{"a":observed(peak)},"checks":dict.fromkeys(job["checks"],"pass"),
                "findings":{"scripted_visibility":"dark silhouette in frame 1"},"evidence":"ok"}
            outcome = director.inspect(engine,{},[],{"face_policy":policy})
            self.assertEqual(outcome["decision"],decision)
            if decision!="pass":
                self.assertIn("opaque silhouette",director.repair_direction({},outcome))


class SequenceTests(unittest.TestCase):
    def test_group_validation_then_defer_until_checkpoint(self):
        state = {"shots":[{"id":k,"relation":"continue" if k=="c" else "new_scene"} for k in "abcde"],
                 "takes":{k:{"video_pass":True,"video":{"sha256":k},"audio":k} for k in "abcd"},
                 "reviews":[{"id":k,"stage":"video","decision":"pass","sha256":k,"attempt":2} for k in "abcd"]}
        saved = copy.deepcopy(state)
        for bad in ({"a":"a","b":"b"},{"c":"c"},{"a":"a","d":"d"},{"a":"a","b":"b","c":"stale"}):
            with self.assertRaises(Conflict):
                director.retake_sequence(state,bad,"visibility")
            self.assertEqual(state,saved)
        director.retake_sequence(state,{k:k for k in "abcd"},"visibility")
        self.assertEqual(next(director.work_order(state))[1]["id"],"e")
        self.assertEqual(len({t["source_revision"] for t in state["takes"].values()}),4)
        for key,take in state["takes"].items():
            self.assertEqual(take["audio"],key)
            self.assertEqual(take["take_offset"],2)
            self.assertTrue(take.pop("after_step"))
        self.assertEqual(next(director.work_order(state))[1]["id"],"a")
        self.assertTrue(all(r["withdrawn"]=="visibility" for r in state["reviews"]))
