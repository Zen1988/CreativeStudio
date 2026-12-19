import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio import director, visual_review, image_review_worker
from studio.store import Conflict


class VisualReviewTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"required_people":["Lin"],"face_references":["Lin"],
                     "motion_prompt":"她转过羽毛，望向一行脚印。焦点落到地上。"}
        self.report = {"events":"Head lowers. The ground becomes sharp.","last_gaze":"down","last_focus":"ground",
                       "end_detail":"Sharp heel prints on pavement"}

    def review(self, overrides=None, missing=None, temporal=True):
        def result(job,prompt,images):
            checks = dict.fromkeys(job["checks"],"pass")
            for key,value in (overrides or {}).items():
                self.assertIn(key,checks)
                checks[key] = value
            findings = dict.fromkeys(job["findings"],"Frame 5 shows the visible landmarks")
            findings.pop(missing,None)
            return {"checks":checks,"findings":findings,"evidence":"Visible","observation":self.report}
        return director.inspect(Mock(director_review=result),{},[],self.spec,temporal)

    def test_each_required_check_needs_evidence(self):
        self.assertEqual(self.review()["decision"],"pass")
        for key in ("proportions","anatomical_motion","face_match","action_completion"):
            with self.subTest(key=key):
                self.assertEqual(self.review({key:"fail"})["decision"],"repair")
                self.assertEqual(self.review({key:"not_applicable"})["decision"],"uncertain")
                self.assertEqual(self.review(missing=key)["decision"],"uncertain")
        self.assertEqual(self.review({"anatomy":"not_applicable"})["decision"],"uncertain")
        self.assertEqual(self.review({"action":"not_applicable"})["decision"],"uncertain")
        self.assertEqual(self.review({"continuity":"not_applicable"})["decision"],"uncertain")

    def test_blind_ending_overrules_script_echo(self):
        self.report.update(last_gaze="toward_camera",last_focus="person")
        outcome = self.review()
        self.assertEqual(outcome["decision"],"repair")
        self.assertIn("toward_camera",outcome["evidence"])
        self.assertFalse(director.guide_failure(outcome))
        self.report["last_gaze"]="down"
        self.assertEqual(self.review()["decision"],"repair")
        self.report["last_focus"]="unclear"
        self.assertEqual(self.review()["decision"],"uncertain")
        self.report=None
        self.assertEqual(self.review()["decision"],"uncertain")
        self.assertEqual(self.review(temporal=False)["decision"],"pass")

    def test_worker_only_sees_candidates_before_reading_the_script(self):
        model = Mock()
        def reply(data):
            return {"choices":[{"message":{"content":json.dumps(data)}}]}
        model.create_chat_completion.side_effect = [reply(self.report),reply({
            "checks":{"action_completion":"pass"},"action_proof":"visible",
            "findings":{"action_completion":"Flipping it (implied by gaze shift)"}})]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref,frame = root/"photo",root/"video"
            ref.write_bytes(b"portrait")
            frame.write_bytes(b"frame")
            labels = ["Candidate frame "+str(n) for n in range(1,6)]
            request = {"director":True,"checks":["action_completion"],"findings":["action_completion"],
                       "prompt":"private direction","model":"test","mmproj":"test","gpu_layers":0,
                       "images":[["Original portrait",str(ref)],["Starting guide",str(ref)],
                                 *[[name,str(frame)] for name in labels]]}
            req,out = root/"request.json",root/"response.json"
            req.write_text(json.dumps(request))
            modules = {"llama_cpp":Mock(Llama=Mock(return_value=model)), "llama_cpp.llama_chat_format":Mock()}
            with patch.dict(sys.modules,modules),patch.object(sys,"argv",["worker",str(req),str(out)]),patch.object(sys,"stdout",Mock()):
                image_review_worker.main()
            result = json.loads(out.read_text())
            self.assertEqual(result["observation"],self.report)
            self.assertEqual(result["checks"]["action_completion"],"uncertain")
        first,second = model.create_chat_completion.call_args_list
        blind = first.kwargs["messages"][0]["content"]
        self.assertEqual([part["text"] for part in blind[1::2]],labels)
        self.assertNotIn("private direction",str(blind))
        self.assertNotIn("cG9ydHJhaXQ=",str(blind))
        self.assertIn(self.report["events"],str(second.kwargs["messages"]))
        self.assertIn("findings",second.kwargs["response_format"]["schema"]["required"])
        model.close.assert_called_once()

    def test_only_direct_action_proof_can_pass(self):
        for proof,expected in (("visible","pass"),("inferred","uncertain"),("contradicted","fail"),
                               ("unclear","uncertain"),(None,"uncertain")):
            result = {"checks":{"action_completion":"pass"},"action_proof":proof,
                      "findings":{"action_completion":"Frame 5 shows sharp heel prints"}}
            visual_review.check_action_proof(result)
            self.assertEqual(result["checks"]["action_completion"],expected)

    def test_review_prose_newline_and_truncation_never_create_a_pass(self):
        model = Mock()
        def answer(text):
            return {"choices":[{"message":{"content":text}}]}
        invalid = answer('{"checks":')
        model.create_chat_completion.side_effect = [
            answer('{"evidence":"literal\nline break","checks":{"action":"fail"}}'),
            invalid,answer('{"checks":{"action":"uncertain"}}'),invalid,invalid]
        def read():
            return image_review_worker.review_json(model,[],{},200)
        self.assertEqual(read()["checks"]["action"],"fail")
        self.assertEqual(read()["checks"]["action"],"uncertain")
        with self.assertRaises(json.JSONDecodeError):
            read()
        self.assertEqual(model.create_chat_completion.call_count,5)

    def test_original_views_available_even_when_render_slots_full(self):
        face,body = {"role":"identity_photo"},{"role":"full_body_front"}
        assets = {"actor":{"name":"Lin","images":[face,body]}}
        shot = {"image_prompt":"Lin crouches","motion_prompt":"looks at footprints, focus on ground"}
        render = [face,{"role":"place"},{"role":"prop"},{"role":"guide"}]
        refs,faces = visual_review.human_references(shot,assets,["actor"],render)
        self.assertEqual(refs,render+[body])
        self.assertEqual(faces,["Lin"])
        self.assertEqual(visual_review.ground_cues(shot["motion_prompt"]),(True,True))
        self.assertEqual(visual_review.ground_cues("Rain falls on the ground."),(False,False))
        for prompt in ("Lin from behind","主观手部特写"):
            shot.update(image_prompt=prompt)
            self.spec["concealed_face"]=visual_review.hidden_face(shot)
            self.assertEqual(self.review({"face_match":"not_applicable"})["decision"],"pass")
            self.assertEqual(self.review({"face_match":"fail"})["decision"],"repair")

    def test_missing_specific_final_target_cannot_pass_as_a_generic_surface(self):
        self.report["end_detail"]="White feather and wet ground"
        self.assertEqual(self.review()["decision"],"uncertain")
        self.spec["motion_prompt"]="Focus on the ground."
        self.assertEqual(self.review()["decision"],"pass")
        self.spec["body_restage"]=True
        self.assertEqual(self.review({"build_match":"fail"})["decision"],"repair")

    def test_build_is_mandatory_from_first_frame_for_each_person(self):
        self.spec["required_people"]=["Lin","Kai"]
        for temporal in (True,False):
            for key in ("build_match","build_match_2"):
                for verdict in ("uncertain","fail","not_applicable"):
                    outcome=self.review({key:verdict},temporal=temporal)
                    self.assertNotEqual(outcome["decision"],"pass")
                    self.assertTrue(director.guide_failure(outcome))
                self.assertTrue(director.guide_failure(self.review(missing=key,temporal=temporal)))

    def test_retake_fenced_by_digest_and_continuity(self):
        state = {"shots":[{"id":k,"relation":"new_scene"} for k in ("A","B","C")],
                 "takes":{"A":{"video_pass":True},"B":{"video_pass":True,"video":{"sha256":"old"},
                           "audio":{"sha256":"music"}},"C":{"audio":{},"image_pass":True}},
                 "reviews":[{"id":"B","stage":"video","sha256":"old","decision":"pass","attempt":1}]}
        original = copy.deepcopy(state)
        def retry(digest="old"):
            director.retake_independent(state,"B",digest,"new pose","lower gaze","wrong ending")
        with self.assertRaises(Conflict):
            retry("changed")
        state["shots"][2]["relation"]="continue"
        with self.assertRaises(Conflict):
            retry()
        state["shots"][2]["relation"]="new_scene"
        self.assertEqual(state,original)
        retry()
        self.assertEqual(next(director.work_order(state))[1]["id"],"C")
        item = state["takes"]["B"]
        self.assertEqual(item["audio"],original["takes"]["B"]["audio"])
        self.assertTrue(item["fresh"] and item["source_revision"])
        self.assertNotIn("video_pass",item)
        for k in ("A","C"):
            self.assertEqual(state["takes"][k],original["takes"][k])
        with self.assertRaises(Conflict):
            retry()

    def test_only_visual_source_failures_trigger_new_guide(self):
        for key in ("proportions","face_match","anatomical_motion","action_completion"):
            result = self.review({key:"fail"})
            self.assertEqual(director.guide_failure(result),key in {"proportions","face_match"})
        shot = {"incoming":{"cast":["Lin"]},"image_prompt":"Lin crouches",**self.spec}
        self.assertIn("rack focus",director.repair_direction(shot,result))
