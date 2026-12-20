import json
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

from studio import director, frame_review, hand_continuity as hands, staging, wrist_pose
from tests.test_frame_review import candidate, packet


def observe(action, sequence, opening="", previous=None, actors=None, physical=None):
    actors = actors or {"a":"Lin"}
    shot = dict(image_prompt=opening,motion_prompt=opening+" "+action,
                incoming={"cast":list(actors)},outgoing={"cast":list(actors)},
                relation="continue" if previous else "new_scene")
    scan = candidate({},len(sequence))
    scan["spec"]["hands"] = hands.resolve(shot,actors,physical or {},previous)
    reply = packet(scan)
    for n,value in enumerate(sequence):
        window = reply["windows"][n//frame_review.BATCH]
        rows = window.setdefault("hands",{"evidence":"Wrist traces to shoulder","frames":{}})["frames"]
        rows[str(n+1)] = {k:dict(active=value[k] if isinstance(value,dict) else value,second="hidden") for k in actors}
    return scan,reply


def evaluate(*args,**kwargs):
    return frame_review.evaluate(*observe(*args,**kwargs),"p")


class HandTests(unittest.TestCase):
    def test_pose_resolves_mirrored_visual_labels_without_inventing_contact(self):
        scan,reply = observe("Step.",["left_face"]*5,"Right hand covers nose.")
        reply["windows"][0]["face_wrist"] = dict(zip("12345",["right"]*3+["left"]*2))
        report = frame_review.evaluate(scan,reply,"p")
        self.assertEqual(report["flagged"],[4,5])
        self.assertIn("left wrist",report["evidence"])
        self.assertFalse(report["opening_fault"])
        reply["windows"][0]["hands"]["frames"]["1"]["a"]["active"]="hidden"
        self.assertIn(1,frame_review.evaluate(scan,reply,"p")["flagged"])

    def test_low_confidence_and_two_distinct_wrists_are_ambiguous(self):
        points,scores = [(0,0)]*11,[8]*11
        points[5],points[6] = (120,100),(-120,100)
        points[9],points[10] = (50,80),(-50,80)
        self.assertEqual(wrist_pose.near_face(points,scores),"")
        points[10] = (55,85)
        self.assertEqual(wrist_pose.near_face(points,scores),"")
        scores[9] = 3
        self.assertEqual(wrist_pose.near_face(points,scores),"right")
        scores[0] = 1
        self.assertEqual(wrist_pose.near_face(points,scores),"")

    def test_separate_blind_hand_pass_resumes_and_catches_boundary(self):
        scan,reply = observe("Lin waves.",["left_gesture"]*8+["right_gesture"])
        seen = []
        def ask(content,schema):
            numbers = schema["properties"]["frames"]["required"]
            index = 0 if len(numbers)==8 else 1
            window = reply["windows"][index]
            if "Actor labels" in content[0]["text"]:
                self.assertNotIn("Lin waves",content[0]["text"])
                if index:
                    self.assertIn("Context only: frame 8",content[1]["text"])
                seen.append(index)
                return window["hands"]
            return {k:v for k,v in window.items() if k!="hands"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(frame_review.media,"verify"), \
                patch.object(frame_review,"decode",return_value=[(i,bytes(12)) for i in range(1,10)]):
            for _ in range(2):
                result = frame_review.run(scan,None,tmp,"Lin waves",ask,lambda n:None)
                self.assertEqual(frame_review.evaluate(scan,result,"Lin waves")["flagged"],[9])
            self.assertEqual(seen,[0,1])

    def test_mouth_cover_crosses_window_and_other_fault_does_not_hide_switch(self):
        scan,reply = observe("他探一步。",["right_face"]*8+["left_face"]*2,"陶铁右手捂住口鼻。")
        reply["windows"][0]["frames"]["1"]["issue"]="identity_drift"
        report = frame_review.evaluate(scan,reply,"p")
        self.assertEqual(report["flagged"],[1,9,10])
        self.assertIn("Frame 9/10",report["evidence"])
        self.assertIn("identity_drift",report["evidence"])
        self.assertIn("right hand",report["correction"])
        checks = frame_review.failure(report)["checks"]
        self.assertEqual(checks["hand_continuity"],"fail")
        self.assertNotIn("opening_contact",checks)

    def test_uncertain_contact_and_wrong_opening(self):
        for label in ("hidden","unclear","left_face"):
            report = evaluate("He steps.",[label,"right_face"],"Right hand covers mouth.")
            self.assertEqual(report["flagged"],[1])
            self.assertEqual(report["opening_fault"],label=="left_face")

    def test_no_named_prop_and_occlusion_and_continuation(self):
        first = evaluate("She waves.",["left_gesture","hidden","left_gesture"])
        self.assertFalse(first["flagged"])
        follow = evaluate("Same motion.",["right_gesture"],previous={"frame_review":first})
        self.assertEqual(follow["flagged"],[1])
        self.assertEqual(evaluate("Gesture.",["left_gesture","hidden","right_gesture"])["flagged"],[3])
        self.assertFalse(evaluate("Fresh scene.",["right_gesture"])["flagged"])

    def test_scripted_release_switch_and_different_people(self):
        release = evaluate("He removes his hand.",["right_face","idle"],"Right hand touches nose.")
        self.assertFalse(release["flagged"])
        continuation = evaluate("Continue looking down.",["hidden"],"Right hand touches nose.",{"frame_review":release})
        self.assertFalse(continuation["flagged"])
        switch = evaluate("She switches hands.",["left_holding","right_holding","left_holding"])
        self.assertEqual(switch["flagged"],[3])
        values = [{"a":"left_holding","b":"right_face"},{"a":"left_holding","b":"left_face"}]
        result = evaluate("Lin holds the book. Mei covers her nose.",values,actors={"a":"Lin","b":"Mei"})
        self.assertEqual(result["flagged"],[2])
        self.assertIn("Mei",result["evidence"])

    def test_observation_schema_ignores_expected_hand_and_missing_rows_fail(self):
        scan,reply = observe("Right hand waves.",["right_gesture","right_gesture"])
        prompt,_ = hands.survey(scan["spec"]["hands"]["actors"],[1,2])
        self.assertNotIn("Right hand waves.",prompt)
        for change in (lambda r:r.pop("hands"),lambda r:r["hands"]["frames"].pop("1"),
                       lambda r:r["hands"]["frames"]["1"]["a"].update(second="right_holding")):
            broken = deepcopy(reply)
            change(broken["windows"][0])
            with self.assertRaises(ValueError):
                frame_review.evaluate(scan,broken,"p")

    def test_preservation_across_restart_and_lighting_repair(self):
        plan = {k:"original "+k for k in staging.FIELDS}
        take = dict(image_pass=True,shooting_plan=plan)
        keep = staging.preserve(take,{"checks":{"hand_continuity":"fail"}})
        self.assertTrue({"framing","camera_move","mood","light","air","opening"}<=keep.keys())
        self.assertFalse({"movement","exit","axis"}&keep.keys())
        self.assertNotIn("light",staging.preserve(take,{"frame_review":{"issues":{"lighting":3}}}))
        self.assertNotIn("framing",staging.preserve(take,{"checks":{"framing":"fail"}}))
        data = json.loads(json.dumps({"preserve":keep,"camera_limits":staging.camera_limits(""),"landing":""}))
        class Planner:
            def text(self,job,prompt):
                self.keys = job["json_schema"]["required"]
                return {"text":json.dumps(dict.fromkeys(staging.FIELDS,"changed"))}
        planner = Planner()
        result = staging.plan(planner,{},data)
        self.assertEqual(set(planner.keys),set(staging.FIELDS)-keep.keys())
        self.assertEqual(result["light"],plan["light"])
        self.assertEqual(result["movement"],"changed")

    def test_audit_reuses_approved_opening_for_temporal_fault(self):
        take = dict(image_pass=True,image={"sha256":"original"},video={"sha256":"clip"},video_pass=True,
                    audio="track",references=["portrait"],blocking=dict.fromkeys(staging.FIELDS,"prior"))
        state = {"shots":[{"id":"s"}],"takes":{"s":take},"reviews":[]}
        scan,reply = observe("Walk.",["idle","idle"])
        reply["windows"][0]["frames"]["1"]["issue"]="identity_drift"
        director.withdraw_frame_failure(state,0,frame_review.evaluate(scan,reply,"p"))
        retry = state["takes"]["s"]
        self.assertEqual(retry["image"],take["image"])
        self.assertEqual(retry["references"],take["references"])
        self.assertEqual(retry["preserve"]["light"],"prior")
