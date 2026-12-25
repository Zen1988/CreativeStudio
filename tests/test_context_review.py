import unittest
from unittest.mock import Mock, patch

from studio import camera_motion, director, edit_continuity, frame_review, saved_review, staging, visual_review, wrist_pose
from tests.test_frame_review import candidate, packet
from tests.test_hand_continuity import evaluate, observe


class ContextTests(unittest.TestCase):
    def test_missing_pose_must_agree_in_both_views_of_same_frame(self):
        for mirror,padded,blocked in [("left","right",False),("left","left",True),("right","left",True),("","right",True)]:
            scan,reply = observe("He leans.",["right_face","left_face","right_face"],"Right hand covers nose.")
            reply["windows"][0]["face_wrist"] = {"1":"right","2":"","3":"right"}
            pose = Mock(side_effect=[mirror,padded])
            with patch.object(wrist_pose,"load",return_value=pose):
                verified = wrist_pose.verify_conflicts(scan,reply["windows"],lambda:[(n,bytes(12)) for n in (1,2,3)])
            self.assertEqual(set(verified),{"2"})
            report = frame_review.evaluate(scan,reply,"p")
            self.assertEqual(bool(report["flagged"]),blocked)

    def test_empty_office_requires_blind_absence_and_full_cast_pass(self):
        report = self.blanket()
        video = {"sha256":"abc","frame_review":report,"review_frames":[{}]*3}
        shot = dict(id="s",asset_ids=[],incoming={"cast":[],"held_props":{}},outgoing={"cast":[],"held_props":{}},
                    image_prompt="Office.",motion_prompt="Office. Hold.",relation="new_scene")
        engine = Mock()
        engine.survey_cast.return_value = {"people":"absent","evidence":"Only empty desks in all samples."}
        job = {"id":"00000000-0000-0000-0000-000000000000","project_id":"test"}
        def check():
            return director.check_take(engine,job,shot,{"shots":[shot],"style":"","assets":{}},
                                       {"video":video,"image":{}},"video",None)
        with patch.object(frame_review,"comparison_images",return_value=([1,8,16],[{}]*3)), \
             patch.object(director,"dark_transition",return_value=False),patch.object(director,"inspect") as inspect:
            inspect.return_value = {"decision":"pass","checks":{"cast":"pass"},"findings":{}}
            result = check()
            self.assertNotIn("identity_drift",inspect.call_args.args[3]["compare_frames"]["issues"])
            frame_review.settle(report,result)
            self.assertTrue(frame_review.passed(video))
            engine.survey_cast.return_value = {"people":"present","evidence":"One person in doorway."}
            self.assertEqual(check()["decision"],"repair")

    def test_crops_evaluated_against_authored_sides(self):
        shot = {"image_prompt":"陶铁在左，空椅和热咖啡占右半。"}
        targets = edit_continuity.layout_targets(shot)
        self.assertEqual(targets,{"陶铁":"left","空椅":"right","热咖啡":"right"})
        seen = {"item_0":"A","item_1":"B","item_2":"A","evidence":"A has the cup and the man."}
        self.assertEqual(edit_continuity.layout_failure(targets,seen)["decision"],"repair")
        seen["item_2"]="unclear"
        self.assertEqual(edit_continuity.layout_failure(targets,seen)["decision"],"uncertain")
        seen["item_2"]="B"
        self.assertIsNone(edit_continuity.layout_failure(targets,seen))
        self.assertEqual(edit_continuity.layout_targets({"image_prompt":"Mug on the left. Chair on the right."}),
                         {"Mug":"left","Chair":"right"})
        self.assertFalse(edit_continuity.layout_targets({"image_prompt":"Camera moves to the right."}))
        for text in ("On the left, a cup. On the right, a pen, its nib pointing toward the left.",
                     "粗灰墙占左半，右缘灯光擦过水痕。"):
            self.assertFalse(edit_continuity.layout_targets({"image_prompt":text}))
            self.assertTrue(edit_continuity.layout({"image_prompt":text}))
        self.assertEqual(edit_continuity.layout_cue({"image_prompt":"桌灯亮着。"},"Lamp flickers to life."),"桌灯亮着。")
        self.assertEqual(edit_continuity.layout_cue(shot,"Pan from left to right."),"Pan from left to right.")
        shot.update(incoming={"cast":["x"]},asset_ids=["x","y"])
        assets = {"x":{"approved":{"kind":"character","name":"陶铁"}},
                  "y":{"approved":{"kind":"prop","name":"热咖啡","description":"纸杯"}}}
        labels = edit_continuity.layout_labels(shot,assets,targets)
        self.assertEqual(labels,["person (torso)","空椅","热咖啡 纸杯"])

    def test_measured_camera_direction_and_insufficient_evidence(self):
        for text,ratio,fail in [("Slow pull-back",1.25,True),("Dolly forward",.83,True),
                                ("Locked camera",1.23,True),("Slow rack focus",2.1,True),
                                ("Slow pull-back",.8,False),("Locked camera",None,False),
                                ("Slow rack focus",1.03,False),("Dolly zoom",1.4,False)]:
            with self.subTest(text=text,ratio=ratio),patch.object(camera_motion,"measure",return_value=ratio):
                result = camera_motion.mismatch({},{"camera_move":text},{})
                self.assertEqual(bool(result),fail)
                if fail:
                    self.assertEqual(director.repair_direction({},result),result["correction"])

    def test_optical_flow_separates_expansion_and_translation(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("optional OpenCV")
        first = np.random.default_rng(1).integers(0,255,(360,640),dtype=np.uint8)
        first = cv2.GaussianBlur(first,(5,5),1)
        for ratio in (1.0,1.02,.98):
            matrix = cv2.getRotationMatrix2D((320,180),0,ratio)
            matrix[0,2] += 2
            second = cv2.warpAffine(first,matrix,(640,360))
            self.assertAlmostEqual(camera_motion.step(cv2,np,first,second),ratio,delta=.003)
        self.assertIsNone(camera_motion.step(cv2,np,np.zeros_like(first),first))

    def blanket(self):
        scan = candidate({},16)
        reply = packet(scan)
        for window in reply["windows"]:
            for row in window["frames"].values():
                row["issue"] = "identity_drift"
        return frame_review.evaluate(scan,reply,"p")

    def test_baseline_to_last_frame_needs_explicit_second_evidence(self):
        report = self.blanket()
        video = {"sha256":"abc","frame_review":report}
        self.assertFalse(frame_review.passed(video))
        self.assertEqual(report["confirm"],{"identity_drift":1})
        outcome = {"decision":"pass","checks":{"confirm_identity_drift":"pass"}}
        with self.assertRaises(ValueError):
            frame_review.settle(report,outcome)
        self.assertFalse(frame_review.passed(video))
        outcome["findings"] = {"confirm_identity_drift":"Matching outline and costume, face concealed throughout."}
        frame_review.settle(report,outcome)
        self.assertTrue(frame_review.passed(video))
        self.assertEqual(report["suspected"],list(range(1,17)))
        report.pop("resolved")
        self.assertFalse(frame_review.passed(video))

    def test_local_flash_or_chain_break_still_vetoes_whole_take(self):
        for issue in ("lighting","identity_drift","face_exposed","appeared","unclear"):
            scan = candidate({})
            report = frame_review.evaluate(scan,packet(scan,lambda rows:rows["5"].update(issue=issue)),"p")
            self.assertNotIn("confirm",report)
        scan = candidate({"tether":{"side":"left","name":"chain","taut":True}},16)
        def damage(rows):
            for row in rows.values():
                row["issue"]="freeze"
            rows["9"]["span"]="gap"
        result = frame_review.evaluate(scan,packet(scan,damage),"p")
        self.assertNotIn("confirm",result)
        with patch.object(director,"check_take",side_effect=AssertionError):
            outcome = director.review_candidate(None,None,None,None,None,"video",None,result)
        self.assertEqual(outcome["decision"],"repair")

    def test_incidental_surfaces_need_wrist_comparison_and_ambiguity_cannot_pass(self):
        report = evaluate("She sits.",["left_surface"]*8+["right_surface"]*8)
        self.assertEqual(report["contact_frames"],[9])
        points = frame_review.comparison_frames({"count":16},report)
        self.assertIn(8,points)
        self.assertIn(9,points)
        spec = {"compare_frames":{"source":points,"contacts":[9],"issues":report["confirm"]}}
        self.assertIn("confirm_hand_continuity",visual_review.instructions(spec,True))
        verdict = frame_review.settle(report,{"decision":"uncertain","checks":{"confirm_hand_continuity":"uncertain"}})
        self.assertEqual(verdict["checks"]["hand_continuity"],"uncertain")
        self.assertTrue(report["flagged"])
        self.assertNotIn("confirm",evaluate("Right hand covers nose.",["right_face"]*8+["left_face"]*8))

    def test_authored_positions_outrank_prior_insert_cached_cue_and_kept_pose(self):
        shot = dict(id="b",image_prompt="陶铁在左，空椅和热咖啡占右半。冷光斜穿桌面。",motion_prompt="He sits.")
        wrong = "The mug sits on the left. He lowers his left hand."
        state = {"shots":[{"id":"a"},shot],"edit_plans":{"a":{"kind":"same space","entry":wrong}}}
        entry = edit_continuity.boundary_cues(state,1)[0]
        self.assertIn("热咖啡占右半",entry)
        self.assertIn("left hand",entry)
        self.assertNotIn("on the left",entry)
        saved = staging.protect_layout(shot,{"opening":wrong,"framing":"Medium. Cup on the left. 35mm."})
        self.assertNotIn("on the left",str(saved))
        self.assertIn("35mm",saved["framing"])
        self.assertEqual(edit_continuity.layout_cue({"image_prompt":"She raises her right hand."},wrong),wrong)
        self.assertEqual(state["edit_plans"]["a"]["entry"],wrong)

    def test_only_latest_matching_layout_reject_is_reopened(self):
        shot=dict(id="a",relation="new_scene",image_prompt="On the right, a dark pen.")
        row=dict(id="a",stage="video",decision="uncertain",checks={"screen_layout":"uncertain"},
                 guide_sha256="guide",sha256="clip",frame_review={"sha256":"clip"})
        take=dict(audio={"sha256":"audio"},recovery=True,rejected={"sha256":"clip","graph_path":"graph.json"})
        state=dict(shots=[shot],reviews=[row],takes={"a":take})
        self.assertEqual(list(saved_review.pending(state)),[(0,row)])
        for change in (dict(video_pass=True),dict(rejected={"sha256":"other"}),dict(hold=True)):
            state["takes"]["a"]={**take,**change}
            self.assertFalse(list(saved_review.pending(state)))
        state["takes"]["a"]=take
        row["recheck"]={"original":{}}
        self.assertFalse(list(saved_review.pending(state)))

    def test_saved_take_recheck_is_idempotent_with_history_and_cut_screening(self):
        report = self.blanket()
        report.pop("context_review")
        row = dict(id="s",stage="video",attempt=2,decision="repair",sha256="abc",
                   checks={"frame_continuity":"fail"},frame_review=report)
        state = {"shots":[{"id":"s","relation":"new_scene"}],"reviews":[row],
                 "takes":{"s":{"audio":{"name":"saved"},"deferred":{"family":"video"}}}}
        self.assertEqual(list(saved_review.pending(state)),[(0,row)])
        video = {"sha256":"abc","frame_review":self.blanket()}
        outcome = dict(decision="pass",checks={"confirm_identity_drift":"pass"},
                       findings={"confirm_identity_drift":"Silhouette holds."})
        with self.assertRaises(ValueError):
            director.apply_recheck(state,row,{"video":video},outcome,{})
        frame_review.settle(video["frame_review"],outcome)
        director.apply_recheck(state,row,{"video":video},outcome,{})
        self.assertFalse(list(saved_review.pending(state)))
        self.assertEqual(row["attempt"],2)
        self.assertEqual(row["recheck"]["original"]["decision"],"repair")
        self.assertTrue(state["takes"]["s"]["video_pass"])
        self.assertEqual(state["screen_next"],"s")
